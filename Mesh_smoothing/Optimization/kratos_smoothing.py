"""Kratos mesh_solver adapter for the unified Mesh_smoothing/Optimization library."""
import json
from pathlib import Path
import weakref

import numpy as np
import KratosMultiphysics as K

from smoothing import smooth


METHODS = ("prcg", "smart_laplacian", "vasonet")

DEFAULT_SETTINGS = {
    "enable": False,
    "method": "none",
    "quality_threshold": 0.5,
    "budget": 0,
    "inner": 10,
    "outer": 10,
    "delta": 1e-10,
    "alpha": 50.0,
    "weights_path": None,
    "library_path": None,
}


def normalize_settings(raw, base_dir: Path | None = None) -> dict:
    if isinstance(raw, K.Parameters):
        user_cfg = json.loads(raw.WriteJsonString())
    elif raw is None:
        user_cfg = {}
    else:
        user_cfg = dict(raw)

    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(user_cfg)

    # Smoothing runs only when the user names a method; "enable" can still switch it off.
    method = str(user_cfg.get("method") or "none").lower()
    if method in ("none", "off"):
        cfg["method"] = "none"
        cfg["enable"] = False
    elif method in METHODS:
        cfg["method"] = method
        cfg["enable"] = bool(user_cfg.get("enable", True))
    else:
        raise ValueError(f"Unknown smoothing method '{method}', expected one of {METHODS} or 'none'")

    root = Path.cwd() if base_dir is None else Path(base_dir)
    for key in ("weights_path", "library_path"):
        val = cfg.get(key)
        if val is not None:
            p = Path(val)
            if not p.is_absolute():
                cfg[key] = str((root / p).resolve())
    return cfg


class KratosMeshSmoother:
    """Wrap a Kratos 2D triangular mesh_solver.MoveMesh with smoothing.smooth."""

    def __init__(self, mesh_solver, settings=None, base_dir: Path | None = None):
        self.settings = normalize_settings(settings, base_dir=base_dir)
        self.vu = K.VariableUtils()
        self.mesh_solver = None
        self.original_move = None
        self.part = None
        self.triangles = None
        self.reference = None
        self.coordinates = None
        self.fixed = None
        self.free = None
        self.calls = 0
        self.selected_vertices = 0
        self.moved_vertices = 0
        self.rejected_calls = 0
        self.smoothing_seconds = 0.0

        if self.settings["enable"]:
            self.bind(mesh_solver)

    def bind(self, mesh_solver):
        self.detach()
        part = (
            mesh_solver.mesh_model_part
            if hasattr(mesh_solver, "mesh_model_part")
            else mesh_solver.GetMeshMotionSolvingStrategy().GetModelPart()
        )
        if part.GetCommunicator().GetDataCommunicator().Size() != 1:
            raise ValueError("KratosMeshSmoother supports serial/OpenMP runs, not MPI")
        if part.ProcessInfo[K.DOMAIN_SIZE] != 2:
            raise ValueError("KratosMeshSmoother supports 2D meshes only")

        node_ids = [node.Id for node in part.Nodes]
        if any(a >= b for a, b in zip(node_ids, node_ids[1:])):
            raise ValueError("Expected model part nodes in strictly ascending Node ID order")
        id_to_index = {nid: i for i, nid in enumerate(node_ids)}
        if any(len(elem.GetGeometry()) != 3 for elem in part.Elements):
            raise ValueError("KratosMeshSmoother supports linear triangular elements only")

        self.part = part
        self.triangles = np.array(
            [[id_to_index[n.Id] for n in elem.GetGeometry()] for elem in part.Elements],
            dtype=np.int64,
        )
        self.reference = np.asarray(
            self.vu.GetInitialPositionsVector(part.Nodes, 3), dtype=np.float64
        ).reshape(-1, 3)
        self.coordinates = np.empty_like(self.reference)

        boundary_ids = {n.Id for cond in part.Conditions for n in cond.GetGeometry()}
        self.fixed = np.array(
            [
                int(
                    n.Id in boundary_ids
                    or n.Is(K.INTERFACE)
                    or n.IsFixed(K.MESH_DISPLACEMENT_X)
                    or n.IsFixed(K.MESH_DISPLACEMENT_Y)
                )
                for n in part.Nodes
            ],
            dtype=np.int32,
        )
        self.free = np.flatnonzero(self.fixed == 0)

        self.mesh_solver = mesh_solver
        self.original_move = mesh_solver.MoveMesh
        hook = weakref.proxy(self)

        def move_mesh():
            return hook._move_mesh()

        mesh_solver.MoveMesh = move_mesh

    def detach(self):
        if self.mesh_solver is not None and self.original_move is not None:
            self.mesh_solver.MoveMesh = self.original_move
        self.mesh_solver = None
        self.original_move = None

    def _move_mesh(self):
        nodes = self.part.Nodes
        disp = np.array(
            self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3),
            dtype=np.float64,
        ).reshape(-1, 3)
        np.add(self.reference, disp, out=self.coordinates)

        _, stats = smooth(
            self.coordinates,
            self.triangles,
            self.fixed,
            method=self.settings["method"],
            quality_threshold=self.settings["quality_threshold"],
            budget=self.settings["budget"],
            inner=self.settings["inner"],
            outer=self.settings["outer"],
            delta=self.settings["delta"],
            alpha=self.settings["alpha"],
            weights_path=self.settings["weights_path"],
            library_path=self.settings["library_path"],
        )
        self.calls += 1
        self.selected_vertices += int(stats.selected)
        self.smoothing_seconds += float(stats.seconds)
        self.rejected_calls += int(stats.rejected)

        if stats.selected > 0 and not stats.rejected:
            # Only free nodes whose coordinates actually changed get a new displacement;
            # every other entry keeps the exact value read from Kratos.
            free = self.free
            moved = np.any(self.coordinates[free] != self.reference[free] + disp[free], axis=1)
            if moved.any():
                idx = free[moved]
                disp[idx] = self.coordinates[idx] - self.reference[idx]
                self.moved_vertices += int(idx.size)
                self.vu.SetSolutionStepValuesVector(
                    nodes, K.MESH_DISPLACEMENT, K.Vector(disp.ravel()), 0
                )

        return self.original_move()
