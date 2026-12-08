"""Kratos mesh_solver adapter for Mesh_smoothing/Optimization."""
import json
from pathlib import Path
from time import perf_counter
import weakref

import numpy as np
import KratosMultiphysics as K

from smoothing import (
    TRADITIONAL_METHODS,
    _smooth_prepared,
    prepare_backend,
    try_load_library,
)


DEFAULT_SETTINGS = {
    "enable": False,
    "method": "none",
    "scheme": "gauss_seidel",
    "device": "cpu",
    "precision": "fp64",
    "num_threads": 0,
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
    user_cfg = json.loads(raw.WriteJsonString()) if isinstance(raw, K.Parameters) else dict(raw or {})
    cfg = {**DEFAULT_SETTINGS, **user_cfg}

    root = Path.cwd() if base_dir is None else Path(base_dir)
    for key in ("weights_path", "library_path"):
        if cfg[key] is not None and not Path(cfg[key]).is_absolute():
            cfg[key] = str((root / cfg[key]).resolve())

    cfg["method"] = str(cfg["method"] or "none").lower()
    if cfg["method"] in ("none", "off"):
        cfg["method"] = "none"
        cfg["enable"] = False
    else:
        cfg["enable"] = bool(user_cfg.get("enable", True))
        cfg["scheme"] = str(cfg["scheme"]).lower()
        cfg["device"] = str(cfg["device"]).lower()
        cfg["precision"] = str(cfg["precision"]).lower()
    return cfg


class KratosMeshSmoother:
    """Wrap Kratos 2D triangular mesh_solver.MoveMesh with low-overhead smoothing."""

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
        self._is_free_buf = None
        self._selected_buf = None
        self._ring_topology = None
        self._backend = None
        self._scan_lib = None
        self.calls = 0
        self.selected_vertices = 0
        self.eligible_vertices = 0
        self.moved_vertices = 0
        self.rejected_calls = 0
        self.smoothing_seconds = 0.0
        self.total_seconds = 0.0

        if self.settings["enable"]:
            m = self.settings["method"]
            self._backend = prepare_backend(
                m,
                self.settings["scheme"],
                self.settings["device"],
                self.settings["precision"],
                weights_path=self.settings["weights_path"],
                library_path=self.settings["library_path"],
            )
            self._scan_lib = (
                self._backend
                if m in TRADITIONAL_METHODS
                else try_load_library(self.settings["library_path"])
            )
            self.bind(mesh_solver)

    def bind(self, mesh_solver):
        self.detach()
        part = (
            mesh_solver.mesh_model_part
            if hasattr(mesh_solver, "mesh_model_part")
            else mesh_solver.GetMeshMotionSolvingStrategy().GetModelPart()
        )
        id_to_index = {node.Id: i for i, node in enumerate(part.Nodes)}

        self.part = part
        self.triangles = np.ascontiguousarray(
            [[id_to_index[n.Id] for n in elem.GetGeometry()] for elem in part.Elements],
            dtype=np.int64,
        ).reshape(-1, 3)
        self.reference = np.ascontiguousarray(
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
            dtype=np.uint8,
        )
        nv = len(self.reference)
        self._is_free_buf = np.empty(nv, dtype=np.uint8)
        self._selected_buf = np.empty(nv, dtype=np.int64)

        if self.settings["method"] not in TRADITIONAL_METHODS and self._backend is not None:
            from model_smoothing import RingTopology

            self._ring_topology = RingTopology(self.triangles, self.fixed, self._backend[4])
        else:
            self._ring_topology = None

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
        t0 = perf_counter()
        nodes = self.part.Nodes
        disp = np.asarray(
            self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3),
            dtype=np.float64,
        ).reshape(-1, 3)
        np.add(self.reference, disp, out=self.coordinates)

        _, stats = _smooth_prepared(
            self.coordinates,
            self.triangles,
            self.fixed,
            self.settings["method"],
            self.settings["scheme"],
            self.settings["precision"],
            self._backend,
            scan_lib=self._scan_lib,
            is_free_buf=self._is_free_buf,
            selected_buf=self._selected_buf,
            ring_topology=self._ring_topology,
            num_threads=self.settings["num_threads"],
            quality_threshold=self.settings["quality_threshold"],
            budget=self.settings["budget"],
            inner=self.settings["inner"],
            outer=self.settings["outer"],
            delta=self.settings["delta"],
            alpha=self.settings["alpha"],
        )

        if stats.moved > 0 and not stats.rejected:
            new_disp = self.coordinates - self.reference
            self.vu.SetSolutionStepValuesVector(
                nodes, K.MESH_DISPLACEMENT, K.Vector(new_disp.ravel()), 0
            )

        self.calls += 1
        self.selected_vertices += stats.selected
        self.eligible_vertices += stats.eligible
        self.moved_vertices += stats.moved
        self.rejected_calls += stats.rejected
        self.smoothing_seconds += stats.seconds
        self.total_seconds += perf_counter() - t0
        return self.original_move()
