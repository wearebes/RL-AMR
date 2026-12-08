"""Kratos mesh_solver adapter for Mesh_smoothing/Optimization."""
import json
from pathlib import Path
from time import perf_counter
import weakref

import numpy as np
import KratosMultiphysics as K

from smoothing import ALL_METHODS, _smooth_prepared, _tri_det_and_quality, prepare_backend, validate_config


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
    if isinstance(raw, K.Parameters):
        user_cfg = json.loads(raw.WriteJsonString())
    elif raw is None:
        user_cfg = {}
    else:
        user_cfg = dict(raw)

    unknown = sorted(set(user_cfg) - set(DEFAULT_SETTINGS))
    if unknown:
        raise ValueError(f"Unknown smoothing_settings key(s): {unknown}")
    if "enable" in user_cfg and not isinstance(user_cfg["enable"], bool):
        raise ValueError(f"smoothing_settings.enable must be a boolean, got {user_cfg['enable']!r}")

    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(user_cfg)

    root = Path.cwd() if base_dir is None else Path(base_dir)
    for key in ("weights_path", "library_path"):
        val = cfg.get(key)
        if val is not None:
            p = Path(val)
            if not p.is_absolute():
                cfg[key] = str((root / p).resolve())

    raw_method = user_cfg.get("method")
    method = "none" if raw_method is None else str(raw_method).lower()
    if method in ("none", "off"):
        if user_cfg.get("enable") is True:
            raise ValueError("smoothing_settings.enable=True requires a valid smoothing method")
        cfg["method"] = "none"
        cfg["enable"] = False
        return cfg

    if method not in ALL_METHODS:
        raise ValueError(f"Unknown smoothing method '{raw_method}', expected one of {ALL_METHODS} or 'none'")

    cfg["enable"] = user_cfg.get("enable", True)
    if cfg["enable"]:
        m, s, d, p = validate_config(
            method,
            scheme=cfg["scheme"],
            device=cfg["device"],
            precision=cfg["precision"],
            num_threads=cfg["num_threads"],
            quality_threshold=cfg["quality_threshold"],
            budget=cfg["budget"],
            inner=cfg["inner"],
            outer=cfg["outer"],
            delta=cfg["delta"],
            alpha=cfg["alpha"],
            weights_path=cfg["weights_path"],
        )
        cfg["method"], cfg["scheme"], cfg["device"], cfg["precision"] = m, s, d, p
        prepare_backend(
            m, s, d, p, weights_path=cfg["weights_path"], library_path=cfg["library_path"]
        )
    else:
        cfg["method"] = method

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
        self.fixed_bool = None
        self.free = None
        self._backend = None
        self.calls = 0
        self.selected_vertices = 0
        self.eligible_vertices = 0
        self.moved_vertices = 0
        self.rejected_calls = 0
        self.smoothing_seconds = 0.0
        self.total_seconds = 0.0

        if self.settings["enable"]:
            self._backend = prepare_backend(
                self.settings["method"],
                self.settings["scheme"],
                self.settings["device"],
                self.settings["precision"],
                weights_path=self.settings["weights_path"],
                library_path=self.settings["library_path"],
            )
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
        self.triangles = np.ascontiguousarray(
            [[id_to_index[n.Id] for n in elem.GetGeometry()] for elem in part.Elements],
            dtype=np.int64,
        ).reshape(-1, 3)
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
        self.fixed_bool = self.fixed.astype(bool)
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
        t0 = perf_counter()
        nodes = self.part.Nodes
        disp = np.array(
            self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3),
            dtype=np.float64,
        ).reshape(-1, 3)
        np.add(self.reference, disp, out=self.coordinates)
        if not np.isfinite(self.coordinates).all() or (
            len(self.coordinates) > 0
            and np.any(self.coordinates[:, 2] != self.coordinates[0, 2])
        ):
            raise ValueError("coordinates must be finite and lie on one XY plane")

        _, stats = _smooth_prepared(
            self.coordinates,
            self.triangles,
            self.fixed_bool,
            self.settings["method"],
            self.settings["scheme"],
            self.settings["device"],
            self.settings["precision"],
            self._backend,
            num_threads=self.settings["num_threads"],
            quality_threshold=self.settings["quality_threshold"],
            budget=self.settings["budget"],
            inner=self.settings["inner"],
            outer=self.settings["outer"],
            delta=self.settings["delta"],
            alpha=self.settings["alpha"],
            weights_path=self.settings["weights_path"],
        )
        moved_count = 0
        rejected = stats.rejected
        if stats.moved > 0 and not stats.rejected:
            free = self.free
            before_full = self.reference + disp
            moved = np.any(self.coordinates[free] != before_full[free], axis=1)
            if moved.any():
                idx = free[moved]
                new_disp = disp.copy()
                new_disp[idx] = self.coordinates[idx] - self.reference[idx]
                rebuilt = self.reference + new_disp
                ok = bool(
                    np.isfinite(new_disp[idx]).all()
                    and np.isfinite(rebuilt[idx, :2]).all()
                )
                if ok:
                    is_moved = np.zeros(len(self.reference), dtype=bool)
                    is_moved[idx] = True
                    touched = (
                        is_moved[self.triangles[:, 0]]
                        | is_moved[self.triangles[:, 1]]
                        | is_moved[self.triangles[:, 2]]
                    )
                    touched_tris = self.triangles[touched]
                    if len(touched_tris) > 0:
                        b_det, _, b_ok = _tri_det_and_quality(before_full, touched_tris)
                        guarded = touched_tris[b_ok & (b_det > 0.0)]
                        if len(guarded) > 0:
                            a_det, _, a_ok = _tri_det_and_quality(rebuilt, guarded)
                            ok = bool(np.all(a_ok & (a_det > 0.0)))
                if not ok:
                    rejected = 1
                else:
                    moved_count = int(
                        np.any(rebuilt[idx, :2] != before_full[idx, :2], axis=1).sum()
                    )
                    if moved_count > 0:
                        self.vu.SetSolutionStepValuesVector(
                            nodes, K.MESH_DISPLACEMENT, K.Vector(new_disp.ravel()), 0
                        )

        self.calls += 1
        self.selected_vertices += stats.selected
        self.eligible_vertices += stats.eligible
        self.moved_vertices += moved_count
        self.rejected_calls += rejected
        self.smoothing_seconds += stats.seconds

        self.total_seconds += perf_counter() - t0
        return self.original_move()
