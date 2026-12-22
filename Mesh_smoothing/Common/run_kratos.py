"""Kratos AnalysisStage runner and MoveMesh smoothing hook."""
import importlib
import json
from pathlib import Path
import sys
import time
from time import perf_counter
import weakref

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
OPT_DIR = ROOT_DIR / "Optimization"
for p in (ROOT_DIR, OPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import KratosMultiphysics as K
from smoothing import MeshOperations


def normalize_settings(raw, base_dir: Path | None = None) -> dict:
    cfg = json.loads(raw.WriteJsonString()) if isinstance(raw, K.Parameters) else dict(raw or {})

    root = Path.cwd() if base_dir is None else Path(base_dir)
    for key in ("weights_path", "library_path"):
        if cfg.get(key) is not None and not Path(cfg[key]).is_absolute():
            cfg[key] = str((root / cfg[key]).resolve())

    cfg["method"] = str(cfg.get("method") or "none").lower()
    if cfg["method"] in ("none", "off"):
        cfg["method"] = "none"
        cfg["enable"] = False
    else:
        cfg["enable"] = bool(cfg.get("enable", True))
    return cfg


class KratosMeshSmoother:
    """Attach smoothing to a Kratos 2D triangular mesh_solver.MoveMesh without altering Kratos internals."""

    def __init__(self, mesh_solver, settings=None, base_dir: Path | None = None, topology=None):
        self.settings = normalize_settings(settings, base_dir=base_dir)
        self.vu = K.VariableUtils()
        self.mesh_solver = None
        self.original_move = None
        self.calls = 0
        self.selected_vertices = 0
        self.eligible_vertices = 0
        self.moved_vertices = 0
        self.rejected_calls = 0
        self.smoothing_seconds = 0.0
        self.total_seconds = 0.0

        if self.settings["enable"]:
            self.ops = MeshOperations(**{k: v for k, v in self.settings.items() if k != "enable"})
            self.bind(mesh_solver, topology)

    def bind(self, mesh_solver, topology=None):
        self.detach()
        part = (
            mesh_solver.mesh_model_part
            if hasattr(mesh_solver, "mesh_model_part")
            else mesh_solver.GetMeshMotionSolvingStrategy().GetModelPart()
        )
        self.part = part
        if topology is not None and topology[0] is part:
            triangles = topology[1]
        else:
            id_to_index = {node.Id: i for i, node in enumerate(part.Nodes)}
            triangles = np.array(
                [[id_to_index[n.Id] for n in elem.GetNodes()] for elem in part.Elements],
                dtype=np.int64,
            ).reshape(-1, 3)

        self.reference = np.ascontiguousarray(
            self.vu.GetInitialPositionsVector(part.Nodes, 3), dtype=np.float64
        ).reshape(-1, 3)
        self.coordinates = np.empty_like(self.reference)

        boundary_ids = {n.Id for cond in part.Conditions for n in cond.GetGeometry()}
        fixed = np.array(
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

        self.ops.bind(triangles, fixed)

        self.mesh_solver = mesh_solver
        self.original_move = mesh_solver.MoveMesh
        hook = weakref.proxy(self)
        mesh_solver.MoveMesh = lambda: hook._move_mesh()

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

        stats = self.ops.apply(self.coordinates)
        if stats.moved:
            self.vu.SetSolutionStepValuesVector(
                nodes, K.MESH_DISPLACEMENT, K.Vector((self.coordinates - self.reference).ravel()), 0
            )

        self.calls += 1
        self.selected_vertices += stats.selected
        self.eligible_vertices += stats.eligible
        self.moved_vertices += stats.moved
        self.rejected_calls += stats.rejected
        self.smoothing_seconds += stats.seconds
        self.total_seconds += perf_counter() - t0
        return self.original_move()


def CreateAnalysisStageWithFlushInstance(cls, global_model, parameters, smoothing_settings, base_dir):
    class AnalysisStageWithFlush(cls):

        def __init__(self, model, project_parameters, flush_frequency=10.0):
            self.smoother = None
            super().__init__(model, project_parameters)
            self.flush_frequency = flush_frequency
            self.last_flush = time.time()
            sys.stdout.flush()

        def Initialize(self):
            super().Initialize()
            self.smoother = KratosMeshSmoother(
                self._GetSolver().mesh_solver,
                smoothing_settings,
                base_dir=base_dir,
                topology=getattr(self, "smoothing_topology", None),
            )
            sys.stdout.flush()

        def FinalizeSolutionStep(self):
            super().FinalizeSolutionStep()

            if self.parallel_type == "OpenMP":
                now = time.time()
                if now - self.last_flush > self.flush_frequency:
                    sys.stdout.flush()
                    self.last_flush = now

    return AnalysisStageWithFlush(global_model, parameters)


def main():
    param_file = sys.argv[1] if len(sys.argv) == 2 else "ProjectParameters.json"
    with open(param_file, "r") as parameter_file:
        parameters = K.Parameters(parameter_file.read())

    smoothing_settings = None
    if parameters.Has("smoothing_settings"):
        smoothing_settings = parameters["smoothing_settings"].Clone()
        parameters.RemoveValue("smoothing_settings")

    analysis_stage_module_name = parameters["analysis_stage"].GetString()
    analysis_stage_class_name = "".join(
        x.title() for x in analysis_stage_module_name.split(".")[-1].split("_")
    )

    analysis_stage_module = importlib.import_module(analysis_stage_module_name)
    analysis_stage_class = getattr(analysis_stage_module, analysis_stage_class_name)

    global_model = K.Model()
    simulation = CreateAnalysisStageWithFlushInstance(
        analysis_stage_class, global_model, parameters, smoothing_settings, Path(sys.argv[0]).resolve().parent
    )
    try:
        simulation.Run()
    finally:
        if simulation.smoother is not None:
            simulation.smoother.detach()
        mesh_solver = getattr(simulation._GetSolver(), "mesh_solver", None)
        if mesh_solver is not None and hasattr(mesh_solver, "_mesh_motion_solving_strategy"):
            del mesh_solver._mesh_motion_solving_strategy
        del simulation
