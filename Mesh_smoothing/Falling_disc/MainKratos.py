import sys
import time
import importlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
OPT_DIR = ROOT_DIR / "Optimization"
for p in (ROOT_DIR, OPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import KratosMultiphysics
from kratos_smoothing import KratosMeshSmoother


def CreateAnalysisStageWithFlushInstance(cls, global_model, parameters, smoothing_settings=None):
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
                base_dir=Path(__file__).resolve().parent,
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


if __name__ == "__main__":

    param_file = sys.argv[1] if len(sys.argv) == 2 else "ProjectParameters.json"
    with open(param_file, 'r') as parameter_file:
        parameters = KratosMultiphysics.Parameters(parameter_file.read())

    smoothing_settings = None
    if parameters.Has("smoothing_settings"):
        smoothing_settings = parameters["smoothing_settings"].Clone()
        parameters.RemoveValue("smoothing_settings")

    analysis_stage_module_name = parameters["analysis_stage"].GetString()
    analysis_stage_class_name = analysis_stage_module_name.split('.')[-1]
    analysis_stage_class_name = ''.join(
        x.title() for x in analysis_stage_class_name.split('_'))

    analysis_stage_module = importlib.import_module(analysis_stage_module_name)
    analysis_stage_class = getattr(
        analysis_stage_module, analysis_stage_class_name)

    global_model = KratosMultiphysics.Model()
    simulation = CreateAnalysisStageWithFlushInstance(
        analysis_stage_class, global_model, parameters, smoothing_settings)
    try:
        simulation.Run()
    finally:
        if simulation.smoother is not None:
            simulation.smoother.detach()
        mesh_solver = getattr(simulation._GetSolver(), "mesh_solver", None)
        if mesh_solver is not None and hasattr(mesh_solver, "_mesh_motion_solving_strategy"):
            del mesh_solver._mesh_motion_solving_strategy
        del simulation
