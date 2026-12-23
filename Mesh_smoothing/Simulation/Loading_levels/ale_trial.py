"""Standalone decoupled ALE mesh-motion trial runner for FSI2 loading-level tests.

Drives the FSI2 fluid mesh with a precomputed single-period beam trajectory via
Kratos nearest_element interface mapping using `laplacian` or
`structural_similarity` mesh motion, optionally paired with `KratosMeshSmoother`
from `Mesh_smoothing/Optimization`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import KratosMultiphysics as K
import KratosMultiphysics.FluidDynamicsApplication  # noqa: F401
import KratosMultiphysics.StructuralMechanicsApplication  # noqa: F401
import KratosMultiphysics.MappingApplication as KratosMapping
from KratosMultiphysics.MeshMovingApplication.mesh_moving_analysis import (
    MeshMovingAnalysis,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MESH_SMOOTHING_DIR = REPO_ROOT / "Mesh_smoothing"
FSI2_DIR = MESH_SMOOTHING_DIR / "FSI2"
OPT_DIR = MESH_SMOOTHING_DIR / "Optimization"
DEFAULT_WEIGHTS = MESH_SMOOTHING_DIR / "Dataset" / "model" / "MLP_tri.pt"
if str(MESH_SMOOTHING_DIR) not in sys.path:
    sys.path.insert(0, str(MESH_SMOOTHING_DIR))

from Common.run_kratos import KratosMeshSmoother  # noqa: E402
from Mesh_smoothing.Simulation.Loading_levels.beam_motion import compute_beam_trajectory  # noqa: E402

DEFAULT_FLUID_MDPA = FSI2_DIR / "fsi_turek_FSI2_Fluid"
DEFAULT_STRUCT_MDPA = FSI2_DIR / "fsi_turek_FSI2_Structural"
DEFAULT_PROJECT_PARAMS = FSI2_DIR / "ProjectParameters.json"
_TWO_SQRT3 = 2.0 * math.sqrt(3.0)


def compute_triangle_metrics(
    coords: np.ndarray,
    triangles: np.ndarray,
    ref_det: np.ndarray,
) -> dict:
    """Compute signed area ratio J_e = A_e(t)/A_e(0) and mean-ratio quality q_e."""
    p0 = coords[triangles[:, 0], :2]
    p1 = coords[triangles[:, 1], :2]
    p2 = coords[triangles[:, 2], :2]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    det = e01[:, 0] * (p2[:, 1] - p0[:, 1]) - e01[:, 1] * (p2[:, 0] - p0[:, 0])
    denom = np.sum(e01 * e01 + e12 * e12 + e20 * e20, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        J = det / ref_det
        q = np.where(denom > 0.0, _TWO_SQRT3 * det / denom, 0.0)

    finite = np.isfinite(J) & np.isfinite(q) & np.isfinite(det)
    valid = finite & (J > 0.0)
    inverted_count = int((~valid).sum())

    if finite.all():
        worst_idx = int(np.argmin(J))
        min_J = float(J[worst_idx])
        min_q = float(np.min(q))
        p05_q = float(np.percentile(q, 5.0))
        mean_q = float(np.mean(q))
    else:
        bad = np.flatnonzero(~finite)
        worst_idx = int(bad[0])
        min_J = float("nan")
        min_q = float("nan")
        p05_q = float("nan")
        mean_q = float("nan")

    return {
        "min_J": min_J,
        "min_q": min_q,
        "p05_q": p05_q,
        "mean_q": mean_q,
        "worst_local_idx": worst_idx,
        "inverted_count": inverted_count,
        "all_valid": bool(inverted_count == 0),
    }


def _load_structure_interface(struct_mdpa: Path) -> tuple[K.Model, K.ModelPart]:
    model = K.Model()
    part = model.CreateModelPart("Structure")
    part.AddNodalSolutionStepVariable(K.DISPLACEMENT)
    K.ModelPartIO(str(struct_mdpa)).ReadModelPart(part)
    return model, part.GetSubModelPart("StructureInterface2D_StructureInterface")


class _DecoupledALEAnalysis(MeshMovingAnalysis):
    """MeshMovingAnalysis driven by a precomputed structural interface trajectory."""

    def __init__(
        self,
        model: K.Model,
        parameters: K.Parameters,
        trajectory: dict,
        smoothing_settings: dict | None,
        struct_mdpa: Path,
        record_steps: bool = False,
    ):
        super().__init__(model, parameters)
        self.trajectory = trajectory
        self.smoothing_settings = smoothing_settings
        self.struct_mdpa = struct_mdpa
        self.record_steps = record_steps

        self.smoother: KratosMeshSmoother | None = None
        self.vu = K.VariableUtils()
        self.struct_model = None
        self.struct_iface = None
        self.struct_nodes: list = []
        self.mapper = None

        self.fluid_part = None
        self.triangles: np.ndarray | None = None
        self.elem_ids: np.ndarray | None = None
        self.ref_det: np.ndarray | None = None

        self.step_idx: int = 0
        self.failed: bool = False
        self.fail_status: str = "passed"
        self.fail_time: float | None = None
        self.fail_elem_id: int | None = None

        self.overall_min_J: float = float("inf")
        self.overall_min_q: float = float("inf")
        self.overall_min_p05_q: float = float("inf")
        self.overall_min_mean_q: float = float("inf")
        self.step_history: list[dict] = []

    def Initialize(self):
        super().Initialize()
        solver = self._GetSolver()
        self.fluid_part = (
            solver.mesh_model_part
            if hasattr(solver, "mesh_model_part")
            else solver.GetMeshMotionSolvingStrategy().GetModelPart()
        )

        id_to_idx = {n.Id: i for i, n in enumerate(self.fluid_part.Nodes)}
        self.elem_ids = np.array([e.Id for e in self.fluid_part.Elements], dtype=np.int64)
        self.triangles = np.ascontiguousarray(
            [[id_to_idx[n.Id] for n in e.GetGeometry()] for e in self.fluid_part.Elements],
            dtype=np.int64,
        )
        init_coords = np.asarray(
            self.vu.GetInitialPositionsVector(self.fluid_part.Nodes, 3), dtype=np.float64
        ).reshape(-1, 3)
        p0 = init_coords[self.triangles[:, 0], :2]
        p1 = init_coords[self.triangles[:, 1], :2]
        p2 = init_coords[self.triangles[:, 2], :2]
        self.ref_det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
            p1[:, 1] - p0[:, 1]
        ) * (p2[:, 0] - p0[:, 0])

        self.struct_model, self.struct_iface = _load_structure_interface(self.struct_mdpa)
        node_ids = self.trajectory["interface_node_ids"].tolist()
        self.struct_nodes = [self.struct_iface.GetNode(int(nid)) for nid in node_ids]

        fluid_iface = self.fluid_part.GetSubModelPart("FluidNoSlipInterface2D_FluidInterface")
        mapper_params = K.Parameters(
            json.dumps({"mapper_type": "nearest_element", "echo_level": 0})
        )
        self.mapper = KratosMapping.MapperFactory.CreateMapper(
            self.struct_iface, fluid_iface, mapper_params
        )

        if self.smoothing_settings is not None and self.smoothing_settings.get("enable", False):
            self.smoother = KratosMeshSmoother(
                solver, self.smoothing_settings, base_dir=OPT_DIR
            )

    def InitializeSolutionStep(self):
        super().InitializeSolutionStep()
        disp = self.trajectory["displacements"][self.step_idx]
        for node, vec in zip(self.struct_nodes, disp):
            node.SetSolutionStepValue(K.DISPLACEMENT, 0, [float(vec[0]), float(vec[1]), float(vec[2])])
        self.mapper.Map(K.DISPLACEMENT, K.MESH_DISPLACEMENT)

    def FinalizeSolutionStep(self):
        super().FinalizeSolutionStep()
        coords = np.asarray(
            self.vu.GetCurrentPositionsVector(self.fluid_part.Nodes, 3), dtype=np.float64
        ).reshape(-1, 3)
        m = compute_triangle_metrics(coords, self.triangles, self.ref_det)

        if np.isfinite(m["min_J"]):
            self.overall_min_J = min(self.overall_min_J, m["min_J"])
            self.overall_min_q = min(self.overall_min_q, m["min_q"])
            self.overall_min_p05_q = min(self.overall_min_p05_q, m["p05_q"])
            self.overall_min_mean_q = min(self.overall_min_mean_q, m["mean_q"])

        if self.record_steps:
            self.step_history.append(
                {
                    "step": int(self.step_idx + 1),
                    "time": float(self.time),
                    "tip_uy_mm": float(self.trajectory["tip_uy_mm"][self.step_idx]),
                    "min_J": m["min_J"],
                    "min_q": m["min_q"],
                    "p05_q": m["p05_q"],
                    "mean_q": m["mean_q"],
                    "inverted_count": m["inverted_count"],
                }
            )

        if not m["all_valid"]:
            self.failed = True
            self.fail_status = (
                "nonfinite_coordinates"
                if not np.isfinite(m["min_J"])
                else "element_inverted"
            )
            self.fail_time = float(self.time)
            self.fail_elem_id = int(self.elem_ids[m["worst_local_idx"]])

        self.step_idx += 1

    def KeepAdvancingSolutionLoop(self) -> bool:
        if self.failed or self.step_idx >= int(self.trajectory["num_steps"]):
            return False
        return super().KeepAdvancingSolutionLoop()


def build_smoothing_settings(
    smoothing: str,
    *,
    scheme: str = "gauss_seidel",
    device: str = "cpu",
    precision: str = "fp64",
    num_threads: int = 0,
    quality_threshold: float = 0.5,
    budget: int = 0,
    inner: int = 10,
    outer: int = 10,
    delta: float = 1e-10,
    alpha: float = 50.0,
    weights_path: Path = DEFAULT_WEIGHTS,
) -> dict | None:
    """Create a smoothing_settings dict compatible with KratosMeshSmoother."""
    m = smoothing.lower()
    if m in ("none", "off"):
        return None
    return {
        "enable": True,
        "method": m,
        "scheme": scheme.lower(),
        "device": device.lower(),
        "precision": precision.lower(),
        "num_threads": int(num_threads),
        "quality_threshold": float(quality_threshold),
        "budget": int(budget),
        "inner": int(inner),
        "outer": int(outer),
        "delta": float(delta),
        "alpha": float(alpha),
        "weights_path": str(weights_path),
    }


def run_ale_trial(
    trajectory: dict,
    *,
    mesh_solver: str = "laplacian",
    smoothing: str = "none",
    scheme: str = "gauss_seidel",
    device: str = "cpu",
    precision: str = "fp64",
    num_threads: int = 0,
    quality_threshold: float = 0.5,
    budget: int = 0,
    inner: int = 10,
    outer: int = 10,
    delta: float = 1e-10,
    alpha: float = 50.0,
    weights_path: Path = DEFAULT_WEIGHTS,
    fluid_mdpa: Path = DEFAULT_FLUID_MDPA,
    struct_mdpa: Path = DEFAULT_STRUCT_MDPA,
    record_steps: bool = False,
) -> dict:
    """Run one decoupled single-period ALE trial and return summary metrics."""
    K.Logger.GetDefaultOutput().SetSeverity(K.Logger.Severity.WARNING)
    dt = float(trajectory["dt"])
    end_time = float(trajectory["period"]) + 0.5 * dt

    params_dict = {
        "problem_data": {
            "problem_name": "fsi2_ale_trial",
            "parallel_type": "OpenMP",
            "echo_level": 0,
            "start_time": 0.0,
            "end_time": end_time,
        },
        "solver_settings": {
            "solver_type": mesh_solver,
            "model_part_name": "FluidModelPart",
            "domain_size": 2,
            "echo_level": 0,
            "model_import_settings": {
                "input_type": "mdpa",
                "input_filename": str(fluid_mdpa),
            },
            "time_stepping": {"time_step": dt},
        },
        "processes": {
            "boundary_conditions_process_list": [
                {
                    "python_module": "assign_vector_variable_process",
                    "kratos_module": "KratosMultiphysics",
                    "Parameters": {
                        "model_part_name": "FluidModelPart.ALEMeshDisplacementBC2D_FluidALEMeshFreeX",
                        "variable_name": "MESH_DISPLACEMENT",
                        "constrained": [False, True, True],
                        "value": [0.0, 0.0, 0.0],
                        "interval": [0.0, "End"],
                    },
                },
                {
                    "python_module": "assign_vector_variable_process",
                    "kratos_module": "KratosMultiphysics",
                    "Parameters": {
                        "model_part_name": "FluidModelPart.ALEMeshDisplacementBC2D_FluidALEMeshFixXY",
                        "variable_name": "MESH_DISPLACEMENT",
                        "constrained": [True, True, True],
                        "value": [0.0, 0.0, 0.0],
                        "interval": [0.0, "End"],
                    },
                },
                {
                    "python_module": "assign_vector_variable_process",
                    "kratos_module": "KratosMultiphysics",
                    "Parameters": {
                        "model_part_name": "FluidModelPart.ALEMeshDisplacementBC2D_Cylinder",
                        "variable_name": "MESH_DISPLACEMENT",
                        "constrained": [True, True, True],
                        "value": [0.0, 0.0, 0.0],
                        "interval": [0.0, "End"],
                    },
                },
                {
                    "python_module": "assign_vector_variable_process",
                    "kratos_module": "KratosMultiphysics",
                    "Parameters": {
                        "model_part_name": "FluidModelPart.FluidNoSlipInterface2D_FluidInterface",
                        "variable_name": "MESH_DISPLACEMENT",
                        "constrained": [True, True, True],
                        "value": [0.0, 0.0, 0.0],
                        "interval": [0.0, "End"],
                    },
                },
            ],
            "list_other_processes": [],
        },
    }

    smoothing_settings = build_smoothing_settings(
        smoothing,
        scheme=scheme,
        device=device,
        precision=precision,
        num_threads=num_threads,
        quality_threshold=quality_threshold,
        budget=budget,
        inner=inner,
        outer=outer,
        delta=delta,
        alpha=alpha,
        weights_path=weights_path,
    )

    model = K.Model()
    analysis = _DecoupledALEAnalysis(
        model,
        K.Parameters(json.dumps(params_dict)),
        trajectory=trajectory,
        smoothing_settings=smoothing_settings,
        struct_mdpa=struct_mdpa,
        record_steps=record_steps,
    )

    t0 = perf_counter()
    error_msg = ""
    try:
        analysis.Run()
    except Exception as exc:  # noqa: BLE001
        analysis.failed = True
        analysis.fail_status = "solver_error"
        analysis.fail_time = float(analysis.time)
        error_msg = str(exc)
    finally:
        total_seconds = perf_counter() - t0
        if analysis.smoother is not None:
            analysis.smoother.detach()
        solver = analysis._GetSolver() if hasattr(analysis, "_GetSolver") else None
        if solver is not None and hasattr(solver, "_mesh_motion_solving_strategy"):
            del solver._mesh_motion_solving_strategy

    passed = not analysis.failed and analysis.step_idx == int(trajectory["num_steps"])
    return {
        "loading": float(trajectory["loading"]),
        "dt": dt,
        "mesh_solver": mesh_solver,
        "smoothing": smoothing,
        "scheme": scheme if smoothing != "none" else "none",
        "device": device if smoothing != "none" else "cpu",
        "precision": precision if smoothing != "none" else "fp64",
        "passed": bool(passed),
        "status": "passed" if passed else analysis.fail_status,
        "steps_completed": int(analysis.step_idx),
        "total_steps": int(trajectory["num_steps"]),
        "peak_tip_uy_mm": float(trajectory["peak_tip_uy_mm"]),
        "min_J": float(analysis.overall_min_J) if math.isfinite(analysis.overall_min_J) else float("nan"),
        "min_q": float(analysis.overall_min_q) if math.isfinite(analysis.overall_min_q) else float("nan"),
        "p05_q": float(analysis.overall_min_p05_q) if math.isfinite(analysis.overall_min_p05_q) else float("nan"),
        "mean_q": float(analysis.overall_min_mean_q) if math.isfinite(analysis.overall_min_mean_q) else float("nan"),
        "fail_time": analysis.fail_time,
        "fail_elem_id": analysis.fail_elem_id,
        "smoothing_calls": int(analysis.smoother.calls) if analysis.smoother else 0,
        "moved_vertices": int(analysis.smoother.moved_vertices) if analysis.smoother else 0,
        "rejected_calls": int(analysis.smoother.rejected_calls) if analysis.smoother else 0,
        "smoothing_seconds": float(analysis.smoother.smoothing_seconds) if analysis.smoother else 0.0,
        "smoother_total_seconds": float(analysis.smoother.total_seconds) if analysis.smoother else 0.0,
        "total_seconds": float(total_seconds),
        "error": error_msg,
        "step_history": analysis.step_history,
    }


def main():
    parser = argparse.ArgumentParser(description="Run one decoupled ALE loading-level trial.")
    parser.add_argument("--loading", type=float, default=1.5)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--mesh-solver", choices=("laplacian", "structural_similarity"), default="laplacian")
    parser.add_argument("--smoothing", choices=("none", "prcg", "smart_laplacian", "dual_mlp", "mlp"), default="none")
    parser.add_argument("--scheme", choices=("gauss_seidel", "jacobi"), default="gauss_seidel")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument("--quality-threshold", type=float, default=0.5)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--outer", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=50.0)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    traj = compute_beam_trajectory(args.loading, dt=args.dt)
    res = run_ale_trial(
        traj,
        mesh_solver=args.mesh_solver,
        smoothing=args.smoothing,
        scheme=args.scheme,
        device=args.device,
        precision=args.precision,
        quality_threshold=args.quality_threshold,
        inner=args.inner,
        outer=args.outer,
        alpha=args.alpha,
        weights_path=args.weights,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "step_history"}, indent=2))


if __name__ == "__main__":
    main()
