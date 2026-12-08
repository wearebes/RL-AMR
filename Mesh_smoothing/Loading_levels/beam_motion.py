"""Standalone FSI2 elastic-beam transient solver for single-period loading tests.

Solves the clamped Turek FSI2 cantilever beam under a constant vertical body
acceleration g = (0, l, 0) m/s^2 for one complete free-vibration period, and
returns the interface displacement history for decoupled ALE mesh-motion runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import KratosMultiphysics as K
import KratosMultiphysics.StructuralMechanicsApplication  # noqa: F401
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (
    StructuralMechanicsAnalysis,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FSI2_DIR = REPO_ROOT / "Mesh_smoothing" / "FSI2"
DEFAULT_STRUCT_MDPA = FSI2_DIR / "fsi_turek_FSI2_Structural"
DEFAULT_PROJECT_PARAMS = FSI2_DIR / "ProjectParameters.json"

# Shamanskiy & Simeon (2021) Section 4.1 structural material parameters.
BEAM_DENSITY = 1000.0
BEAM_YOUNG_MODULUS = 1.4e6
BEAM_POISSON_RATIO = 0.4


def _find_tip_node_ids(interface_part) -> list[int]:
    """Return the interface node ID(s) at the beam tip A = (0.6, 0.2)."""
    nodes = list(interface_part.Nodes)
    max_x = max(n.X0 for n in nodes)
    tip_candidates = [n for n in nodes if abs(n.X0 - max_x) < 1e-6]
    tip_candidates.sort(key=lambda n: abs(n.Y0 - 0.2))
    # FSI2 structural mesh has two symmetric nodes bracketing y = 0.2 at x = 0.6.
    if len(tip_candidates) >= 2 and abs(
        0.5 * (tip_candidates[0].Y0 + tip_candidates[1].Y0) - 0.2
    ) < 1e-5:
        return [tip_candidates[0].Id, tip_candidates[1].Id]
    return [tip_candidates[0].Id]


class _SinglePeriodBeamAnalysis(StructuralMechanicsAnalysis):
    """Run StructuralMechanicsAnalysis until the first free-vibration cycle ends."""

    def __init__(self, model: K.Model, parameters: K.Parameters, dt: float):
        super().__init__(model, parameters)
        self.dt = float(dt)
        self.times: list[float] = []
        self.interface_node_ids: list[int] = []
        self.displacements: list[np.ndarray] = []
        self.tip_uy_mm: list[float] = []
        self._tip_ids: list[int] = []
        self._prev_uy: float = 0.0
        self._peak_uy: float = 0.0
        self._saw_peak: bool = False
        self._saw_descent: bool = False
        self._cycle_done: bool = False

    def Initialize(self):
        super().Initialize()
        struct_part = self.model["Structure"]
        iface = struct_part.GetSubModelPart("StructureInterface2D_StructureInterface")
        self.interface_node_ids = sorted(n.Id for n in iface.Nodes)
        self._tip_ids = _find_tip_node_ids(iface)

    def _sample_tip_uy(self) -> float:
        struct_part = self.model["Structure"]
        return float(
            np.mean([struct_part.GetNode(nid).GetSolutionStepValue(K.DISPLACEMENT_Y) for nid in self._tip_ids])
        )

    def FinalizeSolutionStep(self):
        super().FinalizeSolutionStep()
        struct_part = self.model["Structure"]
        iface = struct_part.GetSubModelPart("StructureInterface2D_StructureInterface")

        disp = np.array(
            [
                [
                    iface.GetNode(nid).GetSolutionStepValue(K.DISPLACEMENT_X),
                    iface.GetNode(nid).GetSolutionStepValue(K.DISPLACEMENT_Y),
                    iface.GetNode(nid).GetSolutionStepValue(K.DISPLACEMENT_Z),
                ]
                for nid in self.interface_node_ids
            ],
            dtype=np.float64,
        )
        cur_uy = self._sample_tip_uy()
        vel_y = (cur_uy - self._prev_uy) / self.dt

        self.times.append(float(self.time))
        self.displacements.append(disp)
        self.tip_uy_mm.append(cur_uy * 1000.0)

        if cur_uy > self._peak_uy:
            self._peak_uy = cur_uy
        if not self._saw_peak and len(self.times) >= 5 and vel_y <= 0.0 and self._peak_uy > 0.0:
            self._saw_peak = True
        elif self._saw_peak and vel_y < 0.0:
            self._saw_descent = True
        elif self._saw_descent and vel_y >= 0.0:
            self._cycle_done = True

        self._prev_uy = cur_uy

    def KeepAdvancingSolutionLoop(self) -> bool:
        if self._cycle_done:
            return False
        return super().KeepAdvancingSolutionLoop()


def compute_beam_trajectory(
    loading: float,
    dt: float = 0.002,
    max_time: float = 2.5,
    *,
    struct_mdpa: Path = DEFAULT_STRUCT_MDPA,
    project_params_path: Path = DEFAULT_PROJECT_PARAMS,
) -> dict:
    """Solve the elastic beam for one full oscillation cycle at vertical load `loading`."""
    K.Logger.GetDefaultOutput().SetSeverity(K.Logger.Severity.WARNING)
    with open(project_params_path, "r", encoding="utf-8") as fh:
        fsi_cfg = json.load(fh)

    struct_cfg = dict(fsi_cfg["solver_settings"]["structure_solver_settings"])
    struct_cfg["echo_level"] = 0
    struct_cfg["model_import_settings"] = {
        "input_type": "mdpa",
        "input_filename": str(struct_mdpa),
    }
    struct_cfg["time_stepping"] = {"time_step": float(dt)}

    with tempfile.TemporaryDirectory() as tmpdir:
        mat_path = Path(tmpdir) / "StructuralMaterials.json"
        mat_payload = {
            "properties": [
                {
                    "model_part_name": "Structure.Parts_Structure",
                    "properties_id": 2,
                    "Material": {
                        "constitutive_law": {"name": "KirchhoffSaintVenantPlaneStrain2DLaw"},
                        "Variables": {
                            "DENSITY": BEAM_DENSITY,
                            "YOUNG_MODULUS": BEAM_YOUNG_MODULUS,
                            "POISSON_RATIO": BEAM_POISSON_RATIO,
                        },
                        "Tables": {},
                    },
                }
            ]
        }
        mat_path.write_text(json.dumps(mat_payload, indent=2), encoding="utf-8")
        struct_cfg["material_import_settings"] = {"materials_filename": str(mat_path)}

        params_dict = {
            "problem_data": {
                "problem_name": "fsi2_beam_motion",
                "parallel_type": "OpenMP",
                "echo_level": 0,
                "start_time": 0.0,
                "end_time": float(max_time),
            },
            "solver_settings": struct_cfg,
            "processes": {
                "constraints_process_list": [
                    {
                        "python_module": "assign_vector_variable_process",
                        "kratos_module": "KratosMultiphysics",
                        "Parameters": {
                            "model_part_name": "Structure.DISPLACEMENT_FixedDisplacement",
                            "variable_name": "DISPLACEMENT",
                            "constrained": [True, True, True],
                            "value": [0.0, 0.0, 0.0],
                            "interval": [0.0, "End"],
                        },
                    }
                ],
                "loads_process_list": [
                    {
                        "python_module": "assign_vector_by_direction_process",
                        "kratos_module": "KratosMultiphysics",
                        "Parameters": {
                            "model_part_name": "Structure.Parts_Structure",
                            "variable_name": "VOLUME_ACCELERATION",
                            "modulus": abs(float(loading)),
                            "direction": [0.0, 1.0 if loading >= 0.0 else -1.0, 0.0],
                            "constrained": False,
                            "interval": [0.0, "End"],
                        },
                    }
                ],
                "list_other_processes": [],
            },
        }

        model = K.Model()
        analysis = _SinglePeriodBeamAnalysis(
            model, K.Parameters(json.dumps(params_dict)), dt=dt
        )
        analysis.Run()

    times = np.asarray(analysis.times, dtype=np.float64)
    displacements = np.stack(analysis.displacements, axis=0)
    tip_uy_mm = np.asarray(analysis.tip_uy_mm, dtype=np.float64)
    return {
        "loading": float(loading),
        "dt": float(dt),
        "cycle_completed": bool(analysis._cycle_done),
        "period": float(times[-1]),
        "num_steps": int(len(times)),
        "peak_tip_uy_mm": float(np.max(tip_uy_mm)),
        "interface_node_ids": np.asarray(analysis.interface_node_ids, dtype=np.int64),
        "times": times,
        "displacements": displacements,
        "tip_uy_mm": tip_uy_mm,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute single-period FSI2 beam trajectory.")
    parser.add_argument("--loading", type=float, default=1.5, help="Vertical body acceleration (m/s^2)")
    parser.add_argument("--dt", type=float, default=0.002, help="Time step size (s)")
    parser.add_argument("--out", type=Path, default=None, help="Optional .npz output path")
    args = parser.parse_args()

    traj = compute_beam_trajectory(args.loading, dt=args.dt)
    print(
        f"l={traj['loading']:.3f} | completed={traj['cycle_completed']} | "
        f"steps={traj['num_steps']} | T={traj['period']:.4f} s | "
        f"peak_uy={traj['peak_tip_uy_mm']:.2f} mm"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **traj)


if __name__ == "__main__":
    main()
