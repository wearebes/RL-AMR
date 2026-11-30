"""Case 2 (single falling disc) coupled ALE-Fluid + RigidBody analysis."""
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import KratosMultiphysics as K
import KratosMultiphysics.FSIApplication as FSI
import KratosMultiphysics.MeshMovingApplication as KMM
from KratosMultiphysics.CoSimulationApplication.solver_wrappers.rigid_body.rigid_body_solver import RigidBodySolver

from common.ale_ops import AppendVtuFluidStage, MeshOperations, generate_discs_mdpa


class FallingDiscAnalysis:
    """Kratos native ALE-Fluid + RigidBody + Aitken analysis writing VTK + compact remeshing.csv."""

    def __init__(self, case_dir: Path, parameters: dict, remesh_parameters: dict, smoothing_settings: dict | None = None):
        self.case_dir = Path(case_dir)
        self.cfg = parameters
        prob = parameters["problem_data"]
        self.W, self.H, self.R = float(prob["domain"]["width"]), float(prob["domain"]["height"]), float(prob["disc"]["radius"])
        self.x0_c, self.y0_c = (float(v) for v in prob["disc"]["initial_center"])
        self.g_y = float(prob["disc"]["gravity"][1])
        self.dt = float(prob["time_step"])
        self.end_time = float(prob["end_time"])
        coup = parameters["solver_settings"]["coupling_settings"]
        self.max_it, self.pos_tol, self.stop_gap = int(coup["max_iterations"]), float(coup["position_tolerance"]), float(coup["stop_min_bottom_gap"])
        self.acc_cfg = coup["convergence_accelerator"]
        f_cfg = parameters["solver_settings"]["fluid_ale_solver_settings"]["fluid_solver_settings"]
        self.mat_path = self.case_dir / f_cfg["material_import_settings"]["materials_filename"]
        self.ops = MeshOperations(self.W, self.H, remesh_parameters, smoothing_settings)
        self.vu = K.VariableUtils()

    def _disc_specs(self, center: tuple[float, float]) -> list[dict]:
        return [dict(name="Disc", center=center, radius=self.R)]

    def _disc_states(self, center: tuple[float, float], vel: np.ndarray) -> list[dict]:
        return [dict(name="Disc", center=center, vel=(float(vel[0]), float(vel[1])), omega=float(vel[2]))]

    def _build_fluid(self, mdpa_stem: Path, t0: float, step0: int, preserve_vtu: bool):
        ale = copy.deepcopy(self.cfg["solver_settings"]["fluid_ale_solver_settings"])
        f_cfg = ale["fluid_solver_settings"]
        f_cfg["model_import_settings"]["input_filename"] = str(mdpa_stem)
        f_cfg["material_import_settings"]["materials_filename"] = str(self.mat_path)
        f_cfg["time_stepping"]["time_step"] = self.dt
        p, proc = self.cfg["problem_data"], self.cfg["processes"]
        params = dict(
            problem_data=dict(problem_name=f"{p['problem_name']}_fluid", parallel_type=p["parallel_type"], echo_level=p["echo_level"], start_time=float(t0), end_time=self.end_time),
            solver_settings=ale,
            processes=dict(
                gravity=copy.deepcopy(proc["fluid_gravity"]),
                initial_conditions_process_list=copy.deepcopy(proc["fluid_initial_conditions_process_list"]),
                boundary_conditions_process_list=copy.deepcopy(proc["fluid_boundary_conditions_process_list"]),
                auxiliar_process_list=copy.deepcopy(proc["fluid_auxiliar_process_list"]),
            ),
            output_processes=copy.deepcopy(self.cfg.get("output_processes", {})),
        )
        model = K.Model()
        stage = AppendVtuFluidStage(model, K.Parameters(json.dumps(params)), preserve_vtu=preserve_vtu)
        stage.Initialize()
        mp = model["FluidModelPart"]
        mp.ProcessInfo[K.TIME], mp.ProcessInfo[K.STEP], mp.ProcessInfo[K.DELTA_TIME] = float(t0), int(step0), self.dt
        stage.time = float(t0)
        return model, stage

    @staticmethod
    def _destroy_fluid(stage, model):
        ms = stage._GetSolver().GetMeshMotionSolver()
        if hasattr(ms, "_mesh_motion_solving_strategy"):
            del ms._mesh_motion_solving_strategy
        stage.Finalize()
        del stage, model

    def _build_rigid_body(self):
        p, disc = self.cfg["problem_data"], self.cfg["problem_data"]["disc"]
        mass = float(disc["density"]) * math.pi * self.R * self.R * float(disc.get("thickness", 1.0))
        rb_cfg = copy.deepcopy(self.cfg["solver_settings"]["rigid_body_solver_settings"])
        rb_cfg["time_integration_parameters"]["time_step"] = self.dt
        for dof in rb_cfg["active_dofs"]:
            dof["system_parameters"]["mass"] = 0.5 * mass * self.R * self.R if dof["dof"] == "rotation_z" else mass
        rb_grav = copy.deepcopy(self.cfg["processes"]["rigid_body_gravity"])
        rb_grav[0]["Parameters"]["modulus"] = abs(mass * self.g_y)
        rb_grav[0]["Parameters"]["direction"] = [0.0, -1.0 if self.g_y < 0 else 1.0, 0.0]
        params = dict(
            problem_data=dict(problem_name=f"{p['problem_name']}_rigid_body", start_time=float(p["start_time"]), end_time=self.end_time),
            solver_settings=rb_cfg,
            processes=dict(gravity=rb_grav, initial_conditions_process_list=[], boundary_conditions_process_list=[], auxiliar_process_list=[]),
            output_processes={},
        )
        model = K.Model()
        solver = RigidBodySolver(model, K.Parameters(json.dumps(params)))
        solver.Initialize()
        return model, solver

    def Run(self):
        started = time.perf_counter()
        counts = dict(quality=0, size=0, both=0, rollback=0)
        remesh_total_sec = 0.0
        step, curr_time = 0, 0.0
        curr_disp, curr_vel = np.zeros(3), np.zeros(3)
        ref_center, ref_angle = (self.x0_c, self.y0_c), 0.0

        with tempfile.TemporaryDirectory(prefix="falling_disc_mdpa_") as tmp_dir, Path("remeshing.csv").open("w", newline="") as csv_file:
            tmp_mdpa = Path(tmp_dir) / "fluid.mdpa"
            writer = csv.DictWriter(csv_file, fieldnames=[
                "record_type", "step", "time", "remesh_event", "nodes", "triangles",
                "max_gamma", "max_size_ratio", "remesh_seconds", "smoothing_calls",
                "smoothing_selected", "smoothing_evals", "smoothing_moved",
                "optimizer_seconds", "smoothing_seconds", "total_seconds",
            ])
            writer.writeheader()

            generate_discs_mdpa(tmp_mdpa, self.W, self.H, self._disc_specs(ref_center), self.ops.size_cfg)
            f_model, f_stage = self._build_fluid(tmp_mdpa.with_suffix(""), 0.0, 0, preserve_vtu=False)
            rb_model, rb_solver = self._build_rigid_body()
            self.ops.bind(f_model["FluidModelPart"], f_stage._GetSolver().GetMeshMotionSolver())
            aitken = FSI.AitkenConvergenceAccelerator(K.Parameters(json.dumps(self.acc_cfg)))
            aitken.Initialize()

            def do_remesh(reason, t_now, s_now, center, angle, vel, precomputed=None, max_gamma=0.0, max_size_ratio=0.0):
                nonlocal f_model, f_stage, ref_center, ref_angle, remesh_total_sec
                t0 = time.perf_counter()
                old_mp = f_model["FluidModelPart"]
                stats = self.ops.remesh_mdpa(old_mp, tmp_mdpa, self._disc_specs(center), precomputed=precomputed)
                nm, ns = self._build_fluid(tmp_mdpa.with_suffix(""), t_now, s_now, preserve_vtu=True)
                self.ops.transfer_solution(old_mp, nm["FluidModelPart"], self._disc_states(center, vel), self.g_y)
                self._destroy_fluid(f_stage, f_model)
                f_model, f_stage = nm, ns
                self.ops.bind(f_model["FluidModelPart"], f_stage._GetSolver().GetMeshMotionSolver())
                ref_center, ref_angle = center, angle
                sec = time.perf_counter() - t0
                remesh_total_sec += sec
                counts[reason] += 1
                writer.writerow(dict(
                    record_type="remesh", step=s_now, time=t_now, remesh_event=reason,
                    nodes=stats["nodes"], triangles=stats["triangles"],
                    max_gamma=max_gamma, max_size_ratio=max_size_ratio,
                    remesh_seconds=sec, smoothing_calls=self.ops.smooth_calls,
                    smoothing_selected=self.ops.smooth_selected,
                    smoothing_evals=self.ops.smooth_evals,
                    smoothing_moved=self.ops.smooth_moved,
                    optimizer_seconds=self.ops.optimizer_seconds,
                    smoothing_seconds=self.ops.smooth_seconds,
                    total_seconds=time.perf_counter() - started,
                ))
                csv_file.flush()

            try:
                while curr_time < self.end_time - 1e-12:
                    if (self.y0_c + curr_disp[1]) - self.R <= self.stop_gap:
                        break
                    step += 1
                    prev_disp, prev_vel, prev_time = curr_disp.copy(), curr_vel.copy(), curr_time

                    for attempt in range(2):
                        fluid_mp = f_model["FluidModelPart"]
                        snap = self.ops.snapshot(fluid_mp)
                        next_time = f_stage._GetSolver().AdvanceInTime(prev_time)
                        f_stage.time = next_time
                        f_stage.InitializeSolutionStep()
                        rb_node = rb_solver.rigid_body_model_part.Nodes[1]
                        if attempt == 0:
                            rb_solver.AdvanceInTime(prev_time); rb_solver.InitializeSolutionStep()
                        else:
                            for v in (K.DISPLACEMENT, K.ROTATION, K.VELOCITY, K.ANGULAR_VELOCITY, K.ACCELERATION, K.ANGULAR_ACCELERATION):
                                rb_node.SetSolutionStepValue(v, 0, rb_node.GetSolutionStepValue(v, 1))

                        mesh_solver, fluid_sub = f_stage._GetSolver().GetMeshMotionSolver(), f_stage._GetSolver().GetFluidSolver()
                        disc_mp = fluid_mp.GetSubModelPart("NoSlip2D_Disc")
                        q_vec = K.Vector([prev_disp[0] + self.dt * prev_vel[0], prev_disp[1] + self.dt * prev_vel[1], self.R * (prev_disp[2] + self.dt * prev_vel[2])])
                        aitken.InitializeSolutionStep()
                        inverted = False

                        for _ in range(1, self.max_it + 1):
                            aitken.InitializeNonLinearIteration()
                            trial_c, trial_a = (self.x0_c + q_vec[0], self.y0_c + q_vec[1]), q_vec[2] / self.R
                            KMM.MoveModelPart(disc_mp, [0.0, 0.0, 1.0], trial_a - ref_angle, [ref_center[0], ref_center[1], 0.0], [trial_c[0] - ref_center[0], trial_c[1] - ref_center[1], 0.0])
                            mesh_solver.SolveSolutionStep()
                            inverted = self.ops.determine_inversion(fluid_mp)
                            if inverted:
                                break
                            self.vu.CopyVectorVar(K.MESH_VELOCITY, K.VELOCITY, disc_mp.Nodes)
                            fluid_sub.SolveSolutionStep()
                            rf, rm = K.ForceAndTorqueUtils.ComputeEquivalentForceAndTorque(disc_mp, [trial_c[0], trial_c[1], 0.0], K.REACTION, K.REACTION_MOMENT)
                            rb_node.SetSolutionStepValue(K.FORCE, 0, [-float(rf[0]), -float(rf[1]), 0.0])
                            rb_node.SetSolutionStepValue(K.MOMENT, 0, [0.0, 0.0, -float(rm[2])])
                            rb_solver.SolveSolutionStep()
                            d_rb, rot_rb = rb_node.GetSolutionStepValue(K.DISPLACEMENT, 0), rb_node.GetSolutionStepValue(K.ROTATION, 0)
                            r_arr = np.array([d_rb[0] - q_vec[0], d_rb[1] - q_vec[1], self.R * rot_rb[2] - q_vec[2]])
                            if float(np.linalg.norm(r_arr)) < self.pos_tol:
                                aitken.FinalizeNonLinearIteration(); break
                            aitken.UpdateSolution(K.Vector(r_arr.tolist()), q_vec)
                            aitken.FinalizeNonLinearIteration()

                        aitken.FinalizeSolutionStep()
                        if inverted:
                            if attempt == 0 and self.ops.enable_remesh:
                                self.ops.restore(fluid_mp, snap)
                                fluid_mp.ProcessInfo[K.TIME], fluid_mp.ProcessInfo[K.STEP] = prev_time, step - 1
                                do_remesh("rollback", prev_time, step - 1, (self.x0_c + prev_disp[0], self.y0_c + prev_disp[1]), float(prev_disp[2]), prev_vel)
                                continue
                            raise RuntimeError(f"Mesh inverted at step {step} (t={next_time:.4f}s)")

                        f_stage.FinalizeSolutionStep(); rb_solver.FinalizeSolutionStep()
                        f_stage.OutputSolutionStep(); rb_solver.OutputSolutionStep()
                        d_rb, v_rb = rb_node.GetSolutionStepValue(K.DISPLACEMENT, 0), rb_node.GetSolutionStepValue(K.VELOCITY, 0)
                        rot_rb, omg_rb = rb_node.GetSolutionStepValue(K.ROTATION, 0), rb_node.GetSolutionStepValue(K.ANGULAR_VELOCITY, 0)
                        curr_disp = np.array([d_rb[0], d_rb[1], rot_rb[2]])
                        curr_vel = np.array([v_rb[0], v_rb[1], omg_rb[2]])
                        curr_time = next_time
                        break

                    center = (self.x0_c + float(curr_disp[0]), self.y0_c + float(curr_disp[1]))
                    dec = self.ops.determine_remesh(f_model["FluidModelPart"], self._disc_specs(center))
                    if dec["should_remesh"]:
                        do_remesh(
                            dec["event"], curr_time, step, center, float(curr_disp[2]), curr_vel,
                            precomputed=(dec["coords"], dec["h_target"]),
                            max_gamma=dec["max_gamma"], max_size_ratio=dec["max_size_ratio"],
                        )
            finally:
                mp = f_model["FluidModelPart"]
                writer.writerow(dict(
                    record_type="summary", step=step, time=curr_time,
                    remesh_event=f"total={sum(counts.values())},quality={counts['quality']},size={counts['size']},both={counts['both']},rollback={counts['rollback']}",
                    nodes=mp.NumberOfNodes(), triangles=mp.NumberOfElements(),
                    max_gamma="", max_size_ratio="",
                    remesh_seconds=remesh_total_sec,
                    smoothing_calls=self.ops.smooth_calls,
                    smoothing_selected=self.ops.smooth_selected,
                    smoothing_evals=self.ops.smooth_evals,
                    smoothing_moved=self.ops.smooth_moved,
                    optimizer_seconds=self.ops.optimizer_seconds,
                    smoothing_seconds=self.ops.smooth_seconds,
                    total_seconds=time.perf_counter() - started,
                ))
                csv_file.flush()
                self._destroy_fluid(f_stage, f_model)
                rb_solver.Finalize()
