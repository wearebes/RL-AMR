"""Two-disc Drafting-Kissing-Tumbling (DKT) coupled ALE-Fluid + RigidBody analysis."""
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


def compute_repulsion_forces(
    centers: list[tuple[float, float]],
    radii: list[float],
    densities: list[float],
    thicknesses: list[float],
    gravity_y: float,
    width: float,
    height: float,
    rep_cfg: dict,
) -> tuple[np.ndarray, float, float]:
    """Glowinski et al. (2001) Sec. 8.3 short-range quadratic repulsion forces (particle-particle & particle-wall).

    Returns:
        forces: (N, 2) array of repulsion forces [Fx, Fy] on each disc.
        min_pair_gap: minimum surface-to-surface gap between any two discs.
        max_pair_force: magnitude of maximum pairwise repulsion force.
    """
    n = len(centers)
    forces = np.zeros((n, 2), dtype=np.float64)
    min_pair_gap = float("inf")
    max_pair_force = 0.0

    enable = bool(rep_cfg.get("enable", True))
    rho_f = float(rep_cfg.get("fluid_density", 1000.0))
    p_ratio = float(rep_cfg.get("particle_range_ratio", 0.12))
    w_ratio = float(rep_cfg.get("wall_range_ratio", 0.15))
    eps_p = float(rep_cfg.get("particle_stiffness_eps", 0.01))
    eps_w = float(rep_cfg.get("wall_stiffness_eps", 0.01))
    g_abs = abs(float(gravity_y))

    for i in range(n):
        xi, yi = centers[i]
        ri = radii[i]
        c_i = max(abs(densities[i] - rho_f), 1.0) * math.pi * ri * ri * thicknesses[i] * g_abs

        if enable:
            rho_w = w_ratio * ri
            for gap, nx, ny in (
                (xi - ri, 1.0, 0.0),
                (width - xi - ri, -1.0, 0.0),
                (yi - ri, 0.0, 1.0),
                (height - yi - ri, 0.0, -1.0),
            ):
                if gap < rho_w:
                    pen = (rho_w - max(gap, 0.0)) / rho_w
                    mag = (c_i / eps_w) * (pen * pen)
                    forces[i, 0] += mag * nx
                    forces[i, 1] += mag * ny

        for j in range(i + 1, n):
            xj, yj = centers[j]
            rj = radii[j]
            dx, dy = xi - xj, yi - yj
            dist = math.hypot(dx, dy)
            gap = dist - (ri + rj)
            if gap < min_pair_gap:
                min_pair_gap = gap
            if not enable:
                continue
            r_ref = 0.5 * (ri + rj)
            rho_p = p_ratio * r_ref
            if gap < rho_p:
                if dist <= 1e-15:
                    raise RuntimeError(f"Discs {i} and {j} centers coincided (dist={dist:.3e})")
                c_j = max(abs(densities[j] - rho_f), 1.0) * math.pi * rj * rj * thicknesses[j] * g_abs
                c_ij = 0.5 * (c_i + c_j)
                pen = (rho_p - max(gap, 0.0)) / rho_p
                mag = (c_ij / eps_p) * (pen * pen)
                fx, fy = mag * (dx / dist), mag * (dy / dist)
                forces[i, 0] += fx
                forces[i, 1] += fy
                forces[j, 0] -= fx
                forces[j, 1] -= fy
                if mag > max_pair_force:
                    max_pair_force = mag

    return forces, min_pair_gap, max_pair_force


class DKTAnalysis:
    """Kratos native ALE-Fluid + 2x RigidBody + 6-DOF Aitken + Glowinski repulsion analysis."""

    def __init__(self, case_dir: Path, parameters: dict, remesh_parameters: dict, smoothing_settings: dict | None = None):
        self.case_dir = Path(case_dir)
        self.cfg = parameters
        prob = parameters["problem_data"]
        self.W = float(prob["domain"]["width"])
        self.H = float(prob["domain"]["height"])
        self.g_y = float(prob["gravity"][1])
        self.dt = float(prob["time_step"])
        self.end_time = float(prob["end_time"])
        self.rep_cfg = dict(prob.get("repulsion", {}))

        self.discs_cfg = []
        for d in prob["discs"]:
            self.discs_cfg.append(
                dict(
                    name=str(d["name"]),
                    density=float(d["density"]),
                    radius=float(d["radius"]),
                    thickness=float(d.get("thickness", 1.0)),
                    x0=float(d["initial_center"][0]),
                    y0=float(d["initial_center"][1]),
                )
            )
        self.n_discs = len(self.discs_cfg)

        coup = parameters["solver_settings"]["coupling_settings"]
        self.max_it = int(coup["max_iterations"])
        self.pos_tol = float(coup["position_tolerance"])
        self.stop_gap = float(coup["stop_min_bottom_gap"])
        self.acc_cfg = coup["convergence_accelerator"]

        f_cfg = parameters["solver_settings"]["fluid_ale_solver_settings"]["fluid_solver_settings"]
        self.mat_path = self.case_dir / f_cfg["material_import_settings"]["materials_filename"]
        self.ops = MeshOperations(self.W, self.H, remesh_parameters, smoothing_settings)
        self.vu = K.VariableUtils()

    def _build_fluid(self, mdpa_stem: Path, t0: float, step0: int, preserve_vtu: bool):
        ale = copy.deepcopy(self.cfg["solver_settings"]["fluid_ale_solver_settings"])
        f_cfg = ale["fluid_solver_settings"]
        f_cfg["model_import_settings"]["input_filename"] = str(mdpa_stem)
        f_cfg["material_import_settings"]["materials_filename"] = str(self.mat_path)
        f_cfg["time_stepping"]["time_step"] = self.dt
        p, proc = self.cfg["problem_data"], self.cfg["processes"]
        params = dict(
            problem_data=dict(
                problem_name=f"{p['problem_name']}_fluid",
                parallel_type=p["parallel_type"],
                echo_level=p["echo_level"],
                start_time=float(t0),
                end_time=self.end_time,
            ),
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
        mp.ProcessInfo[K.TIME] = float(t0)
        mp.ProcessInfo[K.STEP] = int(step0)
        mp.ProcessInfo[K.DELTA_TIME] = self.dt
        stage.time = float(t0)
        return model, stage

    @staticmethod
    def _destroy_fluid(stage, model):
        ms = stage._GetSolver().GetMeshMotionSolver()
        if hasattr(ms, "_mesh_motion_solving_strategy"):
            del ms._mesh_motion_solving_strategy
        stage.Finalize()
        del stage, model

    def _build_rigid_body(self, disc: dict):
        p = self.cfg["problem_data"]
        r = disc["radius"]
        mass = disc["density"] * math.pi * r * r * disc["thickness"]
        rb_cfg = copy.deepcopy(self.cfg["solver_settings"]["rigid_body_solver_settings"])
        rb_cfg["time_integration_parameters"]["time_step"] = self.dt
        for dof in rb_cfg["active_dofs"]:
            dof["system_parameters"]["mass"] = 0.5 * mass * r * r if dof["dof"] == "rotation_z" else mass
        rb_grav = copy.deepcopy(self.cfg["processes"]["rigid_body_gravity"])
        rb_grav[0]["Parameters"]["modulus"] = abs(mass * self.g_y)
        rb_grav[0]["Parameters"]["direction"] = [0.0, -1.0 if self.g_y < 0 else 1.0, 0.0]
        params = dict(
            problem_data=dict(
                problem_name=f"{p['problem_name']}_{disc['name']}",
                start_time=float(p["start_time"]),
                end_time=self.end_time,
            ),
            solver_settings=rb_cfg,
            processes=dict(
                gravity=rb_grav,
                initial_conditions_process_list=[],
                boundary_conditions_process_list=[],
                auxiliar_process_list=[],
            ),
            output_processes={},
        )
        model = K.Model()
        solver = RigidBodySolver(model, K.Parameters(json.dumps(params)))
        solver.Initialize()
        return model, solver

    def _disc_specs(self, centers: list[tuple[float, float]]) -> list[dict]:
        return [
            dict(name=d["name"], center=centers[i], radius=d["radius"])
            for i, d in enumerate(self.discs_cfg)
        ]

    def _disc_states(self, centers: list[tuple[float, float]], vels: np.ndarray) -> list[dict]:
        return [
            dict(name=d["name"], center=centers[i], vel=(float(vels[i, 0]), float(vels[i, 1])), omega=float(vels[i, 2]))
            for i, d in enumerate(self.discs_cfg)
        ]

    def Run(self):
        started = time.perf_counter()
        counts = dict(quality=0, size=0, both=0, rollback=0)
        remesh_total_sec = 0.0
        step, curr_time = 0, 0.0

        curr_disp = np.zeros((self.n_discs, 3), dtype=np.float64)
        curr_vel = np.zeros((self.n_discs, 3), dtype=np.float64)
        ref_centers = [(d["x0"], d["y0"]) for d in self.discs_cfg]
        ref_angles = [0.0 for _ in self.discs_cfg]

        radii = [d["radius"] for d in self.discs_cfg]
        densities = [d["density"] for d in self.discs_cfg]
        thicknesses = [d["thickness"] for d in self.discs_cfg]

        with (
            tempfile.TemporaryDirectory(prefix="dkt_mdpa_") as tmp_dir,
            Path("remeshing.csv").open("w", newline="") as csv_file,
            Path("trajectory.csv").open("w", newline="") as traj_file,
        ):
            tmp_mdpa = Path(tmp_dir) / "fluid.mdpa"
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "record_type", "step", "time", "remesh_event", "nodes", "triangles",
                    "max_gamma", "max_size_ratio", "remesh_seconds", "smoothing_calls",
                    "smoothing_moved", "optimizer_seconds", "smoothing_seconds", "total_seconds",
                ],
            )
            writer.writeheader()

            traj_fields = ["step", "time", "fsi_iters", "gap_12", "min_wall_gap", "f_rep_12"]
            for i in range(1, self.n_discs + 1):
                traj_fields += [f"x{i}", f"y{i}", f"vx{i}", f"vy{i}", f"omega{i}"]
            traj_writer = csv.DictWriter(traj_file, fieldnames=traj_fields)
            traj_writer.writeheader()

            init_stats = generate_discs_mdpa(tmp_mdpa, self.W, self.H, self._disc_specs(ref_centers), self.ops.size_cfg)
            print(
                f"[DKT] Initial mesh: {init_stats['nodes']} nodes, {init_stats['triangles']} triangles, "
                f"max_gamma={init_stats['max_radius_ratio']:.2f}, min_q={init_stats['min_mean_ratio']:.3f}",
                flush=True,
            )

            f_model, f_stage = self._build_fluid(tmp_mdpa.with_suffix(""), 0.0, 0, preserve_vtu=False)
            rb_pairs = [self._build_rigid_body(d) for d in self.discs_cfg]
            rb_models = [m for m, _ in rb_pairs]
            rb_solvers = [s for _, s in rb_pairs]
            self.ops.bind(f_model["FluidModelPart"], f_stage._GetSolver().GetMeshMotionSolver())
            aitken = FSI.AitkenConvergenceAccelerator(K.Parameters(json.dumps(self.acc_cfg)))
            aitken.Initialize()

            def do_remesh(reason, t_now, s_now, centers, angles, vels, precomputed=None, max_gamma=0.0, max_size_ratio=0.0):
                nonlocal f_model, f_stage, ref_centers, ref_angles, remesh_total_sec
                t0 = time.perf_counter()
                old_mp = f_model["FluidModelPart"]
                specs = self._disc_specs(centers)
                stats = self.ops.remesh_mdpa(old_mp, tmp_mdpa, specs, precomputed=precomputed)
                nm, ns = self._build_fluid(tmp_mdpa.with_suffix(""), t_now, s_now, preserve_vtu=True)
                self.ops.transfer_solution(old_mp, nm["FluidModelPart"], self._disc_states(centers, vels), self.g_y)
                self._destroy_fluid(f_stage, f_model)
                f_model, f_stage = nm, ns
                self.ops.bind(f_model["FluidModelPart"], f_stage._GetSolver().GetMeshMotionSolver())
                ref_centers = list(centers)
                ref_angles = list(angles)
                sec = time.perf_counter() - t0
                remesh_total_sec += sec
                counts[reason] += 1
                writer.writerow(
                    dict(
                        record_type="remesh",
                        step=s_now,
                        time=t_now,
                        remesh_event=reason,
                        nodes=stats["nodes"],
                        triangles=stats["triangles"],
                        max_gamma=max_gamma,
                        max_size_ratio=max_size_ratio,
                        remesh_seconds=sec,
                        smoothing_calls=self.ops.smooth_calls,
                        smoothing_moved=self.ops.smooth_moved,
                        optimizer_seconds=self.ops.optimizer_seconds,
                        smoothing_seconds=self.ops.smooth_seconds,
                        total_seconds=time.perf_counter() - started,
                    )
                )
                csv_file.flush()
                print(
                    f"[DKT] Remesh #{sum(counts.values())} ({reason}) at step={s_now} t={t_now:.3f}s -> "
                    f"{stats['nodes']} nodes / {stats['triangles']} tris in {sec:.2f}s",
                    flush=True,
                )

            try:
                while curr_time < self.end_time - 1e-12:
                    min_bottom_gap = min(
                        (d["y0"] + float(curr_disp[i, 1])) - d["radius"]
                        for i, d in enumerate(self.discs_cfg)
                    )
                    if min_bottom_gap <= self.stop_gap:
                        print(f"[DKT] Reached stop_min_bottom_gap ({min_bottom_gap:.4e} <= {self.stop_gap:.4e}) at t={curr_time:.3f}s", flush=True)
                        break

                    step += 1
                    prev_disp, prev_vel, prev_time = curr_disp.copy(), curr_vel.copy(), curr_time
                    fsi_iters_done = 0
                    last_gap_12 = float("inf")
                    last_f_rep_12 = 0.0

                    for attempt in range(2):
                        fluid_mp = f_model["FluidModelPart"]
                        snap = self.ops.snapshot(fluid_mp)
                        next_time = f_stage._GetSolver().AdvanceInTime(prev_time)
                        f_stage.time = next_time
                        f_stage.InitializeSolutionStep()

                        rb_nodes = [s.rigid_body_model_part.Nodes[1] for s in rb_solvers]
                        if attempt == 0:
                            for s in rb_solvers:
                                s.AdvanceInTime(prev_time)
                                s.InitializeSolutionStep()
                        else:
                            for rb_node in rb_nodes:
                                for v in (K.DISPLACEMENT, K.ROTATION, K.VELOCITY, K.ANGULAR_VELOCITY, K.ACCELERATION, K.ANGULAR_ACCELERATION):
                                    rb_node.SetSolutionStepValue(v, 0, rb_node.GetSolutionStepValue(v, 1))

                        mesh_solver = f_stage._GetSolver().GetMeshMotionSolver()
                        fluid_sub = f_stage._GetSolver().GetFluidSolver()
                        disc_mps = [fluid_mp.GetSubModelPart(f"NoSlip2D_{d['name']}") for d in self.discs_cfg]

                        q_init = []
                        for i, d in enumerate(self.discs_cfg):
                            q_init.extend(
                                [
                                    prev_disp[i, 0] + self.dt * prev_vel[i, 0],
                                    prev_disp[i, 1] + self.dt * prev_vel[i, 1],
                                    d["radius"] * (prev_disp[i, 2] + self.dt * prev_vel[i, 2]),
                                ]
                            )
                        q_vec = K.Vector(q_init)
                        aitken.InitializeSolutionStep()
                        inverted = False

                        for it in range(1, self.max_it + 1):
                            fsi_iters_done = it
                            aitken.InitializeNonLinearIteration()

                            trial_centers = []
                            for i, d in enumerate(self.discs_cfg):
                                cx = d["x0"] + float(q_vec[3 * i])
                                cy = d["y0"] + float(q_vec[3 * i + 1])
                                ang = float(q_vec[3 * i + 2]) / d["radius"]
                                trial_centers.append((cx, cy))
                                KMM.MoveModelPart(
                                    disc_mps[i],
                                    [0.0, 0.0, 1.0],
                                    ang - ref_angles[i],
                                    [ref_centers[i][0], ref_centers[i][1], 0.0],
                                    [cx - ref_centers[i][0], cy - ref_centers[i][1], 0.0],
                                )

                            mesh_solver.SolveSolutionStep()
                            inverted = self.ops.determine_inversion(fluid_mp)
                            if inverted:
                                break

                            for disc_mp in disc_mps:
                                self.vu.CopyVectorVar(K.MESH_VELOCITY, K.VELOCITY, disc_mp.Nodes)
                            fluid_sub.SolveSolutionStep()

                            rep_forces, last_gap_12, last_f_rep_12 = compute_repulsion_forces(
                                trial_centers, radii, densities, thicknesses, self.g_y, self.W, self.H, self.rep_cfg
                            )

                            r_list = []
                            for i, d in enumerate(self.discs_cfg):
                                cx, cy = trial_centers[i]
                                rf, rm = K.ForceAndTorqueUtils.ComputeEquivalentForceAndTorque(
                                    disc_mps[i], [cx, cy, 0.0], K.REACTION, K.REACTION_MOMENT
                                )
                                rb_nodes[i].SetSolutionStepValue(
                                    K.FORCE, 0, [-float(rf[0]) + float(rep_forces[i, 0]), -float(rf[1]) + float(rep_forces[i, 1]), 0.0]
                                )
                                rb_nodes[i].SetSolutionStepValue(K.MOMENT, 0, [0.0, 0.0, -float(rm[2])])
                                rb_solvers[i].SolveSolutionStep()

                                d_rb = rb_nodes[i].GetSolutionStepValue(K.DISPLACEMENT, 0)
                                rot_rb = rb_nodes[i].GetSolutionStepValue(K.ROTATION, 0)
                                r_list.extend(
                                    [
                                        float(d_rb[0]) - float(q_vec[3 * i]),
                                        float(d_rb[1]) - float(q_vec[3 * i + 1]),
                                        d["radius"] * float(rot_rb[2]) - float(q_vec[3 * i + 2]),
                                    ]
                                )

                            if float(np.linalg.norm(r_list)) < self.pos_tol:
                                aitken.FinalizeNonLinearIteration()
                                break
                            aitken.UpdateSolution(K.Vector(r_list), q_vec)
                            aitken.FinalizeNonLinearIteration()

                        aitken.FinalizeSolutionStep()
                        if inverted:
                            if attempt == 0 and self.ops.enable_remesh:
                                self.ops.restore(fluid_mp, snap)
                                fluid_mp.ProcessInfo[K.TIME] = prev_time
                                fluid_mp.ProcessInfo[K.STEP] = step - 1
                                prev_centers = [(d["x0"] + float(prev_disp[i, 0]), d["y0"] + float(prev_disp[i, 1])) for i, d in enumerate(self.discs_cfg)]
                                prev_angles = [float(prev_disp[i, 2]) for i in range(self.n_discs)]
                                do_remesh("rollback", prev_time, step - 1, prev_centers, prev_angles, prev_vel)
                                continue
                            raise RuntimeError(f"Mesh inverted at step {step} (t={next_time:.4f}s)")

                        f_stage.FinalizeSolutionStep()
                        for s in rb_solvers:
                            s.FinalizeSolutionStep()
                        f_stage.OutputSolutionStep()
                        for s in rb_solvers:
                            s.OutputSolutionStep()

                        for i in range(self.n_discs):
                            d_rb = rb_nodes[i].GetSolutionStepValue(K.DISPLACEMENT, 0)
                            v_rb = rb_nodes[i].GetSolutionStepValue(K.VELOCITY, 0)
                            rot_rb = rb_nodes[i].GetSolutionStepValue(K.ROTATION, 0)
                            omg_rb = rb_nodes[i].GetSolutionStepValue(K.ANGULAR_VELOCITY, 0)
                            curr_disp[i] = [float(d_rb[0]), float(d_rb[1]), float(rot_rb[2])]
                            curr_vel[i] = [float(v_rb[0]), float(v_rb[1]), float(omg_rb[2])]
                        curr_time = next_time
                        break

                    centers = [(d["x0"] + float(curr_disp[i, 0]), d["y0"] + float(curr_disp[i, 1])) for i, d in enumerate(self.discs_cfg)]
                    angles = [float(curr_disp[i, 2]) for i in range(self.n_discs)]
                    min_wall_gap = min(
                        min(cx - d["radius"], self.W - cx - d["radius"], cy - d["radius"], self.H - cy - d["radius"])
                        for (cx, cy), d in zip(centers, self.discs_cfg)
                    )
                    _, gap_12, f_rep_12 = compute_repulsion_forces(
                        centers, radii, densities, thicknesses, self.g_y, self.W, self.H, self.rep_cfg
                    )
                    traj_row = dict(
                        step=step,
                        time=curr_time,
                        fsi_iters=fsi_iters_done,
                        gap_12=gap_12,
                        min_wall_gap=min_wall_gap,
                        f_rep_12=f_rep_12,
                    )
                    for i in range(self.n_discs):
                        traj_row[f"x{i + 1}"] = centers[i][0]
                        traj_row[f"y{i + 1}"] = centers[i][1]
                        traj_row[f"vx{i + 1}"] = float(curr_vel[i, 0])
                        traj_row[f"vy{i + 1}"] = float(curr_vel[i, 1])
                        traj_row[f"omega{i + 1}"] = float(curr_vel[i, 2])
                    traj_writer.writerow(traj_row)
                    if step % 20 == 0:
                        traj_file.flush()
                    if step % 100 == 0:
                        print(
                            f"[DKT] step={step} t={curr_time:.3f}s iters={fsi_iters_done} "
                            f"c1=({centers[0][0]*100:.3f},{centers[0][1]*100:.3f})cm "
                            f"c2=({centers[1][0]*100:.3f},{centers[1][1]*100:.3f})cm "
                            f"gap12={gap_12/radii[0]:.3f}R elapsed={time.perf_counter()-started:.1f}s",
                            flush=True,
                        )

                    dec = self.ops.determine_remesh(f_model["FluidModelPart"], self._disc_specs(centers))
                    if dec["should_remesh"]:
                        do_remesh(
                            dec["event"],
                            curr_time,
                            step,
                            centers,
                            angles,
                            curr_vel,
                            precomputed=(dec["coords"], dec["h_target"]),
                            max_gamma=dec["max_gamma"],
                            max_size_ratio=dec["max_size_ratio"],
                        )
            finally:
                mp = f_model["FluidModelPart"]
                writer.writerow(
                    dict(
                        record_type="summary",
                        step=step,
                        time=curr_time,
                        remesh_event=f"total={sum(counts.values())},quality={counts['quality']},size={counts['size']},both={counts['both']},rollback={counts['rollback']}",
                        nodes=mp.NumberOfNodes(),
                        triangles=mp.NumberOfElements(),
                        max_gamma="",
                        max_size_ratio="",
                        remesh_seconds=remesh_total_sec,
                        smoothing_calls=self.ops.smooth_calls,
                        smoothing_moved=self.ops.smooth_moved,
                        optimizer_seconds=self.ops.optimizer_seconds,
                        smoothing_seconds=self.ops.smooth_seconds,
                        total_seconds=time.perf_counter() - started,
                    )
                )
                csv_file.flush()
                traj_file.flush()
                self._destroy_fluid(f_stage, f_model)
                for s in rb_solvers:
                    s.Finalize()
                del rb_models
