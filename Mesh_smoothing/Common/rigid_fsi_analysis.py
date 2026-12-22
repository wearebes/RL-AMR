"""Standard Kratos AnalysisStage for N-body rigid-disc ALE FSI with Gmsh remeshing."""
import copy
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import KratosMultiphysics as K
from KratosMultiphysics.analysis_stage import AnalysisStage
import KratosMultiphysics.FSIApplication as FSI
import KratosMultiphysics.MeshMovingApplication as KMM
import KratosMultiphysics.MappingApplication  # noqa: F401
from KratosMultiphysics.FluidDynamicsApplication.fluid_dynamics_analysis import FluidDynamicsAnalysis
from KratosMultiphysics.CoSimulationApplication.solver_wrappers.rigid_body.rigid_body_solver import RigidBodySolver

from .gmsh_remesh import (
    compute_target_size,
    extract_unique_edges,
    generate_mesh,
    get_step_var,
    populate_fluid,
    transfer_fluid_history,
    triangle_jacobian_and_gamma,
    triangle_min_jacobian,
)


def fit_circle_2d(xy: np.ndarray) -> tuple[float, float, float]:
    a = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))])
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    c, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    xc, yc = float(c[0]), float(c[1])
    r = math.sqrt(max(float(c[2]) + xc * xc + yc * yc, 0.0))
    return xc, yc, r


def compute_repulsion_forces(
    centers: list[tuple[float, float]],
    radii: list[float],
    densities: list[float],
    thicknesses: list[float],
    fluid_density: float,
    gravity_y: float,
    width: float,
    height: float,
    rep_cfg: dict,
) -> tuple[np.ndarray, float, float]:
    """Glowinski et al. (2001) Sec. 8.3 short-range quadratic repulsion forces."""
    n = len(centers)
    forces = np.zeros((n, 2), dtype=np.float64)
    min_pair_gap = float("inf")
    max_pair_force = 0.0
    enable = bool(rep_cfg.get("enable", False))
    p_ratio = float(rep_cfg.get("particle_range_ratio", 0.08))
    w_ratio = float(rep_cfg.get("wall_range_ratio", 0.15))
    eps_p = float(rep_cfg.get("particle_stiffness_eps", 0.01))
    eps_w = float(rep_cfg.get("wall_stiffness_eps", 0.01))
    g_abs = abs(float(gravity_y))

    for i in range(n):
        xi, yi = centers[i]
        ri = radii[i]
        c_i = max(abs(densities[i] - fluid_density), 1.0) * math.pi * ri * ri * thicknesses[i] * g_abs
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
            rho_p = p_ratio * 0.5 * (ri + rj)
            if gap < rho_p:
                if dist <= 1e-15:
                    raise RuntimeError(f"Discs {i} and {j} coincided")
                c_j = max(abs(densities[j] - fluid_density), 1.0) * math.pi * rj * rj * thicknesses[j] * g_abs
                pen = (rho_p - max(gap, 0.0)) / rho_p
                mag = (0.5 * (c_i + c_j) / eps_p) * (pen * pen)
                fx, fy = mag * (dx / dist), mag * (dy / dist)
                forces[i, 0] += fx
                forces[i, 1] += fy
                forces[j, 0] -= fx
                forces[j, 1] -= fy
                if mag > max_pair_force:
                    max_pair_force = mag
    return forces, min_pair_gap, max_pair_force


class _RemeshedFluidStage(FluidDynamicsAnalysis):
    def _CreateProcesses(self, parameter_name, initialization_order):
        # Kratos VTK otherwise deletes earlier steps when the fluid stage restarts.
        if parameter_name != "output_processes":
            return super()._CreateProcesses(parameter_name, initialization_order)
        info = self._GetSolver().GetComputingModelPart().ProcessInfo
        restarted = info[K.IS_RESTARTED]
        info[K.IS_RESTARTED] = True
        try:
            return super()._CreateProcesses(parameter_name, initialization_order)
        finally:
            info[K.IS_RESTARTED] = restarted


class _SolverProxy:
    """Thin solver proxy exposing .mesh_solver to match Kratos FsiAnalysis interface."""

    def __init__(self, stage: "RigidFsiAnalysis"):
        self._stage = stage
        self.mesh_solver = None

    def AddVariables(self):
        pass

    def SolveSolutionStep(self):
        return self._stage._solve_coupled_step()


class RigidFsiAnalysis(AnalysisStage):
    """Kratos AnalysisStage coupling Monolithic ALE fluid with N rigid bodies and Gmsh remeshing."""

    _HISTORY_VAR_NAMES = (
        "VELOCITY",
        "ACCELERATION",
        "PRESSURE",
        "MESH_DISPLACEMENT",
        "MESH_VELOCITY",
        "MESH_ACCELERATION",
    )

    def __init__(self, model: K.Model, project_parameters: K.Parameters):
        self.cfg = json.loads(project_parameters.WriteJsonString())
        self._solver = _SolverProxy(self)
        self.vu = K.VariableUtils()
        super().__init__(model, project_parameters)

        prob = self.cfg["problem_data"]
        self.start_time = float(prob["start_time"])
        self.end_time = float(prob["end_time"])
        self.time = self.start_time
        self.step = 0

        s_cfg = self.cfg["solver_settings"]
        self.f_settings = s_cfg["fluid_solver_settings"]
        self.m_settings = s_cfg["mesh_solver_settings"]
        self.st_settings = s_cfg["structure_solver_settings"]
        self.coup_settings = s_cfg["coupling_settings"]
        self.remesh_cfg = dict(s_cfg.get("remeshing_settings", {"enable_remesh": False}))

        self.dt = float(self.f_settings["time_stepping"]["time_step"])
        self.max_it = int(self.coup_settings["nl_max_it"])
        self.pos_tol = float(self.coup_settings["nl_tol"])
        self.stop_gap = float(self.coup_settings.get("stop_min_bottom_gap", 0.0))
        self.rep_cfg = dict(self.st_settings.get("repulsion_settings", {"enable": False}))

        grav_p = self.cfg["processes"]["fluid_gravity"][0]["Parameters"]
        self.g_y = float(grav_p["modulus"]) * float(grav_p["direction"][1])

        self.remesh_count = 0
        self.remesh_seconds = 0.0

        self.f_model = None
        self.f_stage = None
        self.rb_models = []
        self.rb_solvers = []
        self.aitken = None

        self.width = self.height = 0.0
        self.fluid_density = 1000.0
        self.fluid_viscosity = 0.01
        self.discs = []
        self.curr_disp = None
        self.curr_vel = None
        self.ref_centers = []
        self.ref_angles = []
        self.triangles = None
        self.unique_edges = None

    def _GetSolver(self):
        return self._solver

    @staticmethod
    def _parse_mdpa_header_sizing(mdpa_stem: str) -> dict:
        mdpa_path = Path(mdpa_stem).with_suffix(".mdpa")
        if not mdpa_path.is_file():
            return {}
        with mdpa_path.open("r") as f:
            first_line = f.readline()
        out = {}
        for k, v in re.findall(r"(h_min|h_max|N_kappa)=([0-9.eE+-]+)", first_line):
            out[k] = int(float(v)) if k == "N_kappa" else float(v)
        return out

    def _load_structure_materials(self, n_bodies: int, body_entries: list[dict]) -> list[tuple[float, float]]:
        mat_file = Path(self.st_settings["material_import_settings"]["materials_filename"])
        mat_data = json.loads(mat_file.read_text())
        props = mat_data["properties"]
        by_name = {p.get("model_part_name", ""): p["Material"]["Variables"] for p in props}
        default_vars = props[0]["Material"]["Variables"]
        result = []
        for i in range(n_bodies):
            b = body_entries[i]
            v = by_name.get(b["sub_model_part_name"]) or by_name.get("Structure") or default_vars
            rho = float(b.get("density", v["DENSITY"]))
            thick = float(b.get("thickness", v.get("THICKNESS", 1.0)))
            result.append((rho, thick))
        return result

    def _build_fluid_stage(self, t0: float, step0: int, mesh=None):
        f_cfg = copy.deepcopy(self.f_settings)
        if mesh is not None:
            f_cfg["model_import_settings"]["input_type"] = "use_input_model_part"
        ale_solver = dict(
            solver_type="ale_fluid",
            ale_boundary_parts=[b["sub_model_part_name"] for b in self.st_settings["bodies"]],
            mesh_motion_solver_settings=copy.deepcopy(self.m_settings),
            fluid_solver_settings=f_cfg,
        )
        proc = self.cfg["processes"]
        params = dict(
            problem_data=dict(
                problem_name=f"{self.cfg['problem_data']['problem_name']}_fluid",
                parallel_type=self.parallel_type,
                echo_level=self.echo_level,
                start_time=float(t0),
                end_time=self.end_time,
            ),
            solver_settings=ale_solver,
            processes=dict(
                gravity=copy.deepcopy(proc["fluid_gravity"]),
                initial_conditions_process_list=copy.deepcopy(proc["fluid_initial_conditions_process_list"]),
                boundary_conditions_process_list=copy.deepcopy(proc["fluid_boundary_conditions_process_list"]),
                auxiliar_process_list=copy.deepcopy(proc["fluid_auxiliar_process_list"]),
            ),
            output_processes=copy.deepcopy(self.cfg.get("output_processes", {})),
        )
        model = K.Model()
        stage_cls = FluidDynamicsAnalysis if mesh is None else _RemeshedFluidStage
        stage = stage_cls(model, K.Parameters(json.dumps(params)))
        mp = model["FluidModelPart"]
        mp.ProcessInfo[K.TIME] = float(t0)
        mp.ProcessInfo[K.STEP] = int(step0)
        mp.ProcessInfo[K.DELTA_TIME] = self.dt
        if mesh is not None:
            populate_fluid(mp, mesh)
        stage.Initialize()
        mp.ProcessInfo[K.TIME] = float(t0)
        mp.ProcessInfo[K.STEP] = int(step0)
        mp.ProcessInfo[K.DELTA_TIME] = self.dt
        stage.time = float(t0)
        return model, stage

    @staticmethod
    def _destroy_fluid_stage(stage, model):
        if stage is None:
            return
        ms = stage._GetSolver().GetMeshMotionSolver()
        if hasattr(ms, "_mesh_motion_solving_strategy"):
            del ms._mesh_motion_solving_strategy
        stage.Finalize()
        del stage, model

    def _build_rigid_body_solver(self, disc: dict):
        r = disc["radius"]
        mass = disc["density"] * math.pi * r * r * disc["thickness"]
        rho_inf = float(self.st_settings.get("time_integration_parameters", {}).get("rho_inf", 0.5))
        rb_cfg = dict(
            domain_size=3,
            echo_level=0,
            buffer_size=3,
            time_integration_parameters=dict(rho_inf=rho_inf, time_step=self.dt),
            active_dofs=[
                dict(dof="displacement_x", constrained=False, system_parameters=dict(mass=mass, stiffness=0.0, damping=0.0)),
                dict(dof="displacement_y", constrained=False, system_parameters=dict(mass=mass, stiffness=0.0, damping=0.0)),
                dict(dof="rotation_z", constrained=False, system_parameters=dict(mass=0.5 * mass * r * r, stiffness=0.0, damping=0.0)),
            ],
        )
        grav_proc = [
            dict(
                python_module="assign_vector_by_direction_process",
                kratos_module="KratosMultiphysics",
                process_name="AssignVectorByDirectionProcess",
                Parameters=dict(
                    model_part_name="Main.RigidBody",
                    variable_name="BODY_FORCE",
                    modulus=abs(mass * self.g_y),
                    constrained=False,
                    direction=[0.0, -1.0 if self.g_y < 0 else 1.0, 0.0],
                ),
            )
        ]
        params = dict(
            problem_data=dict(
                problem_name=f"{self.cfg['problem_data']['problem_name']}_{disc['sub_name']}",
                start_time=self.start_time,
                end_time=self.end_time,
            ),
            solver_settings=rb_cfg,
            processes=dict(
                gravity=grav_proc,
                initial_conditions_process_list=[],
                boundary_conditions_process_list=[],
                auxiliar_process_list=[],
            ),
            output_processes={},
        )
        rb_model = K.Model()
        solver = RigidBodySolver(rb_model, K.Parameters(json.dumps(params)))
        solver.Initialize()
        return rb_model, solver

    def _refresh_topology_cache(self, fluid_mp):
        id2idx = {node.Id: i for i, node in enumerate(fluid_mp.Nodes)}
        self.triangles = np.array(
            [[id2idx[n.Id] for n in e.GetNodes()] for e in fluid_mp.Elements],
            dtype=np.int64,
        )
        self.smoothing_topology = (fluid_mp, self.triangles)
        self.unique_edges = extract_unique_edges(self.triangles)
        self.edge_counts = np.bincount(self.unique_edges.ravel(), minlength=len(id2idx))
        self._solver.mesh_solver = self.f_stage._GetSolver().GetMeshMotionSolver()
        smoother = getattr(self, "smoother", None)
        if smoother is not None:
            smoother.detach()
            if smoother.settings.get("enable", False):
                smoother.bind(self._solver.mesh_solver, self.smoothing_topology)

    def Initialize(self):
        init_stem = self.f_settings["model_import_settings"]["input_filename"]
        header_sizing = self._parse_mdpa_header_sizing(init_stem)
        self.f_model, self.f_stage = self._build_fluid_stage(self.start_time, 0)
        fluid_mp = self.f_model["FluidModelPart"]
        self._refresh_topology_cache(fluid_mp)

        wall_mp = fluid_mp.GetSubModelPart("NoSlip2D_OuterWalls")
        wall_pts = np.asarray(self.vu.GetInitialPositionsVector(wall_mp.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        self.width = float(wall_pts[:, 0].max() - wall_pts[:, 0].min())
        self.height = float(wall_pts[:, 1].max() - wall_pts[:, 1].min())
        n0 = next(iter(fluid_mp.Nodes))
        self.fluid_density = float(n0.GetSolutionStepValue(K.DENSITY, 0))
        self.fluid_viscosity = float(n0.GetSolutionStepValue(K.VISCOSITY, 0))

        body_entries = self.st_settings["bodies"]
        mat_props = self._load_structure_materials(len(body_entries), body_entries)
        no_skin = self.f_settings.get("no_skin_parts", [])
        self.discs = []
        disc_edge_lens = []
        for idx, b in enumerate(body_entries):
            sub_name = str(b["sub_model_part_name"])
            suffix = sub_name.replace("NoSlip2D_", "")
            default_ale = f"ALEMeshDisplacementBC2D_{suffix}"
            ale_name = str(b.get("ale_sub_model_part_name") or (default_ale if default_ale in no_skin else sub_name))
            sub_mp = fluid_mp.GetSubModelPart(sub_name)
            d_pts = np.asarray(self.vu.GetInitialPositionsVector(sub_mp.Nodes, 3), dtype=np.float64).reshape(-1, 3)
            xc, yc, r = fit_circle_2d(d_pts[:, :2])
            if "initial_center" in b:
                xc, yc = float(b["initial_center"][0]), float(b["initial_center"][1])
            if "radius" in b:
                r = float(b["radius"])
            n_kappa = int(sub_mp.NumberOfConditions()) or int(header_sizing.get("N_kappa", 152))
            for cond in sub_mp.Conditions:
                g = cond.GetGeometry()
                disc_edge_lens.append(math.hypot(g[1].X0 - g[0].X0, g[1].Y0 - g[0].Y0))
            rho, thick = mat_props[idx]
            self.discs.append(
                dict(sub_name=sub_name, ale_name=ale_name, x0=xc, y0=yc, radius=r, density=rho, thickness=thick, n_kappa=n_kappa)
            )

        wall_edge_lens = [
            math.hypot(c.GetGeometry()[1].X0 - c.GetGeometry()[0].X0, c.GetGeometry()[1].Y0 - c.GetGeometry()[0].Y0)
            for c in wall_mp.Conditions
        ]
        inferred_h_min = float(header_sizing.get("h_min") or np.mean(disc_edge_lens))
        inferred_h_max = float(header_sizing.get("h_max") or np.percentile(wall_edge_lens, 95.0))
        if not self.remesh_cfg.get("h_min"):
            self.remesh_cfg["h_min"] = inferred_h_min
        if not self.remesh_cfg.get("h_max"):
            self.remesh_cfg["h_max"] = inferred_h_max
        self.remesh_cfg.setdefault("curvature_segments_N_kappa", self.discs[0]["n_kappa"])

        n_d = len(self.discs)
        self.curr_disp = np.zeros((n_d, 3), dtype=np.float64)
        self.curr_vel = np.zeros((n_d, 3), dtype=np.float64)
        self.ref_centers = [(d["x0"], d["y0"]) for d in self.discs]
        self.ref_angles = [0.0 for _ in self.discs]

        for d in self.discs:
            m_rb, s_rb = self._build_rigid_body_solver(d)
            self.rb_models.append(m_rb)
            self.rb_solvers.append(s_rb)

        acc_cfg = self.coup_settings["coupling_strategy_settings"]
        self.aitken = FSI.AitkenConvergenceAccelerator(K.Parameters(json.dumps(acc_cfg)))
        self.aitken.Initialize()

    def KeepAdvancingSolutionLoop(self):
        if self.time >= self.end_time - 1e-12:
            return False
        min_bottom_gap = min((d["y0"] + float(self.curr_disp[i, 1])) - d["radius"] for i, d in enumerate(self.discs))
        return min_bottom_gap > self.stop_gap

    def _AdvanceTime(self):
        self.step += 1
        return self.time + self.dt

    def InitializeSolutionStep(self):
        pass

    def _coords(self, fluid_mp) -> np.ndarray:
        return np.asarray(self.vu.GetCurrentPositionsVector(fluid_mp.Nodes, 3), dtype=np.float64).reshape(-1, 3)

    def _velocities(self, fluid_mp) -> np.ndarray:
        return np.asarray(self.vu.GetSolutionStepValuesVector(fluid_mp.Nodes, K.VELOCITY, 0, 3), dtype=np.float64).reshape(-1, 3)

    def _snapshot(self, fluid_mp):
        """Save accepted coordinates and ONLY the oldest buffer slot overwritten by AdvanceInTime."""
        nodes = fluid_mp.Nodes
        last_slot = fluid_mp.GetBufferSize() - 1
        pos = self.vu.GetCurrentPositionsVector(nodes, 3)
        oldest = {}
        for name in self._HISTORY_VAR_NAMES:
            var = getattr(K, name, None)
            if var is not None and fluid_mp.HasNodalSolutionStepVariable(var):
                oldest[var] = get_step_var(self.vu, nodes, var, last_slot)
        return pos, oldest

    def _restore(self, fluid_mp, snap):
        """Unshift AdvanceInTime buffer (slot 1 -> 0, slot 2 -> 1, saved_oldest -> last_slot) and restore positions."""
        nodes = fluid_mp.Nodes
        buf = fluid_mp.GetBufferSize()
        pos, oldest = snap
        self.vu.SetCurrentPositionsVector(nodes, pos)
        for var, saved_last in oldest.items():
            for b in range(buf - 1):
                self.vu.SetSolutionStepValuesVector(nodes, var, get_step_var(self.vu, nodes, var, b + 1), b)
            self.vu.SetSolutionStepValuesVector(nodes, var, saved_last, buf - 1)

    def _edge_lengths(self, pts):
        xy = pts[:, :2]
        a, b = self.unique_edges.T
        return np.linalg.norm(xy[b] - xy[a], axis=1)

    def _do_remesh(self, centers, angles, vels, precomputed=None):
        t0 = time.perf_counter()
        old = self.f_model["FluidModelPart"]
        if precomputed is None:
            pts = self._coords(old)
            sizes = compute_target_size(
                pts, self._velocities(old), self.triangles, self.unique_edges,
                self.discs, centers, self.width, self.height, self.remesh_cfg,
            )
        else:
            pts, sizes = precomputed
        mesh = generate_mesh(self.width, self.height, self.discs, centers,
                             pts, self.triangles, sizes, self.remesh_cfg)
        if triangle_min_jacobian(mesh[0], mesh[1] - 1) <= 0:
            raise RuntimeError("Gmsh produced inverted fluid elements")
        model, stage = self._build_fluid_stage(old.ProcessInfo[K.TIME], old.ProcessInfo[K.STEP], mesh)
        fluid_mp = model["FluidModelPart"]
        transfer_fluid_history(self.vu, old, fluid_mp, self._HISTORY_VAR_NAMES)
        wall_mp = fluid_mp.GetSubModelPart("NoSlip2D_OuterWalls")
        buf = fluid_mp.GetBufferSize()

        # Enforce exact no-slip wall and rigid-body disc velocities
        w_zeros = K.Vector(np.zeros(3 * wall_mp.NumberOfNodes()))
        has_macc = fluid_mp.HasNodalSolutionStepVariable(K.MESH_ACCELERATION)
        for b in range(buf):
            self.vu.SetSolutionStepValuesVector(wall_mp.Nodes, K.VELOCITY, w_zeros, b)
            self.vu.SetSolutionStepValuesVector(wall_mp.Nodes, K.MESH_VELOCITY, w_zeros, b)
            if has_macc:
                self.vu.SetSolutionStepValuesVector(wall_mp.Nodes, K.MESH_ACCELERATION, w_zeros, b)

        for idx, d in enumerate(self.discs):
            disc_mp = fluid_mp.GetSubModelPart(d["sub_name"])
            dpts = np.asarray(self.vu.GetCurrentPositionsVector(disc_mp.Nodes, 3)).reshape(-1, 3)
            cx, cy = float(centers[idx][0]), float(centers[idx][1])
            vx, vy, omega = float(vels[idx, 0]), float(vels[idx, 1]), float(vels[idx, 2])
            dv = np.zeros_like(dpts)
            dv[:, 0] = vx - omega * (dpts[:, 1] - cy)
            dv[:, 1] = vy + omega * (dpts[:, 0] - cx)
            dv_vec = K.Vector(dv.ravel())
            self.vu.SetSolutionStepValuesVector(disc_mp.Nodes, K.VELOCITY, dv_vec, 0)
            self.vu.SetSolutionStepValuesVector(disc_mp.Nodes, K.MESH_VELOCITY, dv_vec, 0)

        if getattr(self, "smoother", None) is not None:
            self.smoother.detach()
        self._destroy_fluid_stage(self.f_stage, self.f_model)
        self.f_model, self.f_stage = model, stage
        self._refresh_topology_cache(fluid_mp)
        self.ref_centers = list(centers)
        self.ref_angles = list(angles)
        self.remesh_count += 1
        self.remesh_seconds += time.perf_counter() - t0

    def _solve_coupled_step(self) -> bool:
        prev_time = self.time - self.dt
        prev_disp, prev_vel = self.curr_disp.copy(), self.curr_vel.copy()
        radii = [d["radius"] for d in self.discs]
        densities = [d["density"] for d in self.discs]
        thicknesses = [d["thickness"] for d in self.discs]
        enable_remesh = bool(self.remesh_cfg.get("enable_remesh", True))

        for attempt in range(2):
            fluid_mp = self.f_model["FluidModelPart"]
            snap = self._snapshot(fluid_mp)
            next_time = self.f_stage._GetSolver().AdvanceInTime(prev_time)
            self.f_stage.time = next_time
            self.time = next_time
            self.f_stage.InitializeSolutionStep()

            rb_nodes = [s.rigid_body_model_part.Nodes[1] for s in self.rb_solvers]
            if attempt == 0:
                for s in self.rb_solvers:
                    s.AdvanceInTime(prev_time)
                    s.InitializeSolutionStep()
            else:
                for rb_node in rb_nodes:
                    for v in (
                        K.DISPLACEMENT,
                        K.ROTATION,
                        K.VELOCITY,
                        K.ANGULAR_VELOCITY,
                        K.ACCELERATION,
                        K.ANGULAR_ACCELERATION,
                    ):
                        rb_node.SetSolutionStepValue(v, 0, rb_node.GetSolutionStepValue(v, 1))

            mesh_solver = self.f_stage._GetSolver().GetMeshMotionSolver()
            fluid_sub = self.f_stage._GetSolver().GetFluidSolver()
            disc_mps = [fluid_mp.GetSubModelPart(d["sub_name"]) for d in self.discs]

            q_init = []
            for i, d in enumerate(self.discs):
                q_init.extend(
                    [
                        prev_disp[i, 0] + self.dt * prev_vel[i, 0],
                        prev_disp[i, 1] + self.dt * prev_vel[i, 1],
                        d["radius"] * (prev_disp[i, 2] + self.dt * prev_vel[i, 2]),
                    ]
                )
            q_vec = K.Vector(q_init)
            self.aitken.InitializeSolutionStep()
            inverted = False
            fsi_converged = False
            fluid_converged = True

            for _ in range(self.max_it):
                self.aitken.InitializeNonLinearIteration()
                trial_centers = []
                for i, d in enumerate(self.discs):
                    cx = d["x0"] + float(q_vec[3 * i])
                    cy = d["y0"] + float(q_vec[3 * i + 1])
                    ang = float(q_vec[3 * i + 2]) / d["radius"]
                    trial_centers.append((cx, cy))
                    KMM.MoveModelPart(
                        disc_mps[i],
                        [0.0, 0.0, 1.0],
                        ang - self.ref_angles[i],
                        [self.ref_centers[i][0], self.ref_centers[i][1], 0.0],
                        [cx - self.ref_centers[i][0], cy - self.ref_centers[i][1], 0.0],
                    )

                mesh_solver.SolveSolutionStep()
                if triangle_min_jacobian(self._coords(fluid_mp), self.triangles) <= 0.0:
                    inverted = True
                    break

                for disc_mp in disc_mps:
                    self.vu.CopyVectorVar(K.MESH_VELOCITY, K.VELOCITY, disc_mp.Nodes)
                fluid_converged = bool(fluid_sub.SolveSolutionStep())

                rep_forces, _, _ = compute_repulsion_forces(
                    trial_centers,
                    radii,
                    densities,
                    thicknesses,
                    self.fluid_density,
                    self.g_y,
                    self.width,
                    self.height,
                    self.rep_cfg,
                )

                r_list = []
                for i, d in enumerate(self.discs):
                    cx, cy = trial_centers[i]
                    rf, rm = K.ForceAndTorqueUtils.ComputeEquivalentForceAndTorque(
                        disc_mps[i], [cx, cy, 0.0], K.REACTION, K.REACTION_MOMENT
                    )
                    rb_nodes[i].SetSolutionStepValue(
                        K.FORCE, 0, [-float(rf[0]) + float(rep_forces[i, 0]), -float(rf[1]) + float(rep_forces[i, 1]), 0.0]
                    )
                    rb_nodes[i].SetSolutionStepValue(K.MOMENT, 0, [0.0, 0.0, -float(rm[2])])
                    self.rb_solvers[i].SolveSolutionStep()
                    d_rb = rb_nodes[i].GetSolutionStepValue(K.DISPLACEMENT, 0)
                    rot_rb = rb_nodes[i].GetSolutionStepValue(K.ROTATION, 0)
                    r_list.extend(
                        [
                            float(d_rb[0]) - float(q_vec[3 * i]),
                            float(d_rb[1]) - float(q_vec[3 * i + 1]),
                            d["radius"] * float(rot_rb[2]) - float(q_vec[3 * i + 2]),
                        ]
                    )

                res_norm = float(np.linalg.norm(r_list))
                if res_norm < self.pos_tol:
                    fsi_converged = True
                    self.aitken.FinalizeNonLinearIteration()
                    break
                self.aitken.UpdateSolution(K.Vector(r_list), q_vec)
                self.aitken.FinalizeNonLinearIteration()

            self.aitken.FinalizeSolutionStep()
            if inverted:
                if attempt == 0 and enable_remesh:
                    self._restore(fluid_mp, snap)
                    fluid_mp.ProcessInfo[K.TIME] = prev_time
                    fluid_mp.ProcessInfo[K.STEP] = self.step - 1
                    prev_centers = [
                        (d["x0"] + float(prev_disp[i, 0]), d["y0"] + float(prev_disp[i, 1]))
                        for i, d in enumerate(self.discs)
                    ]
                    prev_angles = [float(prev_disp[i, 2]) for i in range(len(self.discs))]
                    self._do_remesh(prev_centers, prev_angles, prev_vel)
                    continue
                raise RuntimeError(f"Mesh inverted at step {self.step} (t={next_time:.4f}s)")

            for i, rb_node in enumerate(rb_nodes):
                d_rb = rb_node.GetSolutionStepValue(K.DISPLACEMENT, 0)
                v_rb = rb_node.GetSolutionStepValue(K.VELOCITY, 0)
                rot_rb = rb_node.GetSolutionStepValue(K.ROTATION, 0)
                omg_rb = rb_node.GetSolutionStepValue(K.ANGULAR_VELOCITY, 0)
                self.curr_disp[i] = [float(d_rb[0]), float(d_rb[1]), float(rot_rb[2])]
                self.curr_vel[i] = [float(v_rb[0]), float(v_rb[1]), float(omg_rb[2])]
            return fsi_converged and fluid_converged
        return False

    def FinalizeSolutionStep(self):
        self.f_stage.FinalizeSolutionStep()
        for s in self.rb_solvers:
            s.FinalizeSolutionStep()

    def OutputSolutionStep(self):
        """Write VTK before adapting the mesh."""
        self.f_stage.OutputSolutionStep()
        for s in self.rb_solvers:
            s.OutputSolutionStep()
        self.AdaptMeshAfterOutput()

    def AdaptMeshAfterOutput(self):
        """Evaluate remesh triggers after VTK output."""
        if not bool(self.remesh_cfg.get("enable_remesh", True)):
            return
        fluid_mp = self.f_model["FluidModelPart"]
        pts = self._coords(fluid_mp)
        _, max_gamma = triangle_jacobian_and_gamma(pts, self.triangles)
        trig_q = max_gamma > float(self.remesh_cfg.get("radius_ratio_max", 3.0))
        quality_only = bool(self.remesh_cfg.get("quality_only", False))

        if quality_only and not trig_q:
            return

        centers = [
            (d["x0"] + float(self.curr_disp[i, 0]), d["y0"] + float(self.curr_disp[i, 1]))
            for i, d in enumerate(self.discs)
        ]
        angles = [float(self.curr_disp[i, 2]) for i in range(len(self.discs))]
        vels = self._velocities(fluid_mp)
        elen = self._edge_lengths(pts)
        h_target = compute_target_size(
            pts, vels, self.triangles, self.unique_edges,
            self.discs, centers, self.width, self.height, self.remesh_cfg, elen,
        )

        trig_s = False
        if not quality_only:
            edges = self.unique_edges
            h_sum, h_cnt = np.zeros(len(pts)), self.edge_counts
            np.add.at(h_sum, edges[:, 0], elen)
            np.add.at(h_sum, edges[:, 1], elen)
            h_n = np.where(h_cnt > 0, h_sum / h_cnt, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                r_up = np.where(h_n > 0.0, h_target / h_n, 1.0)
                r_dn = np.where(h_target > 0.0, h_n / h_target, 1.0)
            max_size_ratio = float(max(np.percentile(r_up, 99.0), np.percentile(r_dn, 99.0)))
            trig_s = max_size_ratio > float(self.remesh_cfg.get("size_ratio_alpha", 1.5))

        if trig_q or trig_s:
            self._do_remesh(centers, angles, self.curr_vel, precomputed=(pts, h_target))

    def Finalize(self):
        smoother = getattr(self, "smoother", None)
        if smoother is not None:
            smoother.detach()
        self._destroy_fluid_stage(self.f_stage, self.f_model)
        self.f_stage = self.f_model = None
        for s in self.rb_solvers:
            s.Finalize()
        self.rb_solvers.clear()
        self.rb_models.clear()
