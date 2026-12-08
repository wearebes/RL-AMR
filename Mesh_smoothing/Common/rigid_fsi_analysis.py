"""Standard Kratos AnalysisStage for N-body rigid-disc ALE FSI with native Kratos MMG remeshing."""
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
import KratosMultiphysics.MeshingApplication as KMesh
from KratosMultiphysics.FluidDynamicsApplication.fluid_dynamics_analysis import FluidDynamicsAnalysis
from KratosMultiphysics.CoSimulationApplication.solver_wrappers.rigid_body.rigid_body_solver import RigidBodySolver


def extract_unique_edges(triangles: np.ndarray) -> np.ndarray:
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def fit_circle_2d(xy: np.ndarray) -> tuple[float, float, float]:
    a = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))])
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    c, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    xc, yc = float(c[0]), float(c[1])
    r = math.sqrt(max(float(c[2]) + xc * xc + yc * yc, 0.0))
    return xc, yc, r


def triangle_min_jacobian(points: np.ndarray, triangles: np.ndarray) -> float:
    """Return minimum signed Jacobian (2 * signed area) for 2D XY triangles."""
    p0 = points[triangles[:, 0], :2]
    p1 = points[triangles[:, 1], :2]
    p2 = points[triangles[:, 2], :2]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    return float(det.min())


def triangle_jacobian_and_gamma(points: np.ndarray, triangles: np.ndarray) -> tuple[float, float]:
    """Return (min signed Jacobian, max Verdict radius ratio R / (2r)) for 2D XY triangles."""
    p0 = points[triangles[:, 0], :2]
    p1 = points[triangles[:, 1], :2]
    p2 = points[triangles[:, 2], :2]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    det = e01[:, 0] * (p2[:, 1] - p0[:, 1]) - e01[:, 1] * (p2[:, 0] - p0[:, 0])
    min_j = float(det.min())
    if min_j <= 0.0:
        return min_j, float("inf")
    l0 = np.hypot(e01[:, 0], e01[:, 1])
    l1 = np.hypot(e12[:, 0], e12[:, 1])
    l2 = np.hypot(e20[:, 0], e20[:, 1])
    gamma = (l0 * l1 * l2 * (l0 + l1 + l2)) / (4.0 * det * det)
    return min_j, float(gamma.max())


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
    """Kratos AnalysisStage coupling Monolithic ALE fluid with N rigid bodies and Kratos MMG remeshing."""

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

    def _build_fluid_stage(self, mdpa_stem: str, t0: float, step0: int):
        f_cfg = copy.deepcopy(self.f_settings)
        f_cfg["model_import_settings"]["input_filename"] = str(mdpa_stem)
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
        stage = FluidDynamicsAnalysis(model, K.Parameters(json.dumps(params)))
        stage.Initialize()
        mp = model["FluidModelPart"]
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
        node_ids = [n.Id for n in fluid_mp.Nodes]
        id2idx = {nid: i for i, nid in enumerate(node_ids)}
        self.triangles = np.array(
            [[id2idx[n.Id] for n in e.GetGeometry()] for e in fluid_mp.Elements],
            dtype=np.int64,
        )
        self.unique_edges = extract_unique_edges(self.triangles)
        self._solver.mesh_solver = self.f_stage._GetSolver().GetMeshMotionSolver()
        smoother = getattr(self, "smoother", None)
        if smoother is not None:
            smoother.detach()
            if smoother.settings.get("enable", False):
                smoother.bind(self._solver.mesh_solver)

    def Initialize(self):
        init_stem = self.f_settings["model_import_settings"]["input_filename"]
        header_sizing = self._parse_mdpa_header_sizing(init_stem)
        self.f_model, self.f_stage = self._build_fluid_stage(init_stem, self.start_time, 0)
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

    def _get_step_var(self, nodes, var, slot: int):
        return (
            self.vu.GetSolutionStepValuesVector(nodes, var, slot)
            if isinstance(var, K.DoubleVariable)
            else self.vu.GetSolutionStepValuesVector(nodes, var, slot, 3)
        )

    def _snapshot(self, fluid_mp):
        """Save accepted coordinates and ONLY the oldest buffer slot overwritten by AdvanceInTime."""
        nodes = fluid_mp.Nodes
        last_slot = fluid_mp.GetBufferSize() - 1
        pos = self.vu.GetCurrentPositionsVector(nodes, 3)
        oldest = {}
        for name in self._HISTORY_VAR_NAMES:
            var = getattr(K, name, None)
            if var is not None and fluid_mp.HasNodalSolutionStepVariable(var):
                oldest[var] = self._get_step_var(nodes, var, last_slot)
        return pos, oldest

    def _restore(self, fluid_mp, snap):
        """Unshift AdvanceInTime buffer (slot 1 -> 0, slot 2 -> 1, saved_oldest -> last_slot) and restore positions."""
        nodes = fluid_mp.Nodes
        buf = fluid_mp.GetBufferSize()
        pos, oldest = snap
        self.vu.SetCurrentPositionsVector(nodes, pos)
        for var, saved_last in oldest.items():
            for b in range(buf - 1):
                self.vu.SetSolutionStepValuesVector(nodes, var, self._get_step_var(nodes, var, b + 1), b)
            self.vu.SetSolutionStepValuesVector(nodes, var, saved_last, buf - 1)

    def _target_size(self, pts: np.ndarray, vels: np.ndarray, centers: list[tuple[float, float]]) -> np.ndarray:
        cfg = self.remesh_cfg
        h_min, h_max = float(cfg["h_min"]), float(cfg["h_max"])
        n_d = float(cfg.get("gap_cells_N_D", 3))
        xy, tris, edges = pts[:, :2], self.triangles, self.unique_edges

        if cfg.get("enable_flow_refinement", True):
            p0, p1, p2 = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
            det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
            area = 0.5 * np.abs(det)
            bx = np.stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]], axis=1) / det[:, None]
            by = np.stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]], axis=1) / det[:, None]
            ux, uy = vels[tris, 0], vels[tris, 1]
            eg = np.sqrt((ux * bx).sum(1) ** 2 + (ux * by).sum(1) ** 2 + (uy * bx).sum(1) ** 2 + (uy * by).sum(1) ** 2)
            num, den = np.zeros(len(pts)), np.zeros(len(pts))
            for k in range(3):
                np.add.at(num, tris[:, k], area * eg)
                np.add.at(den, tris[:, k], area)
            grad_u = np.where(den > 0.0, num / den, 0.0)
            ratio = np.clip(1.0 - grad_u / float(cfg.get("grad_u_hmin", 100.0)), 0.0, 1.0)
            h_new = h_min + (h_max - h_min) * (ratio * ratio)
        else:
            h_new = np.full(len(pts), h_max, dtype=np.float64)

        dists = []
        for idx, d in enumerate(self.discs):
            xc, yc = float(centers[idx][0]), float(centers[idx][1])
            r = d["radius"]
            dist_i = np.maximum(np.hypot(xy[:, 0] - xc, xy[:, 1] - yc) - r, 0.0)
            dists.append((xc, yc, r, dist_i))
            h_curv = (2.0 * math.pi * r) / float(d["n_kappa"])
            h_new[dist_i < 0.5 * h_min] = np.minimum(h_new[dist_i < 0.5 * h_min], h_curv)
            for d_gap, mask in (
                (xc - r, xy[:, 0] <= xc),
                (self.width - xc - r, xy[:, 0] >= xc),
                (yc - r, xy[:, 1] <= yc),
                (self.height - yc - r, xy[:, 1] >= yc),
            ):
                if d_gap > 0.0:
                    zone = mask & (dist_i <= max(d_gap, 2.0 * r))
                    h_new[zone] = np.minimum(h_new[zone], d_gap / n_d)

        for i in range(len(dists)):
            xi, yi, ri, dist_i = dists[i]
            for j in range(i + 1, len(dists)):
                xj, yj, rj, dist_j = dists[j]
                d_ij = math.hypot(xi - xj, yi - yj) - (ri + rj)
                if d_ij > 0.0:
                    zone = (dist_i + dist_j) <= d_ij + max(d_ij, min(ri, rj))
                    h_new[zone] = np.minimum(h_new[zone], d_ij / n_d)

        h_new = np.clip(h_new, h_min, h_max)
        step_inc = (float(cfg.get("gradation_value", 1.25)) - 1.0) * np.linalg.norm(
            xy[edges[:, 1]] - xy[edges[:, 0]], axis=1
        )
        for _ in range(16):
            ha, hb = h_new[edges[:, 0]], h_new[edges[:, 1]]
            m_ab, m_ba = hb > ha + step_inc, ha > hb + step_inc
            if not (np.any(m_ab) or np.any(m_ba)):
                break
            if np.any(m_ab):
                np.minimum.at(h_new, edges[m_ab, 1], ha[m_ab] + step_inc[m_ab])
            if np.any(m_ba):
                np.minimum.at(h_new, edges[m_ba, 0], hb[m_ba] + step_inc[m_ba])
        return np.clip(h_new, h_min, h_max)

    @staticmethod
    def _sync_submodelpart_nodes(src_mp, dst_mp):
        """Ensure dst_mp contains the exact same node set as src_mp without breaking C++ references."""
        src_ids = {n.Id for n in src_mp.Nodes}
        dst_ids = {n.Id for n in dst_mp.Nodes}
        missing = sorted(src_ids - dst_ids)
        if missing:
            dst_mp.AddNodes(missing)
        extra = dst_ids - src_ids
        if extra:
            for node in dst_mp.Nodes:
                node.Set(K.TO_ERASE, node.Id in extra)
            dst_mp.RemoveNodes(K.TO_ERASE)
            K.VariableUtils().ResetFlag(K.TO_ERASE, dst_mp.Nodes)

    def _do_remesh(
        self,
        centers: list[tuple[float, float]],
        angles: list[float],
        vels: np.ndarray,
        precomputed=None,
    ):
        """In-place 2D ALE remeshing using Kratos MeshingApplication.MmgProcess2D."""
        t0 = time.perf_counter()
        fluid_mp = self.f_model["FluidModelPart"]

        smoother = getattr(self, "smoother", None)
        if smoother is not None:
            smoother.detach()

        if precomputed is not None:
            _, h_target = precomputed
        else:
            pts = self._coords(fluid_mp)
            h_target = self._target_size(pts, self._velocities(fluid_mp), centers)

        # 1. Assign isotropic METRIC_TENSOR_2D = [1/h^2, 1/h^2, 0.0] (Voigt XX, YY, XY)
        inv_h2 = 1.0 / np.maximum(h_target, 1e-12) ** 2
        for i, node in enumerate(fluid_mp.Nodes):
            val = float(inv_h2[i])
            node.SetValue(KMesh.METRIC_TENSOR_2D, [val, val, 0.0])

        # Protect PressurePin_TopCorner node from being deleted/moved by MMG
        if fluid_mp.HasSubModelPart("PressurePin_TopCorner"):
            pin_mp = fluid_mp.GetSubModelPart("PressurePin_TopCorner")
            self.vu.SetFlag(K.BLOCKED, True, pin_mp.Nodes)

        # 2. Run native Kratos MmgProcess2D (Eulerian reads deformed coords & cleans duplicate conds;
        #    use_mapper_if_available=False uses NodalValuesInterpolationProcess for all buffer slots).
        h_min = float(self.remesh_cfg["h_min"])
        h_max = float(self.remesh_cfg["h_max"])
        hausdorff = float(self.remesh_cfg.get("hausdorff_value", 0.05 * h_min))
        mmg_params = K.Parameters(
            json.dumps(
                {
                    "filename": "mmg_remesh",
                    "framework": "Eulerian",
                    "discretization_type": "Standard",
                    "force_sizes": {
                        "force_min": True,
                        "minimal_size": h_min,
                        "force_max": True,
                        "maximal_size": h_max,
                    },
                    "advanced_parameters": {
                        "force_hausdorff_value": True,
                        "hausdorff_value": hausdorff,
                        "force_gradation_value": True,
                        "gradation_value": float(self.remesh_cfg.get("gradation_value", 1.25)),
                        "no_move_mesh": False,
                        "no_surf_mesh": False,
                        "no_insert_mesh": False,
                        "no_swap_mesh": False,
                    },
                    "preserve_flags": True,
                    "interpolate_nodal_values": True,
                    "interpolate_non_historical": False,
                    "use_mapper_if_available": False,
                    "extrapolate_contour_values": True,
                    "save_external_files": False,
                    "save_colors_files": False,
                    "save_mdpa_file": False,
                    "initialize_entities": True,
                    "echo_level": int(self.remesh_cfg.get("echo_level", 0)),
                }
            )
        )
        mmg_proc = KMesh.MmgProcess2D(fluid_mp, mmg_params)
        mmg_proc.Execute()

        # 3. Project disc boundary nodes strictly onto analytical circles (updating X, Y and X0, Y0)
        for idx, d in enumerate(self.discs):
            disc_mp = fluid_mp.GetSubModelPart(d["sub_name"])
            cx, cy = float(centers[idx][0]), float(centers[idx][1])
            r = float(d["radius"])
            for node in disc_mp.Nodes:
                dx = node.X - cx
                dy = node.Y - cy
                dist = math.hypot(dx, dy)
                if dist > 1e-15:
                    nx = cx + r * (dx / dist)
                    ny = cy + r * (dy / dist)
                    node.X = nx
                    node.Y = ny
                    node.X0 = nx
                    node.Y0 = ny

        # 4. Sync SubModelParts that only hold nodes (no conditions) and computational submodelpart
        wall_mp = fluid_mp.GetSubModelPart("NoSlip2D_OuterWalls")
        if fluid_mp.HasSubModelPart("ALEMeshDisplacementBC2D_OuterWalls"):
            self._sync_submodelpart_nodes(wall_mp, fluid_mp.GetSubModelPart("ALEMeshDisplacementBC2D_OuterWalls"))
        for d in self.discs:
            if d["ale_name"] != d["sub_name"] and fluid_mp.HasSubModelPart(d["ale_name"]):
                self._sync_submodelpart_nodes(
                    fluid_mp.GetSubModelPart(d["sub_name"]),
                    fluid_mp.GetSubModelPart(d["ale_name"]),
                )
        if fluid_mp.HasSubModelPart("PressurePin_TopCorner"):
            pin_mp = fluid_mp.GetSubModelPart("PressurePin_TopCorner")
            if pin_mp.NumberOfNodes() == 0:
                pts_all = self._coords(fluid_mp)
                node_ids_all = [n.Id for n in fluid_mp.Nodes]
                pin_idx = int(np.argmin(np.hypot(pts_all[:, 0], pts_all[:, 1] - self.height)))
                pin_mp.AddNodes([node_ids_all[pin_idx]])
            self.vu.SetFlag(K.BLOCKED, True, pin_mp.Nodes)

        # Ensure fluid_computational_model_part and Parts_Fluid contain all remeshed entities
        for smp_name in ("Parts_Fluid", "fluid_computational_model_part"):
            if fluid_mp.HasSubModelPart(smp_name):
                smp = fluid_mp.GetSubModelPart(smp_name)
                if smp.NumberOfNodes() != fluid_mp.NumberOfNodes():
                    missing_n = list({n.Id for n in fluid_mp.Nodes} - {n.Id for n in smp.Nodes})
                    if missing_n:
                        smp.AddNodes(missing_n)
                if smp.NumberOfElements() != fluid_mp.NumberOfElements():
                    missing_e = list({e.Id for e in fluid_mp.Elements} - {e.Id for e in smp.Elements})
                    if missing_e:
                        smp.AddElements(missing_e)
                if smp_name == "fluid_computational_model_part" and smp.NumberOfConditions() != fluid_mp.NumberOfConditions():
                    missing_c = list({c.Id for c in fluid_mp.Conditions} - {c.Id for c in smp.Conditions})
                    if missing_c:
                        smp.AddConditions(missing_c)

        # 5. Reset ALE MESH_DISPLACEMENT to 0 and restore constant fluid properties across all buffer slots
        nodes = fluid_mp.Nodes
        buf = fluid_mp.GetBufferSize()
        n_new = fluid_mp.NumberOfNodes()
        zeros3 = K.Vector(np.zeros(3 * n_new))
        rho_v = K.Vector(np.full(n_new, self.fluid_density))
        visc_v = K.Vector(np.full(n_new, self.fluid_viscosity))
        bf = np.zeros((n_new, 3))
        bf[:, 1] = self.g_y
        bf_v = K.Vector(bf.ravel())
        for b in range(buf):
            self.vu.SetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, zeros3, b)
            self.vu.SetSolutionStepValuesVector(nodes, K.DENSITY, rho_v, b)
            self.vu.SetSolutionStepValuesVector(nodes, K.VISCOSITY, visc_v, b)
            self.vu.SetSolutionStepValuesVector(nodes, K.BODY_FORCE, bf_v, b)

        # 6. Re-apply Kratos BC processes (MmgProcess frees all DOFs on newly created nodes)
        for proc in self.f_stage._GetListOfProcesses():
            proc.ExecuteInitialize()
            proc.ExecuteInitializeSolutionStep()

        # 7. Enforce exact no-slip wall and rigid-body disc velocities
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

        # 8. Rebuild MeshMoving strategy (new StructuralMeshMovingElement mesh) & clear Fluid strategy
        ale_solver = self.f_stage._GetSolver()
        mesh_solver = ale_solver.GetMeshMotionSolver()
        fluid_sub = ale_solver.GetFluidSolver()
        if hasattr(mesh_solver, "_mesh_motion_solving_strategy"):
            del mesh_solver._mesh_motion_solving_strategy
        mesh_solver.Initialize()
        fluid_sub.Clear()

        # 9. Refresh topology cache and rebind KratosMeshSmoother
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
        h_target = self._target_size(pts, vels, centers)

        trig_s = False
        if not quality_only:
            edges = self.unique_edges
            elen = np.linalg.norm(pts[edges[:, 1], :2] - pts[edges[:, 0], :2], axis=1)
            h_sum, h_cnt = np.zeros(len(pts)), np.zeros(len(pts), dtype=np.int64)
            np.add.at(h_sum, edges[:, 0], elen)
            np.add.at(h_sum, edges[:, 1], elen)
            np.add.at(h_cnt, edges[:, 0], 1)
            np.add.at(h_cnt, edges[:, 1], 1)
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
