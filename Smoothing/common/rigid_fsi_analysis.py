"""Standard Kratos AnalysisStage for N-body rigid-disc ALE FSI with adaptive remeshing."""
import copy
import csv
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time

import gmsh
import numpy as np
import KratosMultiphysics as K
from KratosMultiphysics.analysis_stage import AnalysisStage
import KratosMultiphysics.FSIApplication as FSI
import KratosMultiphysics.MappingApplication  # noqa: F401
import KratosMultiphysics.MeshMovingApplication as KMM
from KratosMultiphysics.FluidDynamicsApplication.fluid_dynamics_analysis import FluidDynamicsAnalysis
from KratosMultiphysics.CoSimulationApplication.solver_wrappers.rigid_body.rigid_body_solver import RigidBodySolver

OPT_DIR = Path(__file__).resolve().parents[1] / "optimization"
if str(OPT_DIR) not in sys.path:
    sys.path.insert(0, str(OPT_DIR))
from mesh_smoothing import MesquiteLibrary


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


def generate_discs_mdpa(
    output_mdpa: Path,
    width: float,
    height: float,
    discs: list[dict],
    size_cfg: dict,
    background_mesh: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    native: MesquiteLibrary | None = None,
) -> dict:
    """Generate body-fitted 2D triangular Kratos .mdpa for N circular discs."""
    h_min, h_max = float(size_cfg["h_min"]), float(size_cfg["h_max"])
    n_d = float(size_cfg.get("gap_cells_N_D", 3))
    slope = max(float(size_cfg.get("gradation_value", 1.25)) - 1.0, 0.15)
    msq = native or MesquiteLibrary()

    disc_geom = []
    for d in discs:
        xc, yc = float(d["center"][0]), float(d["center"][1])
        r = float(d["radius"])
        n_kappa = float(d.get("n_kappa") or size_cfg["curvature_segments_N_kappa"])
        h_curv = (2.0 * math.pi * r) / n_kappa
        d_wall = min(xc - r, width - xc - r, yc - r, height - yc - r)
        h_wall = d_wall / n_d if d_wall > 0.0 else h_min
        disc_geom.append(
            dict(
                sub_name=str(d["sub_name"]),
                ale_name=str(d["ale_name"]),
                xc=xc, yc=yc, r=r, n_kappa=int(round(n_kappa)),
                h_curv=h_curv, d_wall=d_wall, h_wall=h_wall,
            )
        )

    pair_gaps = []
    for i in range(len(disc_geom)):
        for j in range(i + 1, len(disc_geom)):
            di, dj = disc_geom[i], disc_geom[j]
            d_ij = math.hypot(di["xc"] - dj["xc"], di["yc"] - dj["yc"]) - (di["r"] + dj["r"])
            if d_ij <= 0.0:
                raise ValueError(f"Discs {di['sub_name']} and {dj['sub_name']} overlap (gap={d_ij:.3e})")
            h_ij = max(h_min, d_ij / n_d)
            pair_gaps.append((i, j, d_ij, h_ij, min(di["r"], dj["r"])))

    for i, dg in enumerate(disc_geom):
        h_local = min(dg["h_curv"], dg["h_wall"])
        for a, b, _, h_ij, _ in pair_gaps:
            if i == a or i == b:
                h_local = min(h_local, h_ij)
        dg["h_disc"] = max(h_min, h_local)

    gmsh.initialize()
    bg_view = None
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("rigid_fsi_fluid")

        geo = gmsh.model.geo
        p = [geo.addPoint(x, y, 0.0, h_max) for x, y in ((0, 0), (width, 0), (width, height), (0, height))]
        walls = [geo.addLine(p[i], p[(i + 1) % 4]) for i in range(4)]
        outer_loop = geo.addCurveLoop(walls)

        disc_loops, disc_curves_list = [], []
        gap_points = []
        for dg in disc_geom:
            xc, yc, r, hd = dg["xc"], dg["yc"], dg["r"], dg["h_disc"]
            pc = geo.addPoint(xc, yc, 0.0, hd)
            pd = [
                geo.addPoint(xc + r, yc, 0.0, hd),
                geo.addPoint(xc, yc + r, 0.0, hd),
                geo.addPoint(xc - r, yc, 0.0, hd),
                geo.addPoint(xc, yc - r, 0.0, hd),
            ]
            curves = [geo.addCircleArc(pd[k], pc, pd[(k + 1) % 4]) for k in range(4)]
            disc_curves_list.append(curves)
            disc_loops.append(geo.addCurveLoop(curves))
        for i, j, d_ij, h_ij, r_min in pair_gaps:
            if h_ij < h_max:
                mx = 0.5 * (disc_geom[i]["xc"] + disc_geom[j]["xc"])
                my = 0.5 * (disc_geom[i]["yc"] + disc_geom[j]["yc"])
                gp = geo.addPoint(mx, my, 0.0, h_ij)
                gap_points.append((gp, d_ij, h_ij, r_min))

        surf = geo.addPlaneSurface([outer_loop, *disc_loops])
        geo.synchronize()

        gmsh.model.addPhysicalGroup(2, [surf], name="Parts_Fluid")
        gmsh.model.addPhysicalGroup(1, walls, name="NoSlip2D_OuterWalls")
        for dg, curves in zip(disc_geom, disc_curves_list):
            gmsh.model.addPhysicalGroup(1, curves, name=dg["sub_name"])

        for key, val in (
            ("Mesh.Algorithm", 5),
            ("Mesh.Smoothing", 1),
            ("Mesh.MeshSizeMin", h_min),
            ("Mesh.MeshSizeMax", h_max),
            ("Mesh.MeshSizeFromPoints", 0),
            ("Mesh.MeshSizeFromCurvature", 0),
            ("Mesh.MeshSizeExtendFromBoundary", 0),
        ):
            gmsh.option.setNumber(key, val)

        # Native C++ Gmsh size fields (zero Python per-point callbacks!)
        fld = gmsh.model.mesh.field
        min_fields = []
        if background_mesh is not None:
            old_pts, old_tris, old_h = background_mesh
            tri_pts = old_pts[old_tris]
            st = np.empty((len(old_tris), 12), dtype=np.float64)
            st[:, 0:3] = tri_pts[:, :, 0]
            st[:, 3:6] = tri_pts[:, :, 1]
            st[:, 6:9] = tri_pts[:, :, 2]
            st[:, 9:12] = old_h[old_tris]
            bg_view = gmsh.view.add("bg_h")
            gmsh.view.addListData(bg_view, "ST", len(old_tris), st.ravel())
            pv_f = fld.add("PostView")
            fld.setNumber(pv_f, "ViewTag", bg_view)
            fld.setNumber(pv_f, "UseClosest", 0)
            min_fields.append(pv_f)

        for dg, curves in zip(disc_geom, disc_curves_list):
            dist_f = fld.add("Distance")
            fld.setNumbers(dist_f, "CurvesList", curves)
            fld.setNumber(dist_f, "Sampling", max(dg["n_kappa"], 100))
            th_f = fld.add("Threshold")
            fld.setNumber(th_f, "InField", dist_f)
            fld.setNumber(th_f, "SizeMin", dg["h_disc"])
            fld.setNumber(th_f, "SizeMax", h_max)
            fld.setNumber(th_f, "DistMin", 0.0)
            fld.setNumber(th_f, "DistMax", max((h_max - dg["h_disc"]) / slope, dg["r"]))
            min_fields.append(th_f)

        for gp, d_ij, h_ij, r_min in gap_points:
            dist_f = fld.add("Distance")
            fld.setNumbers(dist_f, "PointsList", [gp])
            th_f = fld.add("Threshold")
            fld.setNumber(th_f, "InField", dist_f)
            fld.setNumber(th_f, "SizeMin", h_ij)
            fld.setNumber(th_f, "SizeMax", h_max)
            fld.setNumber(th_f, "DistMin", 0.5 * d_ij)
            fld.setNumber(th_f, "DistMax", 0.5 * d_ij + max((h_max - h_ij) / slope, r_min))
            min_fields.append(th_f)

        min_f = fld.add("Min")
        fld.setNumbers(min_f, "FieldsList", min_fields)
        fld.setAsBackgroundMesh(min_f)

        gmsh.model.mesh.generate(2)

        etypes, _, enodes = gmsh.model.mesh.getElements(2, surf)
        tri_tags = next(np.asarray(en, dtype=np.int64).reshape(-1, 3) for et, en in zip(etypes, enodes) if et == 2)
        all_tags, all_coords, _ = gmsh.model.mesh.getNodes()
        all_tags = np.asarray(all_tags, dtype=np.int64)
        all_coords = np.asarray(all_coords, dtype=np.float64).reshape(-1, 3)
        used_tags = np.unique(tri_tags)
        mask = np.isin(all_tags, used_tags)
        order = np.argsort(all_tags[mask])
        node_tags, node_coords = all_tags[mask][order], all_coords[mask][order]
        lut = np.zeros(int(node_tags[-1]) + 1, dtype=np.int64)
        lut[node_tags] = np.arange(1, len(node_tags) + 1, dtype=np.int64)
        tris = lut[tri_tags]

        # Ensure positive counterclockwise orientation before C++ Mesquite validation
        tris0 = np.ascontiguousarray(tris - 1, dtype=np.int64)
        p0, p1, p2 = node_coords[tris0[:, 0], :2], node_coords[tris0[:, 1], :2], node_coords[tris0[:, 2], :2]
        neg = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])) < 0.0
        if np.any(neg):
            tris[neg] = tris[neg][:, [0, 2, 1]]
            tris0 = np.ascontiguousarray(tris - 1, dtype=np.int64)

        def curve_edges(tags):
            out = []
            for ct_tag in tags:
                ets, _, ens = gmsh.model.mesh.getElements(1, ct_tag)
                for et, en in zip(ets, ens):
                    if et == 1:
                        out.append(lut[np.asarray(en, dtype=np.int64).reshape(-1, 2)])
            return np.vstack(out)

        wall_edges = curve_edges(walls)
        wall_ids = np.unique(wall_edges).tolist()
        disc_edge_groups, all_edge_blocks = [], [wall_edges]
        cond_offset = len(wall_edges)
        for dg, curves in zip(disc_geom, disc_curves_list):
            d_edges = curve_edges(curves)
            d_ids = np.unique(d_edges).tolist()
            c_range = range(cond_offset + 1, cond_offset + len(d_edges) + 1)
            disc_edge_groups.append((dg["sub_name"], dg["ale_name"], d_ids, c_range))
            all_edge_blocks.append(d_edges)
            cond_offset += len(d_edges)

        pin_id = int(np.argmin(np.hypot(node_coords[:, 0], node_coords[:, 1] - height))) + 1
        all_edges = np.vstack(all_edge_blocks)
        n_nodes, n_tris, n_w = len(node_coords), len(tris), len(wall_edges)

        def sub_block(name, nids, cids=()):
            lines = [f"Begin SubModelPart {name}", "    Begin SubModelPartNodes"]
            lines += [f"        {i:d}" for i in nids]
            lines += ["    End SubModelPartNodes", "    Begin SubModelPartElements", "    End SubModelPartElements", "    Begin SubModelPartConditions"]
            lines += [f"        {c:d}" for c in cids]
            lines += ["    End SubModelPartConditions", "End SubModelPart\n"]
            return "\n".join(lines)

        header_comment = f"// mesh_sizing: h_min={h_min:.12g} h_max={h_max:.12g} N_kappa={disc_geom[0]['n_kappa']:d}\n"
        sections = [
            header_comment + "Begin ModelPartData\nEnd ModelPartData\n",
            "Begin Properties 0\nEnd Properties\n",
            "Begin Properties 1\nEnd Properties\n",
            "Begin Nodes\n" + "\n".join(f"    {i:d} {x:.17g} {y:.17g} {z:.17g}" for i, (x, y, z) in enumerate(node_coords, 1)) + "\nEnd Nodes\n",
            "Begin Elements Element2D3N\n" + "\n".join(f"    {i:d} 1 {a:d} {b:d} {c:d}" for i, (a, b, c) in enumerate(tris, 1)) + "\nEnd Elements\n",
            "Begin Conditions WallCondition2D2N\n" + "\n".join(f"    {i:d} 0 {a:d} {b:d}" for i, (a, b) in enumerate(all_edges, 1)) + "\nEnd Conditions\n",
            "Begin SubModelPart Parts_Fluid\n    Begin SubModelPartNodes\n"
            + "\n".join(f"        {i:d}" for i in range(1, n_nodes + 1))
            + "\n    End SubModelPartNodes\n    Begin SubModelPartElements\n"
            + "\n".join(f"        {i:d}" for i in range(1, n_tris + 1))
            + "\n    End SubModelPartElements\n    Begin SubModelPartConditions\n    End SubModelPartConditions\nEnd SubModelPart\n",
            sub_block("NoSlip2D_OuterWalls", wall_ids, range(1, n_w + 1)),
        ]
        for sub_name, _, d_ids, c_range in disc_edge_groups:
            sections.append(sub_block(sub_name, d_ids, c_range))
        sections.append(sub_block("PressurePin_TopCorner", [pin_id]))
        sections.append(sub_block("ALEMeshDisplacementBC2D_OuterWalls", wall_ids))
        for _, ale_name, d_ids, _ in disc_edge_groups:
            sections.append(sub_block(ale_name, d_ids))

        output_mdpa.write_text("\n".join(sections))
        _, min_mr, min_j, max_gamma = msq.measure(node_coords, tris0, with_gamma=True)
        return dict(nodes=n_nodes, triangles=n_tris, triangles_array=tris0, max_radius_ratio=max_gamma, min_mean_ratio=min_mr, min_J=min_j)
    finally:
        if bg_view is not None:
            gmsh.view.remove(bg_view)
        gmsh.finalize()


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
            for gap, nx, ny in ((xi - ri, 1.0, 0.0), (width - xi - ri, -1.0, 0.0), (yi - ri, 0.0, 1.0), (height - yi - ri, 0.0, -1.0)):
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


class _AppendVtuFluidStage(FluidDynamicsAnalysis):
    def __init__(self, model, parameters, preserve_vtu: bool = False):
        self._preserve_vtu = preserve_vtu
        super().__init__(model, parameters)

    def _CreateProcesses(self, parameter_name, initialization_order):
        mp = self.model["FluidModelPart"]
        flag = self._preserve_vtu and parameter_name == "output_processes"
        if flag:
            mp.ProcessInfo[K.IS_RESTARTED] = True
        try:
            return super()._CreateProcesses(parameter_name, initialization_order)
        finally:
            if flag:
                mp.ProcessInfo[K.IS_RESTARTED] = False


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
    """Kratos AnalysisStage coupling Monolithic ALE fluid with N rigid bodies and remeshing."""

    _HISTORY_VAR_NAMES = ("VELOCITY", "ACCELERATION", "PRESSURE", "MESH_DISPLACEMENT", "MESH_VELOCITY", "MESH_ACCELERATION")

    def __init__(self, model: K.Model, project_parameters: K.Parameters):
        self.cfg = json.loads(project_parameters.WriteJsonString())
        self._solver = _SolverProxy(self)
        self.vu = K.VariableUtils()
        self.native = MesquiteLibrary()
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

        self._tmp_dir = None
        self._remesh_file = None
        self._remesh_writer = None
        self._traj_file = None
        self._traj_writer = None
        self._started = None
        self._remesh_counts = dict(quality=0, size=0, both=0, rollback=0)
        self._remesh_seconds = 0.0
        self._unconverged_steps = 0

        self.f_model = None
        self.f_stage = None
        self.rb_models = []
        self.rb_solvers = []
        self.aitken = None

        self.width = self.height = 0.0
        self.fluid_density = 1000.0
        self.discs = []
        self.curr_disp = None
        self.curr_vel = None
        self.ref_centers = []
        self.ref_angles = []
        self.triangles = None
        self.unique_edges = None
        self._last_fsi_iters = 0
        self._last_fsi_converged = True
        self._last_fsi_residual = 0.0
        self._last_gap_12 = float("inf")
        self._last_f_rep_12 = 0.0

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

    def _build_fluid_stage(self, mdpa_stem: str, t0: float, step0: int, preserve_vtu: bool):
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
        stage = _AppendVtuFluidStage(model, K.Parameters(json.dumps(params)), preserve_vtu=preserve_vtu)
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
            processes=dict(gravity=grav_proc, initial_conditions_process_list=[], boundary_conditions_process_list=[], auxiliar_process_list=[]),
            output_processes={},
        )
        rb_model = K.Model()
        solver = RigidBodySolver(rb_model, K.Parameters(json.dumps(params)))
        solver.Initialize()
        return rb_model, solver

    def _refresh_topology_cache(self, fluid_mp, triangles: np.ndarray | None = None):
        if triangles is not None:
            self.triangles = np.ascontiguousarray(triangles, dtype=np.int64)
        else:
            node_ids = [n.Id for n in fluid_mp.Nodes]
            id2idx = {nid: i for i, nid in enumerate(node_ids)}
            self.triangles = np.array([[id2idx[n.Id] for n in e.GetGeometry()] for e in fluid_mp.Elements], dtype=np.int64)
        self.unique_edges = extract_unique_edges(self.triangles)
        self._solver.mesh_solver = self.f_stage._GetSolver().GetMeshMotionSolver()
        smoothing = getattr(self, "smoothing", None)
        if smoothing is not None:
            smoothing.bind(self._solver.mesh_solver, triangles=self.triangles)

    def Initialize(self):
        for existing_csv in ("remeshing.csv", "trajectory.csv"):
            if Path(existing_csv).exists():
                raise FileExistsError(f"Refusing to overwrite existing '{existing_csv}' in {Path.cwd()}")

        self._started = time.perf_counter()
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="kratos_rigid_fsi_")

        init_stem = self.f_settings["model_import_settings"]["input_filename"]
        header_sizing = self._parse_mdpa_header_sizing(init_stem)
        self.f_model, self.f_stage = self._build_fluid_stage(init_stem, self.start_time, 0, preserve_vtu=False)
        fluid_mp = self.f_model["FluidModelPart"]
        self._refresh_topology_cache(fluid_mp)

        wall_mp = fluid_mp.GetSubModelPart("NoSlip2D_OuterWalls")
        wall_pts = np.asarray(self.vu.GetInitialPositionsVector(wall_mp.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        self.width = float(wall_pts[:, 0].max() - wall_pts[:, 0].min())
        self.height = float(wall_pts[:, 1].max() - wall_pts[:, 1].min())
        n0 = next(iter(fluid_mp.Nodes))
        self.fluid_density = float(n0.GetSolutionStepValue(K.DENSITY, 0))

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
            self.discs.append(dict(sub_name=sub_name, ale_name=ale_name, x0=xc, y0=yc, radius=r, density=rho, thickness=thick, n_kappa=n_kappa))

        wall_edge_lens = [
            math.hypot(c.GetGeometry()[1].X0 - c.GetGeometry()[0].X0, c.GetGeometry()[1].Y0 - c.GetGeometry()[0].Y0)
            for c in wall_mp.Conditions
        ]
        inferred_h_min = float(header_sizing.get("h_min") or np.mean(disc_edge_lens))
        inferred_h_max = float(header_sizing.get("h_max") or np.percentile(wall_edge_lens, 95.0))
        self.remesh_cfg.setdefault("h_min", inferred_h_min)
        self.remesh_cfg.setdefault("h_max", inferred_h_max)
        if not self.remesh_cfg["h_min"]:
            self.remesh_cfg["h_min"] = inferred_h_min
        if not self.remesh_cfg["h_max"]:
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

        self._remesh_file = Path("remeshing.csv").open("w", newline="")
        self._remesh_writer = csv.DictWriter(
            self._remesh_file,
            fieldnames=[
                "record_type", "step", "time", "remesh_event", "nodes", "triangles",
                "max_gamma", "max_size_ratio", "new_min_q", "remesh_seconds", "smoothing_calls",
                "smoothing_selected", "smoothing_moved", "optimizer_seconds", "smoothing_seconds", "total_seconds",
            ],
        )
        self._remesh_writer.writeheader()

        self._traj_file = Path("trajectory.csv").open("w", newline="")
        traj_fields = ["step", "time", "fsi_iters", "fsi_converged", "fsi_residual", "min_wall_gap"]
        if n_d >= 2:
            traj_fields += ["gap_12", "f_rep_12"]
        for i in range(1, n_d + 1):
            traj_fields += [f"x{i}", f"y{i}", f"vx{i}", f"vy{i}", f"omega{i}"]
        self._traj_writer = csv.DictWriter(self._traj_file, fieldnames=traj_fields)
        self._traj_writer.writeheader()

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

    def _disc_specs(self, centers: list[tuple[float, float]]) -> list[dict]:
        return [
            dict(sub_name=d["sub_name"], ale_name=d["ale_name"], center=centers[i], radius=d["radius"], n_kappa=d["n_kappa"])
            for i, d in enumerate(self.discs)
        ]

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
            for d_gap, mask in ((xc - r, xy[:, 0] <= xc), (self.width - xc - r, xy[:, 0] >= xc), (yc - r, xy[:, 1] <= yc), (self.height - yc - r, xy[:, 1] >= yc)):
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
        step_inc = (float(cfg.get("gradation_value", 1.25)) - 1.0) * np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)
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

    def _transfer_solution(self, old_mp, new_mp, centers: list[tuple[float, float]], vels: np.ndarray):
        buf = new_mp.GetBufferSize()
        n0 = next(iter(new_mp.Nodes))
        rho_f, visc_f = float(n0.GetSolutionStepValue(K.DENSITY, 0)), float(n0.GetSolutionStepValue(K.VISCOSITY, 0))
        mapper = K.MapperFactory.CreateMapper(
            old_mp.GetSubModelPart("Parts_Fluid"),
            new_mp.GetSubModelPart("Parts_Fluid"),
            K.Parameters(json.dumps({"mapper_type": self.remesh_cfg.get("mapper_type", "nearest_element"), "echo_level": 0})),
        )
        var_names = self.remesh_cfg.get("variables_to_map", ["VELOCITY", "ACCELERATION", "PRESSURE", "MESH_VELOCITY", "MESH_ACCELERATION"])
        vars_to_map = [
            getattr(K, name) for name in var_names
            if hasattr(K, name) and old_mp.HasNodalSolutionStepVariable(getattr(K, name)) and new_mp.HasNodalSolutionStepVariable(getattr(K, name))
        ]
        old_nodes, new_nodes = old_mp.Nodes, new_mp.Nodes

        saved_b0 = {v: self._get_step_var(old_nodes, v, 0) for v in vars_to_map}
        for b in range(1, buf):
            for v in vars_to_map:
                self.vu.SetSolutionStepValuesVector(old_nodes, v, self._get_step_var(old_nodes, v, b), 0)
                mapper.Map(v, v)
                self.vu.SetSolutionStepValuesVector(new_nodes, v, self._get_step_var(new_nodes, v, 0), b)
        for v in vars_to_map:
            self.vu.SetSolutionStepValuesVector(old_nodes, v, saved_b0[v], 0)
            mapper.Map(v, v)

        n_new = new_mp.NumberOfNodes()
        zeros3 = K.Vector(np.zeros(3 * n_new))
        rho_v, visc_v = K.Vector(np.full(n_new, rho_f)), K.Vector(np.full(n_new, visc_f))
        bf = np.zeros((n_new, 3))
        bf[:, 1] = self.g_y
        bf_v = K.Vector(bf.ravel())
        for b in range(buf):
            self.vu.SetSolutionStepValuesVector(new_nodes, K.MESH_DISPLACEMENT, zeros3, b)
            self.vu.SetSolutionStepValuesVector(new_nodes, K.DENSITY, rho_v, b)
            self.vu.SetSolutionStepValuesVector(new_nodes, K.VISCOSITY, visc_v, b)
            self.vu.SetSolutionStepValuesVector(new_nodes, K.BODY_FORCE, bf_v, b)

        wall_mp = new_mp.GetSubModelPart("NoSlip2D_OuterWalls")
        w_zeros = K.Vector(np.zeros(3 * wall_mp.NumberOfNodes()))
        has_macc = new_mp.HasNodalSolutionStepVariable(K.MESH_ACCELERATION)
        for b in range(buf):
            self.vu.SetSolutionStepValuesVector(wall_mp.Nodes, K.VELOCITY, w_zeros, b)
            self.vu.SetSolutionStepValuesVector(wall_mp.Nodes, K.MESH_VELOCITY, w_zeros, b)
            if has_macc:
                self.vu.SetSolutionStepValuesVector(wall_mp.Nodes, K.MESH_ACCELERATION, w_zeros, b)

        for idx, d in enumerate(self.discs):
            disc_mp = new_mp.GetSubModelPart(d["sub_name"])
            dpts = np.asarray(self.vu.GetCurrentPositionsVector(disc_mp.Nodes, 3)).reshape(-1, 3)
            cx, cy = float(centers[idx][0]), float(centers[idx][1])
            vx, vy, omega = float(vels[idx, 0]), float(vels[idx, 1]), float(vels[idx, 2])
            dv = np.zeros_like(dpts)
            dv[:, 0] = vx - omega * (dpts[:, 1] - cy)
            dv[:, 1] = vy + omega * (dpts[:, 0] - cx)
            dv_vec = K.Vector(dv.ravel())
            self.vu.SetSolutionStepValuesVector(disc_mp.Nodes, K.VELOCITY, dv_vec, 0)
            self.vu.SetSolutionStepValuesVector(disc_mp.Nodes, K.MESH_VELOCITY, dv_vec, 0)

    def _do_remesh(self, reason: str, t_now: float, s_now: int, centers: list[tuple[float, float]], angles: list[float], vels: np.ndarray, precomputed=None, max_gamma=0.0, max_size_ratio=0.0):
        t0 = time.perf_counter()
        old_mp = self.f_model["FluidModelPart"]
        pts, h_target = precomputed if precomputed is not None else ((p := self._coords(old_mp)), self._target_size(p, self._velocities(old_mp), centers))
        tmp_mdpa = Path(self._tmp_dir.name) / "fluid_remesh.mdpa"
        stats = generate_discs_mdpa(
            tmp_mdpa, self.width, self.height, self._disc_specs(centers), self.remesh_cfg,
            background_mesh=(pts, self.triangles, h_target), native=self.native,
        )
        nm, ns = self._build_fluid_stage(str(tmp_mdpa.with_suffix("")), t_now, s_now, preserve_vtu=True)
        self._transfer_solution(old_mp, nm["FluidModelPart"], centers, vels)
        if getattr(self, "smoothing", None) is not None:
            self.smoothing.detach()
        self._destroy_fluid_stage(self.f_stage, self.f_model)
        self.f_model, self.f_stage = nm, ns
        self._refresh_topology_cache(self.f_model["FluidModelPart"], triangles=stats["triangles_array"])
        self.ref_centers = list(centers)
        self.ref_angles = list(angles)
        sec = time.perf_counter() - t0
        self._remesh_seconds += sec
        self._remesh_counts[reason] += 1
        sm = getattr(self, "smoothing", None)
        self._remesh_writer.writerow(
            dict(
                record_type="remesh", step=s_now, time=t_now, remesh_event=reason,
                nodes=stats["nodes"], triangles=stats["triangles"],
                max_gamma=max_gamma, max_size_ratio=max_size_ratio,
                new_min_q=stats["min_mean_ratio"],
                remesh_seconds=sec,
                smoothing_calls=(sm.calls if sm else 0),
                smoothing_selected=(sm.selected if sm else 0),
                smoothing_moved=(sm.moved if sm else 0),
                optimizer_seconds=(sm.seconds if sm else 0.0),
                smoothing_seconds=(sm.smoothing_seconds if sm else 0.0),
                total_seconds=time.perf_counter() - self._started,
            )
        )
        self._remesh_file.flush()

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
                    for v in (K.DISPLACEMENT, K.ROTATION, K.VELOCITY, K.ANGULAR_VELOCITY, K.ACCELERATION, K.ANGULAR_ACCELERATION):
                        rb_node.SetSolutionStepValue(v, 0, rb_node.GetSolutionStepValue(v, 1))

            mesh_solver = self.f_stage._GetSolver().GetMeshMotionSolver()
            fluid_sub = self.f_stage._GetSolver().GetFluidSolver()
            disc_mps = [fluid_mp.GetSubModelPart(d["sub_name"]) for d in self.discs]

            q_init = []
            for i, d in enumerate(self.discs):
                q_init.extend([
                    prev_disp[i, 0] + self.dt * prev_vel[i, 0],
                    prev_disp[i, 1] + self.dt * prev_vel[i, 1],
                    d["radius"] * (prev_disp[i, 2] + self.dt * prev_vel[i, 2]),
                ])
            q_vec = K.Vector(q_init)
            self.aitken.InitializeSolutionStep()
            inverted = False
            fsi_converged = False
            fluid_converged = True
            res_norm = 0.0

            for it in range(1, self.max_it + 1):
                self._last_fsi_iters = it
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
                # Reuse smoothing's C++ inversion status when active; only scan Jacobian when smoothing is off.
                sm = getattr(self, "smoothing", None)
                if sm is not None and sm.settings["enable_smoothing"] and sm.last_move_inverted is not None:
                    if sm.last_move_inverted:
                        inverted = True
                        break
                elif self.native.min_jacobian(self._coords(fluid_mp), self.triangles) <= 0.0:
                    inverted = True
                    break

                for disc_mp in disc_mps:
                    self.vu.CopyVectorVar(K.MESH_VELOCITY, K.VELOCITY, disc_mp.Nodes)
                fluid_converged = bool(fluid_sub.SolveSolutionStep())

                rep_forces, self._last_gap_12, self._last_f_rep_12 = compute_repulsion_forces(
                    trial_centers, radii, densities, thicknesses, self.fluid_density, self.g_y, self.width, self.height, self.rep_cfg
                )

                r_list = []
                for i, d in enumerate(self.discs):
                    cx, cy = trial_centers[i]
                    rf, rm = K.ForceAndTorqueUtils.ComputeEquivalentForceAndTorque(disc_mps[i], [cx, cy, 0.0], K.REACTION, K.REACTION_MOMENT)
                    rb_nodes[i].SetSolutionStepValue(K.FORCE, 0, [-float(rf[0]) + float(rep_forces[i, 0]), -float(rf[1]) + float(rep_forces[i, 1]), 0.0])
                    rb_nodes[i].SetSolutionStepValue(K.MOMENT, 0, [0.0, 0.0, -float(rm[2])])
                    self.rb_solvers[i].SolveSolutionStep()
                    d_rb = rb_nodes[i].GetSolutionStepValue(K.DISPLACEMENT, 0)
                    rot_rb = rb_nodes[i].GetSolutionStepValue(K.ROTATION, 0)
                    r_list.extend([
                        float(d_rb[0]) - float(q_vec[3 * i]),
                        float(d_rb[1]) - float(q_vec[3 * i + 1]),
                        d["radius"] * float(rot_rb[2]) - float(q_vec[3 * i + 2]),
                    ])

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
                    prev_centers = [(d["x0"] + float(prev_disp[i, 0]), d["y0"] + float(prev_disp[i, 1])) for i, d in enumerate(self.discs)]
                    prev_angles = [float(prev_disp[i, 2]) for i in range(len(self.discs))]
                    self._do_remesh("rollback", prev_time, self.step - 1, prev_centers, prev_angles, prev_vel)
                    continue
                raise RuntimeError(f"Mesh inverted at step {self.step} (t={next_time:.4f}s)")

            self._last_fsi_converged = bool(fsi_converged and fluid_converged)
            if not self._last_fsi_converged:
                self._unconverged_steps += 1
            self._last_fsi_residual = res_norm
            for i, rb_node in enumerate(rb_nodes):
                d_rb = rb_node.GetSolutionStepValue(K.DISPLACEMENT, 0)
                v_rb = rb_node.GetSolutionStepValue(K.VELOCITY, 0)
                rot_rb = rb_node.GetSolutionStepValue(K.ROTATION, 0)
                omg_rb = rb_node.GetSolutionStepValue(K.ANGULAR_VELOCITY, 0)
                self.curr_disp[i] = [float(d_rb[0]), float(d_rb[1]), float(rot_rb[2])]
                self.curr_vel[i] = [float(v_rb[0]), float(v_rb[1]), float(omg_rb[2])]
            return self._last_fsi_converged
        return False

    def FinalizeSolutionStep(self):
        self.f_stage.FinalizeSolutionStep()
        for s in self.rb_solvers:
            s.FinalizeSolutionStep()

    def OutputSolutionStep(self):
        """Write VTK and trajectory for the accepted mesh of step k (prior to any post-step remesh)."""
        self.f_stage.OutputSolutionStep()
        for s in self.rb_solvers:
            s.OutputSolutionStep()

        centers = [(d["x0"] + float(self.curr_disp[i, 0]), d["y0"] + float(self.curr_disp[i, 1])) for i, d in enumerate(self.discs)]
        min_wall_gap = min(
            min(cx - d["radius"], self.width - cx - d["radius"], cy - d["radius"], self.height - cy - d["radius"])
            for (cx, cy), d in zip(centers, self.discs)
        )
        traj_row = dict(
            step=self.step, time=self.time, fsi_iters=self._last_fsi_iters,
            fsi_converged=self._last_fsi_converged, fsi_residual=self._last_fsi_residual,
            min_wall_gap=min_wall_gap,
        )
        if len(self.discs) >= 2:
            _, gap_12, f_rep_12 = compute_repulsion_forces(
                centers, [d["radius"] for d in self.discs], [d["density"] for d in self.discs],
                [d["thickness"] for d in self.discs], self.fluid_density, self.g_y, self.width, self.height, self.rep_cfg
            )
            traj_row["gap_12"] = gap_12
            traj_row["f_rep_12"] = f_rep_12
        for i in range(len(self.discs)):
            traj_row[f"x{i + 1}"] = centers[i][0]
            traj_row[f"y{i + 1}"] = centers[i][1]
            traj_row[f"vx{i + 1}"] = float(self.curr_vel[i, 0])
            traj_row[f"vy{i + 1}"] = float(self.curr_vel[i, 1])
            traj_row[f"omega{i + 1}"] = float(self.curr_vel[i, 2])
        self._traj_writer.writerow(traj_row)
        if self.step % 20 == 0:
            self._traj_file.flush()

    def AdaptMeshAfterOutput(self):
        """Evaluate remesh triggers after step k's VTK and mesh_smoothing.csv have been recorded."""
        if not bool(self.remesh_cfg.get("enable_remesh", True)):
            return
        fluid_mp = self.f_model["FluidModelPart"]
        sm = getattr(self, "smoothing", None)
        if sm is not None and sm.last_step_coords is not None and len(sm.last_step_coords) == fluid_mp.NumberOfNodes():
            pts = sm.last_step_coords
            max_gamma = float(sm.last_step_max_gamma)
        else:
            pts = self._coords(fluid_mp)
            _, max_gamma = self.native.jacobian_and_gamma(pts, self.triangles)
        trig_q = max_gamma > float(self.remesh_cfg.get("radius_ratio_max", 3.0))
        quality_only = bool(self.remesh_cfg.get("quality_only", False))

        # Fast-path: when quality_only=True (e.g. DKT) and radius ratio is within tolerance,
        # skip velocity-gradient, gradation, and percentile calculations completely.
        if quality_only and not trig_q:
            return

        centers = [(d["x0"] + float(self.curr_disp[i, 0]), d["y0"] + float(self.curr_disp[i, 1])) for i, d in enumerate(self.discs)]
        angles = [float(self.curr_disp[i, 2]) for i in range(len(self.discs))]
        vels = self._velocities(fluid_mp)
        h_target = self._target_size(pts, vels, centers)

        max_size_ratio = 1.0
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
            event = "both" if (trig_q and trig_s) else ("quality" if trig_q else "size")
            self._do_remesh(event, self.time, self.step, centers, angles, self.curr_vel, precomputed=(pts, h_target), max_gamma=max_gamma, max_size_ratio=max_size_ratio)

    def Finalize(self):
        if self.f_model is not None and self._remesh_writer is not None:
            mp = self.f_model["FluidModelPart"]
            sm = getattr(self, "smoothing", None)
            c = self._remesh_counts
            self._remesh_writer.writerow(
                dict(
                    record_type="summary",
                    step=self.step,
                    time=self.time,
                    remesh_event=f"total={sum(c.values())},quality={c['quality']},size={c['size']},both={c['both']},rollback={c['rollback']},unconverged={self._unconverged_steps}",
                    nodes=mp.NumberOfNodes(),
                    triangles=mp.NumberOfElements(),
                    max_gamma="",
                    max_size_ratio="",
                    new_min_q="",
                    remesh_seconds=self._remesh_seconds,
                    smoothing_calls=(sm.calls if sm else 0),
                    smoothing_selected=(sm.selected if sm else 0),
                    smoothing_moved=(sm.moved if sm else 0),
                    optimizer_seconds=(sm.seconds if sm else 0.0),
                    smoothing_seconds=(sm.smoothing_seconds if sm else 0.0),
                    total_seconds=time.perf_counter() - self._started,
                )
            )
            self._remesh_file.close()
            self._remesh_writer = None
        if self._traj_file is not None:
            self._traj_file.close()
            self._traj_file = None
        if getattr(self, "smoothing", None) is not None:
            self.smoothing.detach()
        self._destroy_fluid_stage(self.f_stage, self.f_model)
        self.f_stage = self.f_model = None
        for s in self.rb_solvers:
            s.Finalize()
        self.rb_solvers.clear()
        self.rb_models.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
