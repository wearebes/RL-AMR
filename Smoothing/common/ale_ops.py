"""Shared multi-disc ALE mesh operations (Gmsh generation, size field, Kratos I/O, remesh/transfer)."""
import json
import math
from pathlib import Path
import time

import gmsh
import numpy as np
import KratosMultiphysics as K
import KratosMultiphysics.MappingApplication  # noqa: F401 - registers nearest_element mapper
from KratosMultiphysics.FluidDynamicsApplication.fluid_dynamics_analysis import FluidDynamicsAnalysis


def extract_unique_edges(triangles: np.ndarray) -> np.ndarray:
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def triangle_det(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return signed Jacobian (2 * signed area) for 2D XY triangles."""
    p0, p1, p2 = points[triangles[:, 0], :2], points[triangles[:, 1], :2], points[triangles[:, 2], :2]
    return (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])


def triangle_metrics(points: np.ndarray, triangles: np.ndarray):
    """Return signed Jacobian (2*area), Verdict radius ratio, and mean ratio."""
    p0, p1, p2 = points[triangles[:, 0], :2], points[triangles[:, 1], :2], points[triangles[:, 2], :2]
    e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
    det = e01[:, 0] * (p2[:, 1] - p0[:, 1]) - e01[:, 1] * (p2[:, 0] - p0[:, 0])
    area = 0.5 * det
    l0, l1, l2 = np.linalg.norm(e01, axis=1), np.linalg.norm(e12, axis=1), np.linalg.norm(e20, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        radius_ratio = np.where(area > 0.0, (l0 * l1 * l2 * (l0 + l1 + l2)) / (16.0 * area * area), np.inf)
        mean_ratio = 2.0 * math.sqrt(3.0) * det / (l0 * l0 + l1 * l1 + l2 * l2)
    return det, radius_ratio, mean_ratio


def generate_discs_mdpa(
    output_mdpa: Path,
    width: float,
    height: float,
    discs: list[dict],
    size_cfg: dict,
    background_mesh: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Generate body-fitted 2D triangular Kratos .mdpa for N circular discs via Gmsh Frontal-Delaunay.

    Each entry in `discs` must have keys:
        - "name": SubModelPart suffix, e.g. "Disc_1" -> NoSlip2D_Disc_1, ALEMeshDisplacementBC2D_Disc_1
        - "center": (xc, yc)
        - "radius": float
    """
    h_min, h_max = float(size_cfg["h_min"]), float(size_cfg["h_max"])
    n_kappa = float(size_cfg["curvature_segments_N_kappa"])
    n_d = float(size_cfg["gap_cells_N_D"])
    slope = max(float(size_cfg["gradation_value"]) - 1.0, 0.15)

    disc_geom = []
    for d in discs:
        xc, yc = float(d["center"][0]), float(d["center"][1])
        r = float(d["radius"])
        h_curv = (2.0 * math.pi * r) / n_kappa
        d_wall = min(xc - r, width - xc - r, yc - r, height - yc - r)
        h_wall = d_wall / n_d if d_wall > 0.0 else h_min
        disc_geom.append(dict(name=str(d["name"]), xc=xc, yc=yc, r=r, h_curv=h_curv, d_wall=d_wall, h_wall=h_wall))

    pair_gaps = []
    for i in range(len(disc_geom)):
        for j in range(i + 1, len(disc_geom)):
            di, dj = disc_geom[i], disc_geom[j]
            d_ij = math.hypot(di["xc"] - dj["xc"], di["yc"] - dj["yc"]) - (di["r"] + dj["r"])
            if d_ij <= 0.0:
                raise ValueError(f"Discs {di['name']} and {dj['name']} overlap or touch (gap={d_ij:.3e})")
            h_ij = max(h_min, d_ij / n_d)
            mx, my = 0.5 * (di["xc"] + dj["xc"]), 0.5 * (di["yc"] + dj["yc"])
            pair_gaps.append((i, j, d_ij, h_ij, mx, my, min(di["r"], dj["r"])))

    for i, dg in enumerate(disc_geom):
        h_local = min(dg["h_curv"], dg["h_wall"])
        for a, b, _, h_ij, _, _, _ in pair_gaps:
            if i == a or i == b:
                h_local = min(h_local, h_ij)
        dg["h_disc"] = max(h_min, h_local)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("multi_disc_fluid")

        geo = gmsh.model.geo
        p = [geo.addPoint(x, y, 0.0, h_max) for x, y in ((0, 0), (width, 0), (width, height), (0, height))]
        walls = [geo.addLine(p[i], p[(i + 1) % 4]) for i in range(4)]
        outer_loop = geo.addCurveLoop(walls)

        disc_loops = []
        disc_curves_list = []
        curve_to_h_curv = {}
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
            for ct in curves:
                curve_to_h_curv[ct] = dg["h_curv"]

        surf = geo.addPlaneSurface([outer_loop, *disc_loops])
        geo.synchronize()

        gmsh.model.addPhysicalGroup(2, [surf], name="Parts_Fluid")
        gmsh.model.addPhysicalGroup(1, walls, name="NoSlip2D_OuterWalls")
        for dg, curves in zip(disc_geom, disc_curves_list):
            gmsh.model.addPhysicalGroup(1, curves, name=f"NoSlip2D_{dg['name']}")

        for key, val in (
            ("Mesh.Algorithm", 6),
            ("Mesh.MeshSizeMin", h_min),
            ("Mesh.MeshSizeMax", h_max),
            ("Mesh.MeshSizeFromPoints", 0),
            ("Mesh.MeshSizeFromCurvature", 0),
            ("Mesh.MeshSizeExtendFromBoundary", 0),
        ):
            gmsh.option.setNumber(key, val)

        if background_mesh is not None:
            from scipy.spatial import cKDTree

            old_pts, _, old_h = background_mesh
            bg_tree = cKDTree(old_pts[:, :2])

            def size_cb(dim, tag, x, y, z, lc):
                dists, idxs = bg_tree.query((x, y), k=3)
                h = float(old_h[idxs[0]]) if dists[0] < 1e-12 else float(np.dot(1.0 / dists, old_h[idxs]) / np.sum(1.0 / dists))
                if dim == 1 and tag in curve_to_h_curv:
                    h = min(h, curve_to_h_curv[tag])
                for i, j, d_ij, h_ij, _, _, r_min in pair_gaps:
                    if h_ij < h:
                        di, dj = disc_geom[i], disc_geom[j]
                        s_i = max(math.hypot(x - di["xc"], y - di["yc"]) - di["r"], 0.0)
                        s_j = max(math.hypot(x - dj["xc"], y - dj["yc"]) - dj["r"], 0.0)
                        excess = (s_i + s_j) - d_ij
                        if excess <= max(d_ij, r_min):
                            h = min(h, h_ij + slope * max(excess, 0.0))
                return max(h_min, min(h_max, h))
        else:
            def size_cb(dim, tag, x, y, z, lc):
                h = h_max
                s_list = []
                for dg in disc_geom:
                    d_disc = max(math.hypot(x - dg["xc"], y - dg["yc"]) - dg["r"], 0.0)
                    s_list.append(d_disc)
                    h_d = dg["h_curv"] + slope * d_disc
                    if dg["d_wall"] > 0.0 and dg["h_wall"] < h_max:
                        h_d = min(h_d, max(h_min, dg["h_wall"]) + slope * max(d_disc - dg["d_wall"], 0.0))
                    if h_d < h:
                        h = h_d
                for i, j, d_ij, h_ij, _, _, _ in pair_gaps:
                    excess = max((s_list[i] + s_list[j]) - d_ij, 0.0)
                    h_pair = h_ij + slope * excess
                    if h_pair < h:
                        h = h_pair
                return max(h_min, min(h_max, h))

        gmsh.model.mesh.setSizeCallback(size_cb)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.optimize("Netgen")

        etypes, _, enodes = gmsh.model.mesh.getElements(2, surf)
        tri_tags = next(np.asarray(en, dtype=np.int64).reshape(-1, 3) for et, en in zip(etypes, enodes) if et == 2)
        all_tags, all_coords, _ = gmsh.model.mesh.getNodes()
        all_tags = np.asarray(all_tags, dtype=np.int64)
        all_coords = np.asarray(all_coords, dtype=np.float64).reshape(-1, 3)
        mask = np.isin(all_tags, np.unique(tri_tags))
        order = np.argsort(all_tags[mask])
        node_tags, node_coords = all_tags[mask][order], all_coords[mask][order]
        tag2id = {int(t): i + 1 for i, t in enumerate(node_tags)}
        tris = np.vectorize(tag2id.get)(tri_tags)

        det, _, _ = triangle_metrics(node_coords, tris - 1)
        neg = det < 0.0
        if np.any(neg):
            tris[neg] = tris[neg][:, [0, 2, 1]]

        def curve_edges(tags):
            out = []
            for ct in tags:
                ets, _, ens = gmsh.model.mesh.getElements(1, ct)
                for et, en in zip(ets, ens):
                    if et == 1:
                        out.append(np.vectorize(tag2id.get)(np.asarray(en, dtype=np.int64).reshape(-1, 2)))
            return np.vstack(out)

        wall_edges = curve_edges(walls)
        wall_ids = sorted({int(n) for n in wall_edges.ravel()})
        disc_edge_groups = []
        all_edge_blocks = [wall_edges]
        cond_offset = len(wall_edges)
        for dg, curves in zip(disc_geom, disc_curves_list):
            d_edges = curve_edges(curves)
            d_ids = sorted({int(n) for n in d_edges.ravel()})
            c_range = range(cond_offset + 1, cond_offset + len(d_edges) + 1)
            disc_edge_groups.append((dg["name"], d_ids, c_range))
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

        sections = [
            "Begin ModelPartData\nEnd ModelPartData\n",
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
        for name, d_ids, c_range in disc_edge_groups:
            sections.append(sub_block(f"NoSlip2D_{name}", d_ids, c_range))
        sections.append(sub_block("PressurePin_TopCorner", [pin_id]))
        sections.append(sub_block("ALEMeshDisplacementBC2D_OuterWalls", wall_ids))
        for name, d_ids, _ in disc_edge_groups:
            sections.append(sub_block(f"ALEMeshDisplacementBC2D_{name}", d_ids))

        output_mdpa.write_text("\n".join(sections))
        det, r_ratio, m_ratio = triangle_metrics(node_coords, tris - 1)
        return dict(nodes=n_nodes, triangles=n_tris, max_radius_ratio=float(r_ratio.max()), min_mean_ratio=float(m_ratio.min()), min_J=float(det.min()))
    finally:
        gmsh.finalize()


class MeshOperations:
    """Bulk Kratos VariableUtils I/O, smoothing hook, remesh triggers, and solution transfer for N discs."""

    def __init__(self, width: float, height: float, remesh_cfg: dict, smoothing_cfg: dict | None = None):
        self.width, self.height = float(width), float(height)
        self.vu = K.VariableUtils()
        self.enable_remesh = bool(remesh_cfg.get("enable_remesh", True))
        self.quality_only = bool(remesh_cfg.get("quality_only", False))
        trig = remesh_cfg["remesh_triggers"]
        self.gamma_max_tol = float(trig["radius_ratio_max"])
        self.alpha_size = float(trig["size_ratio_alpha"])
        self.size_cfg = dict(remesh_cfg["size_field"])
        self.mapping_cfg = dict(remesh_cfg["mapping_parameters"])
        self.vars_to_map = list(remesh_cfg["variables_to_map"])
        self.triangles = self.unique_edges = self.reference = self.fixed = None

        self.smooth_cfg = dict(smoothing_cfg) if smoothing_cfg else {"enable_smoothing": False}
        self.native = self.optimizer = None
        self.smooth_calls = self.smooth_selected = self.smooth_evals = self.smooth_moved = self.smooth_rejected = 0
        self.optimizer_seconds = 0.0
        self.smooth_seconds = 0.0
        self._coords = None
        if self.smooth_cfg.get("enable_smoothing", False) and self.smooth_cfg["method"] == "prcg":
            from mesh_smoothing import MesquiteLibrary

            self.native = MesquiteLibrary(self.smooth_cfg["library_path"])

    def bind(self, fluid_mp, mesh_solver=None):
        node_ids = [n.Id for n in fluid_mp.Nodes]
        if any(a >= b for a, b in zip(node_ids, node_ids[1:])):
            raise ValueError("Expected fluid model part nodes in strictly ascending Node ID order")
        id2idx = {nid: i for i, nid in enumerate(node_ids)}
        self.triangles = np.array([[id2idx[n.Id] for n in e.GetGeometry()] for e in fluid_mp.Elements], dtype=np.int64)
        self.unique_edges = extract_unique_edges(self.triangles)
        self.reference = np.asarray(self.vu.GetInitialPositionsVector(fluid_mp.Nodes, 3), dtype=np.float64).reshape(-1, 3)
        self._coords = np.empty_like(self.reference)
        boundary_ids = {n.Id for c in fluid_mp.Conditions for n in c.GetGeometry()}
        self.fixed = np.array(
            [
                1
                if (
                    n.Id in boundary_ids
                    or n.Is(K.INTERFACE)
                    or n.IsFixed(K.MESH_DISPLACEMENT_X)
                    or n.IsFixed(K.MESH_DISPLACEMENT_Y)
                )
                else 0
                for n in fluid_mp.Nodes
            ],
            dtype=np.int32,
        )
        if self.smooth_cfg.get("enable_smoothing", False) and mesh_solver is not None:
            if self.smooth_cfg["method"] == "prcg":
                self.optimizer = self.native
            else:
                from mesh_smoothing import PatchSmoother

                self.optimizer = PatchSmoother(None, self.smooth_cfg, self.triangles, len(self.reference))
            original_move = mesh_solver.MoveMesh

            def smoothed_move():
                self._apply_smoothing(fluid_mp)
                return original_move()

            mesh_solver.MoveMesh = smoothed_move

    def _apply_smoothing(self, fluid_mp):
        t0 = time.perf_counter()
        try:
            nodes = fluid_mp.Nodes
            disp = np.asarray(self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3), dtype=np.float64).reshape(-1, 3)
            np.add(self.reference, disp, out=self._coords)
            res, _ = self.optimizer.smooth(self._coords, self.triangles, self.fixed, self.smooth_cfg)
            self.smooth_calls += int(res.called)
            self.smooth_selected += int(res.selected)
            self.smooth_evals += int(res.selected) * int(self.smooth_cfg.get("outer_iteration_limit", 1))
            self.smooth_moved += int(res.moved)
            self.optimizer_seconds += float(res.seconds)
            if res.status == 1:
                try:
                    self.vu.SetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, K.Vector((self._coords - self.reference).ravel()), 0)
                except Exception:
                    self.vu.SetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, K.Vector(disp.ravel()), 0)
                    self.smooth_rejected += 1
            elif res.status not in (0, 3):
                self.smooth_rejected += 1
        finally:
            self.smooth_seconds += time.perf_counter() - t0

    def coords(self, fluid_mp) -> np.ndarray:
        return np.asarray(self.vu.GetCurrentPositionsVector(fluid_mp.Nodes, 3), dtype=np.float64).reshape(-1, 3)

    def velocities(self, fluid_mp) -> np.ndarray:
        return np.asarray(self.vu.GetSolutionStepValuesVector(fluid_mp.Nodes, K.VELOCITY, 0, 3), dtype=np.float64).reshape(-1, 3)

    def snapshot(self, fluid_mp):
        nodes = fluid_mp.Nodes
        return (
            self.vu.GetCurrentPositionsVector(nodes, 3),
            self.vu.GetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, 0, 3),
            self.vu.GetSolutionStepValuesVector(nodes, K.MESH_VELOCITY, 0, 3),
        )

    def restore(self, fluid_mp, snap):
        nodes = fluid_mp.Nodes
        pos, mdisp, mvel = snap
        self.vu.SetCurrentPositionsVector(nodes, pos)
        self.vu.SetSolutionStepValuesVector(nodes, K.MESH_DISPLACEMENT, mdisp, 0)
        self.vu.SetSolutionStepValuesVector(nodes, K.MESH_VELOCITY, mvel, 0)

    def _target_size(self, pts: np.ndarray, vels: np.ndarray, discs: list[dict]) -> np.ndarray:
        """Saksono (2007) Sec. 9.1 Eqs. (50)-(52) nodal target size + inter-disc & wall gaps + gradation."""
        cfg = self.size_cfg
        h_min, h_max = float(cfg["h_min"]), float(cfg["h_max"])
        n_kappa = float(cfg["curvature_segments_N_kappa"])
        n_d = float(cfg["gap_cells_N_D"])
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
            ratio = np.clip(1.0 - grad_u / float(cfg["grad_u_hmin"]), 0.0, 1.0)
            h_new = h_min + (h_max - h_min) * (ratio * ratio)
        else:
            h_new = np.full(len(pts), h_max, dtype=np.float64)

        dists = []
        for d in discs:
            xc, yc = float(d["center"][0]), float(d["center"][1])
            r = float(d["radius"])
            dist_i = np.maximum(np.hypot(xy[:, 0] - xc, xy[:, 1] - yc) - r, 0.0)
            dists.append((xc, yc, r, dist_i))
            h_curv = (2.0 * math.pi * r) / n_kappa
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
        step_inc = (float(cfg["gradation_value"]) - 1.0) * np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)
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

    def determine_inversion(self, fluid_mp) -> bool:
        return bool(triangle_det(self.coords(fluid_mp), self.triangles).min() <= 0.0)

    def determine_remesh(self, fluid_mp, discs: list[dict]) -> dict:
        pts, vels = self.coords(fluid_mp), self.velocities(fluid_mp)
        det, r_ratio, m_ratio = triangle_metrics(pts, self.triangles)
        max_gamma, min_mr, min_j = float(r_ratio.max()), float(m_ratio.min()), float(det.min())

        edges = self.unique_edges
        elen = np.linalg.norm(pts[edges[:, 1], :2] - pts[edges[:, 0], :2], axis=1)
        h_sum, h_cnt = np.zeros(len(pts)), np.zeros(len(pts), dtype=np.int64)
        np.add.at(h_sum, edges[:, 0], elen)
        np.add.at(h_sum, edges[:, 1], elen)
        np.add.at(h_cnt, edges[:, 0], 1)
        np.add.at(h_cnt, edges[:, 1], 1)
        h_n = np.where(h_cnt > 0, h_sum / h_cnt, 0.0)

        h_target = self._target_size(pts, vels, discs)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_up = np.where(h_n > 0.0, h_target / h_n, 1.0)
            r_dn = np.where(h_target > 0.0, h_n / h_target, 1.0)
        max_size_ratio = float(max(np.percentile(r_up, 99.0), np.percentile(r_dn, 99.0)))

        trig_q = max_gamma > self.gamma_max_tol
        trig_s = (not self.quality_only) and (max_size_ratio > self.alpha_size)
        event = "both" if (trig_q and trig_s) else ("quality" if trig_q else ("size" if trig_s else "none"))
        return dict(
            should_remesh=self.enable_remesh and (trig_q or trig_s),
            event=event,
            nodes=len(pts),
            triangles=len(self.triangles),
            max_gamma=max_gamma,
            min_mean_ratio=min_mr,
            min_J=min_j,
            max_size_ratio=max_size_ratio,
            coords=pts,
            h_target=h_target,
        )

    def _get_var(self, nodes, var, step: int):
        return (
            self.vu.GetSolutionStepValuesVector(nodes, var, step)
            if isinstance(var, K.DoubleVariable)
            else self.vu.GetSolutionStepValuesVector(nodes, var, step, 3)
        )

    def transfer_solution(self, old_mp, new_mp, disc_states: list[dict], gravity_y: float):
        """Transfer nodal fields across remesh and enforce exact boundary velocities on walls & discs.

        Each entry in `disc_states` has keys: "name", "center" (cx, cy), "vel" (vx, vy), "omega" (float).
        """
        buf = new_mp.GetBufferSize()
        n0 = next(iter(new_mp.Nodes))
        rho_f, visc_f = float(n0.GetSolutionStepValue(K.DENSITY, 0)), float(n0.GetSolutionStepValue(K.VISCOSITY, 0))

        mapper = K.MapperFactory.CreateMapper(
            old_mp.GetSubModelPart(self.mapping_cfg.get("interface_submodel_part_origin", "Parts_Fluid")),
            new_mp.GetSubModelPart(self.mapping_cfg.get("interface_submodel_part_destination", "Parts_Fluid")),
            K.Parameters(
                json.dumps(
                    {
                        "mapper_type": self.mapping_cfg.get("mapper_type", "nearest_element"),
                        "echo_level": int(self.mapping_cfg.get("echo_level", 0)),
                    }
                )
            ),
        )
        vars_to_map = [
            getattr(K, name)
            for name in self.vars_to_map
            if hasattr(K, name)
            and old_mp.HasNodalSolutionStepVariable(getattr(K, name))
            and new_mp.HasNodalSolutionStepVariable(getattr(K, name))
        ]
        old_nodes, new_nodes = old_mp.Nodes, new_mp.Nodes
        saved_b0 = {v: self._get_var(old_nodes, v, 0) for v in vars_to_map}
        for b in range(1, buf):
            for v in vars_to_map:
                self.vu.SetSolutionStepValuesVector(old_nodes, v, self._get_var(old_nodes, v, b), 0)
                mapper.Map(v, v)
                self.vu.SetSolutionStepValuesVector(new_nodes, v, self._get_var(new_nodes, v, 0), b)
        for v in vars_to_map:
            self.vu.SetSolutionStepValuesVector(old_nodes, v, saved_b0[v], 0)
            mapper.Map(v, v)

        n_new = new_mp.NumberOfNodes()
        zeros3 = K.Vector(np.zeros(3 * n_new))
        rho_v, visc_v = K.Vector(np.full(n_new, rho_f)), K.Vector(np.full(n_new, visc_f))
        bf = np.zeros((n_new, 3))
        bf[:, 1] = gravity_y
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

        for ds in disc_states:
            disc_mp = new_mp.GetSubModelPart(f"NoSlip2D_{ds['name']}")
            dpts = np.asarray(self.vu.GetCurrentPositionsVector(disc_mp.Nodes, 3)).reshape(-1, 3)
            cx, cy = float(ds["center"][0]), float(ds["center"][1])
            vx, vy = float(ds["vel"][0]), float(ds["vel"][1])
            omega = float(ds["omega"])
            dv = np.zeros_like(dpts)
            dv[:, 0] = vx - omega * (dpts[:, 1] - cy)
            dv[:, 1] = vy + omega * (dpts[:, 0] - cx)
            dv_vec = K.Vector(dv.ravel())
            self.vu.SetSolutionStepValuesVector(disc_mp.Nodes, K.VELOCITY, dv_vec, 0)
            self.vu.SetSolutionStepValuesVector(disc_mp.Nodes, K.MESH_VELOCITY, dv_vec, 0)

    def remesh_mdpa(self, fluid_mp, output_mdpa: Path, discs: list[dict], precomputed=None) -> dict:
        pts, h_target = (
            precomputed
            if precomputed is not None
            else ((p := self.coords(fluid_mp)), self._target_size(p, self.velocities(fluid_mp), discs))
        )
        return generate_discs_mdpa(
            output_mdpa,
            self.width,
            self.height,
            discs,
            self.size_cfg,
            background_mesh=(pts, self.triangles, h_target),
        )


class AppendVtuFluidStage(FluidDynamicsAnalysis):
    """Preserves earlier VTU files across remesh segments."""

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
