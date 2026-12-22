"""Adaptive Gmsh remeshing, size-field computation, and Kratos field transfer for rigid-disc ALE FSI."""
import math

import gmsh
import numpy as np
import KratosMultiphysics as K


def extract_unique_edges(triangles: np.ndarray) -> np.ndarray:
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def triangle_min_jacobian(points: np.ndarray, triangles: np.ndarray) -> float:
    """Return minimum signed Jacobian (2 * signed area) for 2D XY triangles."""
    x0, x1, x2 = points[:, 0][triangles.T]
    y0, y1, y2 = points[:, 1][triangles.T]
    return float(((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).min())


def triangle_jacobian_and_gamma(points: np.ndarray, triangles: np.ndarray) -> tuple[float, float]:
    """Return (min signed Jacobian, max Verdict radius ratio R / (2r)) for 2D XY triangles."""
    x0, x1, x2 = points[:, 0][triangles.T]
    y0, y1, y2 = points[:, 1][triangles.T]
    dx, dy = x1 - x0, y1 - y0
    det = dx * (y2 - y0) - dy * (x2 - x0)
    min_j = float(det.min())
    if min_j <= 0.0:
        return min_j, float("inf")
    l0 = np.hypot(dx, dy)
    l1 = np.hypot(x2 - x1, y2 - y1)
    l2 = np.hypot(x0 - x2, y0 - y2)
    gamma = (l0 * l1 * l2 * (l0 + l1 + l2)) / (4.0 * det * det)
    return min_j, float(gamma.max())


def get_step_var(vu: K.VariableUtils, nodes, var, slot: int):
    return (
        vu.GetSolutionStepValuesVector(nodes, var, slot)
        if isinstance(var, K.DoubleVariable)
        else vu.GetSolutionStepValuesVector(nodes, var, slot, 3)
    )


def compute_target_size(
    pts: np.ndarray,
    vels: np.ndarray,
    triangles: np.ndarray,
    unique_edges: np.ndarray,
    discs: list[dict],
    centers: list[tuple[float, float]],
    width: float,
    height: float,
    cfg: dict,
    edge_lengths: np.ndarray | None = None,
) -> np.ndarray:
    h_min, h_max = float(cfg["h_min"]), float(cfg["h_max"])
    n_d = float(cfg.get("gap_cells_N_D", 3))
    xy = pts[:, :2]

    if cfg.get("enable_flow_refinement", True):
        x0, x1, x2 = xy[:, 0][triangles.T]
        y0, y1, y2 = xy[:, 1][triangles.T]
        det = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        area = 0.5 * np.abs(det)
        bx = np.stack([y1 - y2, y2 - y0, y0 - y1], axis=1) / det[:, None]
        by = np.stack([x2 - x1, x0 - x2, x1 - x0], axis=1) / det[:, None]
        ux, uy = vels[triangles, 0], vels[triangles, 1]
        eg = np.sqrt((ux * bx).sum(1) ** 2 + (ux * by).sum(1) ** 2 + (uy * bx).sum(1) ** 2 + (uy * by).sum(1) ** 2)
        num, den = np.zeros(len(pts)), np.zeros(len(pts))
        weighted = area * eg
        for k in range(3):
            np.add.at(num, triangles[:, k], weighted)
            np.add.at(den, triangles[:, k], area)
        grad_u = np.where(den > 0.0, num / den, 0.0)
        ratio = np.clip(1.0 - grad_u / float(cfg.get("grad_u_hmin", 100.0)), 0.0, 1.0)
        h_new = h_min + (h_max - h_min) * (ratio * ratio)
    else:
        h_new = np.full(len(pts), h_max, dtype=np.float64)

    dists = []
    for idx, d in enumerate(discs):
        xc, yc = float(centers[idx][0]), float(centers[idx][1])
        r = d["radius"]
        dist_i = np.maximum(np.hypot(xy[:, 0] - xc, xy[:, 1] - yc) - r, 0.0)
        dists.append((xc, yc, r, dist_i))
        h_curv = (2.0 * math.pi * r) / float(d["n_kappa"])
        h_new[dist_i < 0.5 * h_min] = np.minimum(h_new[dist_i < 0.5 * h_min], h_curv)
        for d_gap, mask in (
            (xc - r, xy[:, 0] <= xc),
            (width - xc - r, xy[:, 0] >= xc),
            (yc - r, xy[:, 1] <= yc),
            (height - yc - r, xy[:, 1] >= yc),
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
    if edge_lengths is None:
        a, b = unique_edges.T
        edge_lengths = np.linalg.norm(xy[b] - xy[a], axis=1)
    step_inc = (float(cfg.get("gradation_value", 1.25)) - 1.0) * edge_lengths
    for _ in range(16):
        ha, hb = h_new[unique_edges[:, 0]], h_new[unique_edges[:, 1]]
        m_ab, m_ba = hb > ha + step_inc, ha > hb + step_inc
        if not (np.any(m_ab) or np.any(m_ba)):
            break
        if np.any(m_ab):
            np.minimum.at(h_new, unique_edges[m_ab, 1], ha[m_ab] + step_inc[m_ab])
        if np.any(m_ba):
            np.minimum.at(h_new, unique_edges[m_ba, 0], hb[m_ba] + step_inc[m_ba])
    return np.clip(h_new, h_min, h_max)


def generate_mesh(width, height, discs, centers, points, triangles, sizes, settings):
    """Generate a channel with circular holes using the ALE mesh as a size field."""
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", int(settings.get("echo_level", 0) > 0))
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("fluid")
        geo = gmsh.model.geo
        corners = [geo.addPoint(x, y, 0) for x, y in
                   [(0, 0), (width, 0), (width, height), (0, height)]]
        walls = [geo.addLine(corners[i - 1], corners[i]) for i in range(4)]
        loops = [geo.addCurveLoop(walls)]
        boundaries = [("NoSlip2D_OuterWalls", "ALEMeshDisplacementBC2D_OuterWalls", walls)]
        for disc, (x, y) in zip(discs, centers):
            r = disc["radius"]
            center = geo.addPoint(x, y, 0)
            ring = [geo.addPoint(x + dx, y + dy, 0) for dx, dy in
                    [(r, 0), (0, -r), (-r, 0), (0, r)]]
            arcs = [geo.addCircleArc(ring[i - 1], center, ring[i]) for i in range(4)]
            for arc in arcs:
                geo.mesh.setTransfiniteCurve(arc, math.ceil(disc["n_kappa"] / 4) + 1)
            loops.append(geo.addCurveLoop(arcs))
            boundaries.append((disc["sub_name"], disc["ale_name"], arcs))
        geo.addPlaneSurface(loops)
        geo.synchronize()

        # Gmsh ST data stores x[3], y[3], z[3], h[3] for each old triangle.
        data = np.column_stack((points[triangles].transpose(0, 2, 1).reshape(-1, 9),
                                sizes[triangles]))
        view = gmsh.view.add("target_size")
        gmsh.view.addListData(view, "ST", len(triangles), data.ravel())
        mesh = gmsh.model.mesh
        field = mesh.field.add("PostView")
        mesh.field.setNumber(field, "ViewTag", view)
        mesh.field.setAsBackgroundMesh(field)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", settings["h_min"])
        gmsh.option.setNumber("Mesh.MeshSizeMax", settings["h_max"])
        mesh.generate(2)

        # Exclude construction points at the disc centers.
        tags, coords, _ = mesh.getNodes()
        cells = mesh.getElementsByType(2)[1].reshape(-1, 3)
        used = np.unique(cells)
        order = np.argsort(tags)
        xyz = coords.reshape(-1, 3)[order[np.searchsorted(tags[order], used)]]
        groups = []
        for name, ale, curves in boundaries:
            lines = np.concatenate([mesh.getElementsByType(1, c)[1] for c in curves])
            groups.append((name, ale, np.searchsorted(used, lines).reshape(-1, 2) + 1))
        return xyz, np.searchsorted(used, cells) + 1, groups
    finally:
        gmsh.finalize()


def populate_fluid(part, mesh):
    """Create the same volume, skin and ALE groups as the initial MDPA."""
    xyz, cells, groups = mesh
    wall_prop = part.CreateNewProperties(0)
    fluid_prop = part.CreateNewProperties(1)
    for i, point in enumerate(xyz, 1):
        part.CreateNewNode(i, *point)
    for i, cell in enumerate(cells.tolist(), 1):
        part.CreateNewElement("Element2D3N", i, cell, fluid_prop)
    volume = part.CreateSubModelPart("Parts_Fluid")
    volume.AddNodes(list(range(1, len(xyz) + 1)))
    volume.AddElements(list(range(1, len(cells) + 1)))
    first = 1
    for name, ale, edges in groups:
        skin = part.CreateSubModelPart(name)
        ids = np.unique(edges).tolist()
        skin.AddNodes(ids)
        if ale != name:
            part.CreateSubModelPart(ale).AddNodes(ids)
        for i, edge in enumerate(edges.tolist(), first):
            part.CreateNewCondition("WallCondition2D2N", i, edge, wall_prop)
        skin.AddConditions(list(range(first, first + len(edges))))
        first += len(edges)
    pin = int(np.argmax(xyz[:, 1] - xyz[:, 0])) + 1
    part.CreateSubModelPart("PressurePin_TopCorner").AddNodes([pin])


def transfer_fluid_history(vu: K.VariableUtils, old, new, history_var_names: tuple[str, ...]):
    """Map every time layer onto the new mesh and rebase MESH_DISPLACEMENT."""
    mapper = K.MapperFactory.CreateMapper(
        old.GetSubModelPart("Parts_Fluid"),
        new.GetSubModelPart("Parts_Fluid"),
        K.Parameters('{"mapper_type":"nearest_element"}'),
    )
    for name in history_var_names:
        var = getattr(K, name)
        if not old.HasNodalSolutionStepVariable(var):
            continue
        # Kratos Mapper reads and writes slot zero. Restore current slot last.
        current = get_step_var(vu, old.Nodes, var, 0)
        for slot in range(1, old.GetBufferSize()):
            history = get_step_var(vu, old.Nodes, var, slot)
            vu.SetSolutionStepValuesVector(old.Nodes, var, history, 0)
            mapper.Map(var, var)
            mapped = get_step_var(vu, new.Nodes, var, 0)
            vu.SetSolutionStepValuesVector(new.Nodes, var, mapped, slot)
        vu.SetSolutionStepValuesVector(old.Nodes, var, current, 0)
        mapper.Map(var, var)
    base = np.asarray(get_step_var(vu, new.Nodes, K.MESH_DISPLACEMENT, 0)).copy()
    for slot in range(new.GetBufferSize()):
        displacement = np.asarray(get_step_var(vu, new.Nodes, K.MESH_DISPLACEMENT, slot))
        vu.SetSolutionStepValuesVector(new.Nodes, K.MESH_DISPLACEMENT, K.Vector(displacement - base), slot)
