"""Compare Setting 1 and Setting 2 on matching triangular and all-quad domains."""
import argparse
import ctypes as ct
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from Mesh_smoothing.Optimization import smoothing as cpp
from Mesh_smoothing.model.evaluate import (
    MODEL_ROOT, add_test_domain, build_triangular_meshes, evaluate, gmsh_connectivity,
    triangle_quality, write_xlsx,
)

QUAD_CASES = (
    ("Unstructured Square", 0.049, 0),
    ("Circle with Star Hole", 0.065, 1),
    ("Perforated Plate", 0.064, 2),
)
SHEAR_REGIONS = {
    "Unstructured Square": ((0.50, 0.50), 0.42, 0.70),
    "Circle with Star Hole": ((0.69, 0.00), 0.27, 1.40),
    "Perforated Plate": ((1.53, 0.37), 0.33, 1.40),
}
SETTINGS = {
    "Setting 1": (
        ("GNN", "train_setting1/Center_GNN/best.pt"),
        ("MLP_tri", "MLP_tri.pt"),
        ("Edge-CNNS", "train_setting1/Edge_cnns/best.pt"),
    ),
    "Setting 2": (
        ("GNN", "Center_GNN/best.pt"),
        ("Dual MLP", "Dual_MLP/best.pt"),
        ("Edge-CNNS", "Edge_cnns/best.pt"),
    ),
}


def quad_quality(vertices, faces):
    corners = vertices[faces]
    u = np.roll(corners, -1, axis=1) - corners
    v = np.roll(corners, 1, axis=1) - corners
    det = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    norm2 = np.sum(u**2 + v**2, axis=2)
    return np.divide(2 * det, norm2, out=np.full_like(det, -1.0), where=norm2 > 0).min(axis=1)


def quad_metrics(vertices, faces):
    quality = quad_quality(vertices, faces)
    return round(float(quality.min()), 6), round(float(quality.mean()), 6), int(np.count_nonzero(quality <= 0))


def build_quadrilateral_meshes():
    import gmsh

    meshes = {}
    topology = [["Case", "Faces", "Free nodes", *[f"Degree {n}" for n in range(3, 10)],
                 "Non-4 fraction", "Perturbation / mean incident edge"]]
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 5)  # Unstructured Delaunay base mesh.
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)  # Split each base triangle into quads.
        for seed, (name, size, holes) in enumerate(QUAD_CASES, start=42):
            gmsh.model.add(name)
            add_test_domain(gmsh.model.occ, name)
            gmsh.option.setNumber("Mesh.MeshSizeMin", size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            mesh = gmsh.model.mesh
            mesh.generate(2)
            if mesh.getElementTypes(2).tolist() != [3]:
                raise ValueError(f"{name} is not a pure four-node mesh")
            vertices, faces = gmsh_connectivity(mesh, 3, 4)
            if not np.all(quad_quality(vertices, faces) > 0):
                raise ValueError(f"{name} contains invalid reference quadrilaterals")

            sides = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
            edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
            if counts.max() != 2 or len(vertices) - len(edges) + len(faces) != 1 - holes:
                raise ValueError(f"{name} has unexpected mesh topology")
            fixed = np.zeros(len(vertices), dtype=np.uint8)
            fixed[np.unique(edges[counts == 1])] = 1
            free = fixed == 0
            degree = np.bincount(faces.ravel(), minlength=len(vertices))[free]
            if not ({3, 5, 6} <= set(degree) <= set(range(3, 10))):
                raise ValueError(f"{name} lacks the required valences or exceeds model coverage")
            histogram = np.bincount(degree, minlength=10)

            start, end = edges.T
            lengths = np.linalg.norm(vertices[start] - vertices[end], axis=1)
            endpoints = np.concatenate((start, end))
            length_sum = np.bincount(endpoints, weights=np.tile(lengths, 2), minlength=len(vertices))
            spacing = (length_sum / np.bincount(endpoints, minlength=len(vertices)))[free]
            displacement = spacing[:, None] * np.random.default_rng(seed).uniform(-1.0, 1.0, (len(degree), 2))
            trial = vertices.copy()
            amplitude = 0.30
            for _ in range(10):
                trial[free] = vertices[free] + amplitude * displacement
                if np.all(quad_quality(trial, faces) > 0):
                    break
                amplitude *= 0.5
            else:
                raise ValueError(f"{name} could not be perturbed while preserving convex quads")

            meshes[name] = trial, np.ascontiguousarray(faces, dtype=np.int64), fixed
            irregular = float(np.mean(degree != 4))
            topology.append([name, len(faces), len(degree), *histogram[3:10].tolist(), irregular, amplitude])
            print(f"{name}: {len(faces)} quads, {irregular:.1%} non-4, perturbation {amplitude:g}", flush=True)
            gmsh.model.remove()
    finally:
        gmsh.finalize()
    return meshes, topology


def add_local_shear(meshes, quality):
    sheared = {}
    for name, (vertices, faces, fixed) in meshes.items():
        center, radius, strength = SHEAR_REGIONS[name]
        xy = vertices - center
        weight = np.maximum(0.0, 1.0 - np.sum(xy**2, axis=1) / radius**2)**2
        displacement = xy[:, 1] * weight
        free = fixed == 0
        trial = vertices.copy()
        trial[free, 0] += strength * displacement[free]
        if not np.all(quality(trial, faces) > 0):
            raise ValueError(f"{name}: local shear invalidates the input mesh")
        sheared[name] = trial, faces, fixed
    return sheared


def quad_rings(faces, fixed):
    """Return alternating edge neighbors and opposite corners, in CCW order."""
    centers = np.flatnonzero(fixed == 0)
    links = {center: {} for center in centers}
    for a, b, c, d in faces.tolist():
        for center, left, opposite, right in ((a, b, c, d), (b, c, d, a), (c, d, a, b), (d, a, b, c)):
            if not fixed[center]:
                links[center][left] = opposite, right
    indices, offsets = [], [0]
    for center in centers:
        successors = links[center]
        first = current = min(successors)
        for _ in successors:
            opposite, right = successors[current]
            indices.extend((current, opposite))
            current = right
            if current == first:
                break
        if current != first or len(indices) - offsets[-1] != 2 * len(successors):
            raise ValueError(f"Vertex {center} has no single closed quad ring")
        offsets.append(len(indices))
    return centers, np.asarray(offsets, dtype=np.int64), np.asarray(indices, dtype=np.int64)


def smooth_quads(coordinates, faces, fixed, *, method, scheme, quality_threshold, outer, device,
                 precision="fp64", inner=10, weights_path=None):
    if scheme != "jacobi" or quality_threshold != 1.0:
        raise ValueError("The quad benchmark uses all free vertices with Jacobi")
    xyz = np.column_stack((coordinates, np.zeros(len(coordinates))))
    free = np.ascontiguousarray(fixed == 0, dtype=np.uint8)
    stats = cpp.SmoothStats()
    if method == "script":
        model = cpp.prepare_script_model(device, precision, weights_path.resolve())
        _, native = cpp._load_torch_smoothing()
        started = perf_counter()
        centers, offsets, indices = quad_rings(faces, fixed)
        native.run_script_jacobi(model, *(torch.from_numpy(a) for a in (xyz, centers, offsets, indices, faces)), outer)
    else:
        library = cpp._load_library(cpp._DEFAULT_LIB)
        run = library.mesh_smooth_quads
        run.argtypes = library.mesh_smooth.argtypes
        run.restype = library.mesh_smooth.restype
        error = ct.create_string_buffer(4096)
        started = perf_counter()
        status = run(len(xyz), xyz, len(faces), faces, free, cpp.TRADITIONAL_METHODS[method],
                     cpp.SCHEMES[scheme], 0, inner, outer, 1e-10, 50.0, error, len(error))
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
    stats.seconds = perf_counter() - started

    before = quad_quality(coordinates, faces)
    after = quad_quality(xyz[:, :2], faces)
    if not np.all(np.isfinite(after) & (after > 0)) or after.min() < before.min():
        stats.rejected = 1
    else:
        coordinates[:] = xyz[:, :2]
    return coordinates, stats


def evaluate_settings(meshes, checkpoints, repeats, *, quadrilateral):
    rows = []
    labels = [("", "Origin"), ("", "Smart Laplacian"), ("", "PR-CG")]
    labels += [(setting, method) for setting, models in SETTINGS.items() for method, _ in models]
    options = dict(smooth=smooth_quads, metrics=quad_metrics) if quadrilateral else {}
    for name, mesh in meshes.items():
        result = evaluate({name: mesh}, checkpoints, "jacobi", ["mps"], repeats, **options)
        if not rows:
            rows.append(result[0][:2] + ["Setting"] + result[0][2:])
        for (setting, method), row in zip(labels, result[1:], strict=True):
            if row[7] or row[5] <= 0:
                raise ValueError(f"{name}, {setting} {method}: invalid evaluation result {row}")
            rows.append(row[:2] + [setting, method] + row[3:])
        print(f"{'Quad' if quadrilateral else 'Tri'} | {name}: complete", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--local-shear", action="store_true", help="Add the localized shear test deformation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if not torch.backends.mps.is_available():
        parser.error("MPS is required for the six model checkpoints")

    triangles = build_triangular_meshes()
    quads, topology = build_quadrilateral_meshes()
    if args.local_shear:
        triangles = add_local_shear(triangles, triangle_quality)
        quads = add_local_shear(quads, quad_quality)
    with TemporaryDirectory(prefix="rl_amr_tri_quad_checkpoints_") as directory:
        checkpoints = []
        for setting, models in SETTINGS.items():
            for name, relative_path in models:
                source = MODEL_ROOT / relative_path
                snapshot = Path(directory) / setting / name / source.name
                snapshot.parent.mkdir(parents=True)
                checkpoints.append(Path(copy2(source, snapshot)))
        triangles = evaluate_settings(triangles, checkpoints, args.repeats, quadrilateral=False)
        quadrilaterals = evaluate_settings(quads, checkpoints, args.repeats, quadrilateral=True)
    filename = "eval_summary_shear.xlsx" if args.local_shear else "eval_summary.xlsx"
    output = args.output or MODEL_ROOT / "evaluation" / "tri-quad-comparison" / filename
    write_xlsx(output, [("Triangular", triangles), ("Quadrilateral", quadrilaterals), ("Quad valence", topology)])
    print(output)


if __name__ == "__main__":
    main()
