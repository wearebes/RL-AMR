"""Benchmark Gauss-Seidel and Jacobi smoothing on unstructured triangular meshes."""
import argparse
from html import escape
import math
from pathlib import Path
from statistics import median
import sys
import zipfile

import numpy as np
from scipy.spatial import Delaunay
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Mesh_smoothing.Optimization import smoothing as cpp_smoothing

MODEL_ROOT = Path(__file__).resolve().parents[1] / "Dataset" / "model"
SWEEPS = 10
SCHEMES = [("Gauss-Seidel", "gauss_seidel"), ("Jacobi", "jacobi")]


def _col_letter(col_idx: int) -> str:
    chars = []
    n = col_idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(65 + rem))
    return "".join(reversed(chars))


def _cell_xml(row_idx: int, col_idx: int, value) -> str:
    ref = f"{_col_letter(col_idx)}{row_idx}"
    if value is None or value == "":
        return f'<c r="{ref}" t="inlineStr"><is><t></t></is></c>'
    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"><v>{1 if value else 0}</v></c>'
    if isinstance(value, int):
        return f'<c r="{ref}"><v>{value}</v></c>'
    if isinstance(value, float):
        if math.isfinite(value):
            return f'<c r="{ref}"><v>{value!r}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>NaN</t></is></c>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>'


def _sheet_xml(rows: list[list]) -> str:
    row_xml = []
    for r_idx, row in enumerate(rows, start=1):
        cells = "".join(_cell_xml(r_idx, c_idx, val) for c_idx, val in enumerate(row, start=1))
        row_xml.append(f'<row r="{r_idx}">{cells}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml)}</sheetData>'
        "</worksheet>"
    )


def write_xlsx(path: Path, sheets: list[tuple[str, list[list]]]) -> None:
    """Write a multi-sheet .xlsx workbook using only the Python stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet_entries, rel_entries, ct_entries = [], [], []
    for idx, (name, _) in enumerate(sheets, start=1):
        safe_name = escape(name[:31])
        sheet_entries.append(f'<sheet name="{safe_name}" sheetId="{idx}" r:id="rId{idx}"/>')
        rel_entries.append(
            f'<Relationship Id="rId{idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
        ct_entries.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    rel_entries.append(
        f'<Relationship Id="rId{len(sheets) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f'{"".join(ct_entries)}</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(sheet_entries)}</sheets>'
        "</workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(rel_entries)}</Relationships>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        "</styleSheet>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles)
        for idx, (_, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", _sheet_xml(rows))


def triangle_quality(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    length2 = np.sum(u ** 2 + v ** 2 + (u - v) ** 2, axis=1)
    return 2.0 * np.sqrt(3.0) * det / length2


def mesh_data(vertices, faces, *, perturb_seed=None):
    flipped = triangle_quality(vertices, faces) < 0
    faces[flipped] = faces[flipped][:, [0, 2, 1]]

    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed = np.zeros(len(vertices), dtype=np.uint8)
    fixed[np.unique(edges[counts == 1])] = 1
    if perturb_seed is not None:
        # Keep the reference orientation and boundary when perturbing interior nodes.
        free = fixed == 0
        start, end = edges.T
        lengths = np.linalg.norm(vertices[start] - vertices[end], axis=1)
        endpoints = np.concatenate((start, end))
        length_sum = np.bincount(endpoints, weights=np.tile(lengths, 2), minlength=len(vertices))
        degree = np.bincount(endpoints, minlength=len(vertices))
        spacing = length_sum[free] / degree[free]
        noise = np.random.default_rng(perturb_seed).uniform(-0.30, 0.30, (len(spacing), 2))
        vertices[free] += spacing[:, None] * noise
    if not np.all(triangle_quality(vertices, faces) > 0):
        raise ValueError("Evaluation input must have positive quality in every triangle")
    return np.ascontiguousarray(vertices), np.ascontiguousarray(faces, dtype=np.int64), fixed


def add_test_domain(occ, name):
    if name == "Unstructured Square":
        occ.addRectangle(0, 0, 0, 1, 1)
    else:
        if name == "Circle with Star Hole":
            outer = occ.addDisk(0, 0, 0, 1, 1)
            theta = np.pi / 2 + np.arange(10) * np.pi / 5
            radii = np.where(np.arange(10) % 2 == 0, 0.45, 0.22)
            star = radii[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
            corners = [occ.addPoint(x, y, 0) for x, y in star]
            lines = [occ.addLine(corners[i - 1], corner) for i, corner in enumerate(corners)]
            holes = [occ.addPlaneSurface([occ.addCurveLoop(lines)])]
        else:
            outer = occ.addRectangle(0, 0, 0, 2, 2)
            circle = occ.addDisk(0.70, 0.70, 0, 0.48, 0.48)
            ellipse = occ.addDisk(1.40, 1.40, 0, 0.62, 0.25)
            occ.rotate([(2, ellipse)], 1.40, 1.40, 0, 0, 0, 1, -np.pi / 4)
            holes = [circle, ellipse]
        occ.cut([(2, outer)], [(2, hole) for hole in holes])
    occ.synchronize()


def gmsh_connectivity(mesh, element_type, width):
    tags, coords, _ = mesh.getNodes()
    cells = mesh.getElementsByType(element_type)[1].reshape(-1, width)
    used = np.unique(cells)
    order = np.argsort(tags)
    vertices = coords.reshape(-1, 3)[order[np.searchsorted(tags[order], used)], :2]
    return vertices, np.searchsorted(used, cells)


def build_triangular_meshes():
    import gmsh

    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    steps = np.arange(46)[:, None] / 46
    boundary = np.vstack([
        start + steps * (end - start)
        for start, end in zip(corners, np.roll(corners, -1, axis=0))
    ])
    interior = np.random.default_rng(42).uniform(0, 1, (3000, 2))
    square = np.vstack((boundary, interior))
    meshes = {"Unstructured Square": mesh_data(square, Delaunay(square).simplices)}

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.025)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.025)
        for name, seed in (("Circle with Star Hole", 43), ("Perforated Plate", 44)):
            gmsh.model.add(name)
            add_test_domain(gmsh.model.occ, name)
            mesh = gmsh.model.mesh
            mesh.generate(2)
            vertices, faces = gmsh_connectivity(mesh, 2, 3)
            meshes[name] = mesh_data(vertices, faces, perturb_seed=seed)
            gmsh.model.remove()
    finally:
        gmsh.finalize()
    return meshes


def quality_metrics(vertices, faces):
    quality = triangle_quality(vertices, faces)
    return round(float(quality.min()), 6), round(float(quality.mean()), 6), int(np.count_nonzero(quality <= 0))


def evaluate(meshes, checkpoints, scheme, devices, repeats, *,
             smooth=cpp_smoothing.smooth, metrics=quality_metrics):
    methods = [
        ("Smart Laplacian", "cpu", dict(method="smart_laplacian", inner=1)),
        ("PR-CG", "cpu", dict(method="prcg")),
        *[
            (path.parent.name if path.stem == "best" else path.stem, device,
             dict(method="script", precision="fp32", weights_path=path))
            for path in checkpoints
            for device in devices
        ],
    ]
    rows = [[
        "Case", "Free nodes", "Method", "Device", "q min", "q mean", "Inverted",
        "Final commit rejected", "Median time (s)", f"s / free node ({SWEEPS} sweeps)", "Speedup vs PR-CG",
    ]]
    for name, (original, faces, fixed) in meshes.items():
        n_free = int(np.count_nonzero(fixed == 0))
        rows.append([name, n_free, "Original", None, *metrics(original, faces), None, None, None, None])
        results = []
        for label, device, options in methods:
            samples = []
            for run in range(repeats + 1):
                coords = original.copy()
                _, stats = smooth(
                    coords, faces, fixed,
                    scheme=scheme, quality_threshold=1.0, outer=SWEEPS, device=device, **options,
                )
                if run:
                    samples.append((stats.seconds, stats.rejected, coords))
            seconds = median(t for t, _, _ in samples)
            _, rejected, coords = min(samples, key=lambda sample: abs(sample[0] - seconds))
            results.append((label, device, metrics(coords, faces), rejected, seconds))

        baseline = next(
            (seconds for label, _, _, rejected, seconds in results if label == "PR-CG" and not rejected), None,
        )
        for label, device, metrics, rejected, seconds in results:
            speedup = baseline / seconds if baseline and seconds and not rejected else None
            rows.append([name, n_free, label, device.upper(), *metrics, rejected, seconds, seconds / n_free, speedup])
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate triangular mesh smoothing and write eval_summary.xlsx.")
    parser.add_argument("--checkpoints", type=Path, nargs="*")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=MODEL_ROOT / "evaluation" / "gmsh-perturbed")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    checkpoints = args.checkpoints
    if checkpoints is None:
        checkpoints = [p for p in sorted(MODEL_ROOT.glob("*.pt")) if "quad" not in p.stem.lower()]
        checkpoints += sorted(MODEL_ROOT.glob("*/best.pt"))

    jacobi_devices = ["cpu"]
    if torch.cuda.is_available():
        jacobi_devices.append("cuda")
    elif torch.backends.mps.is_available():
        jacobi_devices.append("mps")

    meshes = build_triangular_meshes()
    sheets = []
    torch_threads = torch.get_num_threads()
    for name, scheme in SCHEMES:
        sequential = scheme == "gauss_seidel"
        devices = ["cpu"] if sequential else jacobi_devices
        torch.set_num_threads(1 if sequential else torch_threads)
        sheets.append((name, evaluate(meshes, checkpoints, scheme, devices, args.repeats)))

    path = args.output / "eval_summary.xlsx"
    write_xlsx(path, sheets)
    print(path)


if __name__ == "__main__":
    main()
