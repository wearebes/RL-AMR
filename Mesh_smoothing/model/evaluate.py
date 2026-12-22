"""Standalone 2D triangular mesh smoothing benchmark using Mesh_smoothing/Optimization/smoothing.py.

Calls the unified C++ smoothing entry point (Mesquite & LibTorch) for both
Gauss-Seidel and Jacobi schemes on large multi-thousand-node unstructured meshes,
writing a two-sheet Excel workbook (eval_summary.xlsx) and comparison figures.
"""
import argparse
from hashlib import sha256
from html import escape
import math
from pathlib import Path
import platform
from statistics import median
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
import numpy as np
from scipy.spatial import Delaunay
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Mesh_smoothing.Optimization import smoothing as cpp_smoothing

DEFAULT_MODEL_ROOT = Path(__file__).resolve().parent / "../Dataset/model"
SCHEMES = [("Gauss-Seidel", "gauss_seidel"), ("Jacobi", "jacobi")]


# ---------------------------------------------------------------------------
# Pure-stdlib multi-sheet .xlsx writer (reused from Loading_levels/run_lmax.py)
# ---------------------------------------------------------------------------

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


def discover_checkpoints(model_root: Path) -> list[tuple[str, Path]]:
    top = [p for p in sorted(model_root.glob("*.pt")) if "quad" not in p.stem.lower()]
    nested = sorted(model_root.glob("*/best.pt"))
    return [(p.parent.name if p.stem == "best" else p.stem, p) for p in (*top, *nested)]


def sample_polygon(corners, spacing: float) -> np.ndarray:
    corners = np.asarray(corners, dtype=float)
    edges = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        n = int(np.ceil(np.linalg.norm(end - start) / spacing))
        edges.append(start + np.arange(n)[:, None] / n * (end - start))
    return np.vstack(edges)


def ellipse_boundary(center, axes, angle: float, spacing: float) -> np.ndarray:
    n = int(np.ceil(2 * np.pi * max(axes) / spacing))
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    points = np.column_stack((np.cos(theta), np.sin(theta))) * axes
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]]) + center


def build_test_mesh(outer, holes, n_interior: int, seed: int) -> dict:
    loops = [outer, *holes]
    paths = [PolygonPath(loop) for loop in loops]

    def inside(points):
        mask = paths[0].contains_points(points)
        for path in paths[1:]:
            mask &= ~path.contains_points(points)
        return mask

    rng = np.random.default_rng(seed)
    lower, upper = outer.min(axis=0), outer.max(axis=0)
    interior = np.empty((0, 2))
    while len(interior) < n_interior:
        candidates = rng.uniform(lower, upper, size=(2 * n_interior, 2))
        interior = np.vstack((interior, candidates[inside(candidates)]))
    interior = interior[:n_interior]

    for _ in range(12):
        V = np.vstack([*loops, interior])
        F = Delaunay(V).simplices
        edge_set = set(map(tuple, np.sort(F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)))
        missing = []
        offset = 0
        for loop in loops:
            ids = np.arange(offset, offset + len(loop))
            segments = [tuple(sorted((i, j))) for i, j in zip(ids, np.roll(ids, -1))]
            missing.append(np.array([edge not in edge_set for edge in segments]))
            offset += len(loop)
        if not any(mask.any() for mask in missing):
            break
        loops = [
            np.asarray([
                pt
                for start, end, split in zip(loop, np.roll(loop, -1, axis=0), mask)
                for pt in ([start, (start + end) / 2] if split else [start])
            ])
            for loop, mask in zip(loops, missing)
        ]

    F = F[inside(V[F].mean(axis=1))].copy()
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    flipped = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    F[flipped] = F[flipped][:, [0, 2, 1]]

    edges = F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed = np.zeros(len(V), dtype=np.uint8)
    fixed[np.unique(edges[counts == 1])] = 1
    return {
        "V": np.ascontiguousarray(V, dtype=np.float64),
        "F": np.ascontiguousarray(F, dtype=np.int64),
        "fixed": fixed,
        "n_free": int(np.count_nonzero(fixed == 0)),
    }


def build_triangular_meshes(seed: int = 42) -> dict:
    # Multi-thousand interior node benchmarks with boundary spacing matched to interior density.
    square = sample_polygon([[0, 0], [1, 0], [1, 1], [0, 1]], 0.022)

    theta = np.pi / 2 + np.arange(10) * np.pi / 5
    radii = np.where(np.arange(10) % 2 == 0, 0.45, 0.22)
    star = sample_polygon(radii[:, None] * np.column_stack((np.cos(theta), np.sin(theta))), 0.028)
    circle = ellipse_boundary((0, 0), (1, 1), 0, 0.028)

    plate = sample_polygon([[0, 0], [2, 0], [2, 2], [0, 2]], 0.028)
    holes = [
        ellipse_boundary((0.70, 0.70), (0.48, 0.48), 0, 0.028),
        ellipse_boundary((1.40, 1.40), (0.62, 0.25), -np.pi / 4, 0.028),
    ]
    return {
        "Unstructured Square": build_test_mesh(square, [], 3000, seed),
        "Circle with Star Hole": build_test_mesh(circle, [star], 5000, seed + 1),
        "Perforated Plate": build_test_mesh(plate, holes, 5000, seed + 2),
    }


def evaluate_scheme(
    meshes: dict,
    checkpoints: list[tuple[str, Path]],
    *,
    scheme: str,
    nn_devices: list[str],
    nn_precision: str,
    sweeps: int = 10,
    prcg_inner: int = 10,
    warmups: int = 1,
    repeats: int = 5,
    num_threads: int = 0,
):
    results = {}
    method_specs = [
        ("Smart Laplacian", "cpu", "fp64", dict(method="smart_laplacian", inner=1)),
        ("PR-CG", "cpu", "fp64", dict(method="prcg", inner=prcg_inner)),
        *[
            (label, device, nn_precision, dict(method="script", weights_path=path))
            for label, path in checkpoints
            for device in nn_devices
        ],
    ]
    for case_name, mesh in meshes.items():
        original, faces, fixed = mesh["V"], mesh["F"], mesh["fixed"]

        def metrics(vertices):
            q = triangle_quality(vertices, faces)
            return dict(q_min=float(q.min()), q_mean=float(q.mean()), inverted=int(np.count_nonzero(q <= 0)))

        case_results = {("Original", ""): dict(V=original, metrics=metrics(original))}
        for label, device, precision, opts in method_specs:
            samples = []
            for run in range(warmups + repeats):
                coords = original.copy()
                _, stats = cpp_smoothing.smooth(
                    coords, faces, fixed,
                    scheme=scheme,
                    quality_threshold=1.0,
                    outer=sweeps,
                    num_threads=num_threads,
                    device=device,
                    precision=precision,
                    **opts,
                )
                if run >= warmups:
                    samples.append((stats.seconds, coords, stats.rejected))

            times = [sample[0] for sample in samples]
            seconds = median(times)
            _, coords, rejected = min(samples, key=lambda sample: abs(sample[0] - seconds))
            case_results[label, device] = dict(
                V=coords, metrics=metrics(coords), precision=precision,
                seconds=seconds, rejected=rejected, times=times,
            )
            print(
                f"[{scheme}] {case_name} | {label} {device.upper()} | median {seconds:.4f} s "
                f"({min(times):.4f}–{max(times):.4f} s) | rejected {rejected}",
                flush=True,
            )
        results[case_name] = case_results
    return results


def summarize_results(meshes: dict, results: dict, sweeps: int) -> list[list]:
    headers = [
        "Case", "Free nodes", "Method", "Device", "Precision", "q min", "q mean", "Inverted", "Rejected",
        "Median time (s)", "s / planned node update", "Speedup vs PR-CG", "Timed samples (s)",
    ]
    sheet_rows: list[list] = [headers]
    for case_name, case_results in results.items():
        n_free = meshes[case_name]["n_free"]
        updates = sweeps * n_free
        baseline = case_results["PR-CG", "cpu"]["seconds"]
        for (method, device), res in case_results.items():
            m = res["metrics"]
            t = res.get("seconds")
            sheet_rows.append([
                case_name,
                n_free,
                method,
                device.upper(),
                res.get("precision", "").upper(),
                round(m["q_min"], 6),
                round(m["q_mean"], 6),
                m["inverted"],
                res.get("rejected"),
                t,
                t / updates if t else None,
                baseline / t if t else None,
                ", ".join(f"{sample:.9f}" for sample in res.get("times", [])),
            ])
    return sheet_rows


def save_mesh_figure(meshes: dict, results: dict, save_path: Path, title: str):
    cmap = plt.get_cmap("RdYlBu").copy()
    cmap.set_under("#B218B2")
    methods = list(next(iter(results.values())))
    fig, axes = plt.subplots(
        len(meshes), len(methods),
        figsize=(3 * len(methods), 3 * len(meshes)),
        constrained_layout=True, squeeze=False,
    )
    image = None
    for row, (case_name, mesh) in enumerate(meshes.items()):
        for col, (method, device) in enumerate(methods):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(f"{method}\n{device.upper()}" if device else method)
            if col == 0:
                ax.set_ylabel(f"{case_name}\n({mesh['n_free']} free)")
            ax.set_xticks([])
            ax.set_yticks([])
            result = results[case_name][method, device]
            V, F = result["V"], mesh["F"]
            q = triangle_quality(V, F)
            image = ax.tripcolor(
                V[:, 0], V[:, 1], F, facecolors=q, cmap=cmap,
                vmin=0, vmax=1, edgecolors="none",
            )
            ax.set_aspect("equal")
            caption = f"q min {result['metrics']['q_min']:.4f}"
            if "seconds" in result:
                caption += f"  ·  {result['seconds']:.3f} s"
            ax.set_xlabel(caption)
    fig.suptitle(title, fontsize=13)
    fig.colorbar(image, ax=axes, ticks=np.linspace(0, 1, 6), extend="min", label="Mean-ratio quality q", shrink=0.75)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def default_jacobi_devices(precision: str) -> list[str]:
    if torch.cuda.is_available():
        return ["cpu", "cuda"]
    if precision == "fp32" and torch.backends.mps.is_available():
        return ["cpu", "mps"]
    return ["cpu"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate 2D triangular mesh smoothing via unified C++ smoothing.py.")
    parser.add_argument("--checkpoints", type=Path, nargs="*", default=None)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--sweeps", type=int, default=10)
    parser.add_argument("--prcg-inner", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--jacobi-device", choices=("auto", "cpu", "mps", "cuda"), nargs="+", default=["auto"])
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_ROOT / "evaluation")
    args = parser.parse_args()
    if min(args.sweeps, args.prcg_inner, args.warmups, args.repeats) < 1 or args.threads < 0:
        parser.error("sweeps, prcg-inner, warmups and repeats must be positive, and threads must be non-negative")
    jacobi_devices = list(dict.fromkeys(args.jacobi_device))
    if jacobi_devices == ["auto"]:
        jacobi_devices = default_jacobi_devices(args.precision)
    elif "auto" in jacobi_devices:
        parser.error("auto must be the only Jacobi device when specified")
    if "mps" in jacobi_devices and (args.precision != "fp32" or not torch.backends.mps.is_available()):
        parser.error("MPS requires an available MPS device and FP32")
    if "cuda" in jacobi_devices and not torch.cuda.is_available():
        parser.error("CUDA requires an available CUDA device")

    checkpoints = (
        [(p.parent.name if p.stem == "best" else p.stem, p) for p in args.checkpoints]
        if args.checkpoints is not None
        else discover_checkpoints(args.model_root)
    )
    print("Methods:", ["Original", "Smart Laplacian", "PR-CG", *(label for label, _ in checkpoints)])
    print(f"NN precision: {args.precision} | Jacobi devices: {jacobi_devices}")

    if args.threads:
        torch.set_num_threads(args.threads)
    settings = [
        [],
        ["Benchmark settings", "Value"],
        ["Mesh seed", args.seed],
        ["Outer sweeps", args.sweeps],
        ["PR-CG inner iteration cap per patch per sweep", args.prcg_inner],
        ["Warmups per mesh, method and device", args.warmups],
        ["Timed runs per mesh, method and device", args.repeats],
        ["Torch intra-op / Mesquite Jacobi threads", f"{torch.get_num_threads()} / {args.threads or 'OpenMP default'}"],
        ["Timing scope", "MeshOperations solver phase (includes NN ring extraction and device transfers)"],
        ["Speedup baseline", "CPU FP64 Mesquite PR-CG for the same mesh and sweep scheme"],
        ["Environment", f"{platform.platform()} / PyTorch {torch.__version__}"],
        [],
        ["Model", "Checkpoint", "SHA-256"],
        *[[label, str(path.resolve()), sha256(path.read_bytes()).hexdigest()] for label, path in checkpoints],
    ]

    args.output.mkdir(parents=True, exist_ok=True)
    meshes = build_triangular_meshes(args.seed)
    workbook_sheets: list[tuple[str, list[list]]] = []

    for sheet_name, scheme in SCHEMES:
        nn_devices = ["cpu"] if scheme == "gauss_seidel" else jacobi_devices
        results = evaluate_scheme(
            meshes,
            checkpoints,
            scheme=scheme,
            nn_devices=nn_devices,
            nn_precision=args.precision,
            sweeps=args.sweeps,
            prcg_inner=args.prcg_inner,
            warmups=args.warmups,
            repeats=args.repeats,
            num_threads=args.threads,
        )
        sheet_rows = summarize_results(meshes, results, args.sweeps)
        workbook_sheets.append((sheet_name, sheet_rows + settings))
        save_mesh_figure(
            meshes,
            results,
            args.output / f"eval_{scheme}.png",
            title=(f"{sheet_name} | {args.sweeps} sweeps | Median of {args.repeats} timed runs "
                   f"after {args.warmups} warmup(s) | Neural models in {args.precision.upper()}"),
        )

    xlsx_path = args.output / "eval_summary.xlsx"
    write_xlsx(xlsx_path, workbook_sheets)
    print(f"\nSaved two-sheet workbook to {xlsx_path}")


if __name__ == "__main__":
    main()
