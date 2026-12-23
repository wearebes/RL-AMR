"""Decoupled FSI2 ALE loading-level sweep outputting one figure and one multi-sheet workbook."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from html import escape
import math
import multiprocessing
from pathlib import Path
import threading
from time import perf_counter
import zipfile

import matplotlib.pyplot as plt

from Mesh_smoothing.Simulation.Loading_levels.ale_trial import DEFAULT_WEIGHTS, run_ale_trial
from Mesh_smoothing.Simulation.Loading_levels.beam_motion import compute_beam_trajectory

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = HERE / "results"

STYLE = {
    "structural_similarity": {"label": "Similarity", "color": "#777777", "ls": "-"},
    "structural_similarity+prcg": {"label": "Similarity + PR-CG", "color": "#9b59b6", "ls": ":"},
    "laplacian": {"label": "Laplacian", "color": "#554fb0", "ls": "--"},
    "laplacian+prcg": {"label": "Laplacian + PR-CG", "color": "#d78056", "ls": "-."},
    "laplacian+mlp": {"label": "Laplacian + DualMLP", "color": "#2ca02c", "ls": "-"},
}


def build_method_specs(
    *,
    mlp_device: str = "cpu",
    mlp_scheme: str = "gauss_seidel",
    mlp_precision: str = "fp64",
    weights_path: Path = DEFAULT_WEIGHTS,
) -> dict[str, dict]:
    """Define the core loading-level comparison methods."""
    return {
        "laplacian": {
            "label": "Laplacian",
            "mesh_solver": "laplacian",
            "smoothing": "none",
            "scheme": "none",
            "device": "cpu",
            "precision": "fp64",
            "weights_path": weights_path,
        },
        "laplacian+prcg": {
            "label": "Laplacian + PR-CG",
            "mesh_solver": "laplacian",
            "smoothing": "prcg",
            "scheme": "gauss_seidel",
            "device": "cpu",
            "precision": "fp64",
            "weights_path": weights_path,
        },
        "laplacian+mlp": {
            "label": f"Laplacian + DualMLP ({mlp_scheme}, {mlp_device})",
            "mesh_solver": "laplacian",
            "smoothing": "dual_mlp",
            "scheme": mlp_scheme,
            "device": mlp_device,
            "precision": mlp_precision,
            "weights_path": weights_path,
        },
        "structural_similarity": {
            "label": "Structural Similarity",
            "mesh_solver": "structural_similarity",
            "smoothing": "none",
            "scheme": "none",
            "device": "cpu",
            "precision": "fp64",
            "weights_path": weights_path,
        },
        "structural_similarity+prcg": {
            "label": "Structural Similarity + PR-CG",
            "mesh_solver": "structural_similarity",
            "smoothing": "prcg",
            "scheme": "gauss_seidel",
            "device": "cpu",
            "precision": "fp64",
            "weights_path": weights_path,
        },
    }


def _round_load(val: float) -> float:
    return round(float(val), 4)


def _grid_values(start: float, stop: float, step: float) -> list[float]:
    vals = []
    idx = 0
    while True:
        cur = _round_load(start + idx * step)
        if cur > stop + 1e-9:
            break
        vals.append(cur)
        idx += 1
    return vals


def _run_trial_worker(args: tuple) -> dict:
    traj, spec, cfg = args
    return run_ale_trial(
        traj,
        mesh_solver=spec["mesh_solver"],
        smoothing=spec["smoothing"],
        scheme=spec["scheme"],
        device=spec["device"],
        precision=spec["precision"],
        quality_threshold=cfg["quality_threshold"],
        inner=cfg["inner"],
        outer=cfg["outer"],
        alpha=cfg["alpha"],
        weights_path=spec["weights_path"],
        record_steps=cfg["record_steps"],
    )


def _format_float(val: float | None, fmt: str = ".5f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, fmt)


# ---------------------------------------------------------------------------
# Pure-stdlib multi-sheet .xlsx writer (no openpyxl/pandas dependency)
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
    if value is None:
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
    """Write a clean multi-sheet .xlsx workbook using only the Python stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet_entries = []
    rel_entries = []
    ct_entries = []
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

    styles_rid = f"rId{len(sheets) + 1}"
    rel_entries.append(
        f'<Relationship Id="{styles_rid}" '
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


def _plot_combined_figure(
    out_path: Path,
    method_order: list[str],
    method_summaries: dict[str, dict],
    records: list[dict],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=200)
    ax_bar, ax_j, ax_q = axes

    # Panel (a): l_max bar chart
    labels = [STYLE.get(m, {}).get("label", m) for m in method_order]
    vals = [method_summaries[m]["l_pass_max"] or 0.0 for m in method_order]
    colors = [STYLE.get(m, {}).get("color", "#4c72b0") for m in method_order]
    bars = ax_bar.bar(range(len(method_order)), vals, color=colors, width=0.56)
    for bar, v in zip(bars, vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax_bar.set_xticks(range(len(method_order)))
    ax_bar.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax_bar.set_ylabel(r"$l_{\max}\ (\mathrm{m/s^2})$")
    ax_bar.set_ylim(0.0, max(vals, default=1.0) * 1.18)
    ax_bar.set_title("(a) Max Survivable Loading", fontsize=10)

    # Panels (b) and (c): min J_e and min q_e vs loading l (passed trials)
    for m in method_order:
        sub = sorted((r for r in records if r["method"] == m and r["passed"]), key=lambda r: r["loading"])
        if not sub:
            continue
        xs = [r["loading"] for r in sub]
        j_vals = [r["min_J"] for r in sub]
        q_vals = [r["min_q"] for r in sub]
        st = STYLE.get(m, {"label": m, "color": None, "ls": "-"})
        ax_j.plot(xs, j_vals, label=st["label"], color=st["color"], linestyle=st["ls"], marker="o", markersize=3)
        ax_q.plot(xs, q_vals, label=st["label"], color=st["color"], linestyle=st["ls"], marker="o", markersize=3)

    ax_j.axhline(0.0, color="#aaaaaa", linewidth=0.8, linestyle=":")
    ax_j.set_xlabel(r"$l\ (\mathrm{m/s^2})$")
    ax_j.set_ylabel(r"$\min J_e$")
    ax_j.set_title(r"(b) Worst Signed Area Ratio $\min J_e$", fontsize=10)

    ax_q.set_xlabel(r"$l\ (\mathrm{m/s^2})$")
    ax_q.set_ylabel(r"$\min q_e$")
    ax_q.set_ylim(0.0, 1.0)
    ax_q.set_title(r"(c) Worst Mean-Ratio Quality $\min q_e$", fontsize=10)
    ax_q.legend(fontsize=8, frameon=False, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run decoupled FSI2 loading-level sweep.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "laplacian",
            "laplacian+prcg",
            "laplacian+mlp",
            "structural_similarity",
            "structural_similarity+prcg",
        ],
    )
    parser.add_argument("--l-min", type=float, default=1.0)
    parser.add_argument("--l-max", type=float, default=4.0)
    parser.add_argument("--fine-step", type=float, default=0.05)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--quality-threshold", type=float, default=0.5)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--outer", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=50.0)
    parser.add_argument("--mlp-device", default="cpu", help="cpu or cuda")
    parser.add_argument("--mlp-scheme", choices=("jacobi", "gauss_seidel"), default="gauss_seidel")
    parser.add_argument("--mlp-precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count for CPU trials")
    parser.add_argument("--record-loads", type=float, nargs="*", default=[1.5, 2.0, 3.0])
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    if args.mlp_device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("CUDA unavailable, falling back to CPU for DualMLP.")
            args.mlp_device = "cpu"

    specs = build_method_specs(
        mlp_device=args.mlp_device,
        mlp_scheme=args.mlp_scheme,
        mlp_precision=args.mlp_precision,
        weights_path=args.weights,
    )
    unknown = [m for m in args.methods if m not in specs]
    if unknown:
        raise ValueError(f"Unknown method(s): {unknown}. Available: {list(specs)}")

    cfg = {
        "quality_threshold": args.quality_threshold,
        "inner": args.inner,
        "outer": args.outer,
        "alpha": args.alpha,
    }

    t_start = perf_counter()
    load_grid = _grid_values(args.l_min, args.l_max, args.fine_step)
    record_set = {_round_load(v) for v in args.record_loads}

    traj_lock = threading.Lock()
    rec_lock = threading.Lock()
    traj_cache: dict[float, dict] = {}
    records_by_key: dict[tuple[str, float], dict] = {}
    step_rows: list[list] = [
        ["method", "loading", "step", "time", "tip_uy_mm", "min_J", "min_q", "p05_q", "mean_q", "inverted_count"]
    ]

    # Precompute reference beam trajectories in parallel.
    mp_ctx = multiprocessing.get_context("spawn")
    init_loads = sorted({l for l in record_set if args.l_min <= l <= args.l_max} | {load_grid[0], load_grid[len(load_grid) // 2], load_grid[-1]})
    if args.workers > 1 and len(init_loads) > 1:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(init_loads)),
            mp_context=mp_ctx,
            max_tasks_per_child=1,
        ) as pool:
            for l_val, traj in zip(init_loads, pool.map(compute_beam_trajectory, init_loads, [args.dt] * len(init_loads))):
                traj_cache[_round_load(l_val)] = traj
    else:
        for l_val in init_loads:
            traj_cache[_round_load(l_val)] = compute_beam_trajectory(l_val, dt=args.dt)

    def get_traj(loading: float) -> dict:
        l_key = _round_load(loading)
        with traj_lock:
            cached = traj_cache.get(l_key)
        if cached is not None:
            return cached
        traj = compute_beam_trajectory(l_key, dt=args.dt)
        with traj_lock:
            traj_cache.setdefault(l_key, traj)
            return traj_cache[l_key]

    cpu_pool = (
        ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            mp_context=mp_ctx,
            max_tasks_per_child=1,
        )
        if args.workers > 1
        else None
    )
    gpu_pool = ProcessPoolExecutor(
        max_workers=1,
        mp_context=mp_ctx,
        max_tasks_per_child=1,
    )

    def eval_one(method_name: str, loading: float) -> dict:
        l_key = _round_load(loading)
        with rec_lock:
            existing = records_by_key.get((method_name, l_key))
        if existing is not None:
            return existing

        spec = specs[method_name]
        run_cfg = {**cfg, "record_steps": l_key in record_set}
        task = (get_traj(l_key), spec, run_cfg)
        if spec["device"].startswith("cuda"):
            res = gpu_pool.submit(_run_trial_worker, task).result()
        elif cpu_pool is not None:
            res = cpu_pool.submit(_run_trial_worker, task).result()
        else:
            res = gpu_pool.submit(_run_trial_worker, task).result()

        res["method"] = method_name
        history = res.pop("step_history", [])
        with rec_lock:
            records_by_key[(method_name, l_key)] = res
            for h in history:
                step_rows.append(
                    [
                        method_name,
                        l_key,
                        h["step"],
                        h["time"],
                        h["tip_uy_mm"],
                        h["min_J"],
                        h["min_q"],
                        h["p05_q"],
                        h["mean_q"],
                        h["inverted_count"],
                    ]
                )
        print(
            f"[{method_name}] l={l_key:.2f} -> {res['status']} "
            f"(min_J={_format_float(res['min_J'], '.5f')}, "
            f"min_q={_format_float(res['min_q'], '.5f')}, "
            f"smooth={res['smoothing_seconds']:.2f}s)",
            flush=True,
        )
        return res

    def sweep_method(method_name: str) -> None:
        # Binary search on load_grid assuming monotonicity, then verify neighbors and reference loads.
        lo = 0
        hi = len(load_grid) - 1
        r_lo = eval_one(method_name, load_grid[lo])
        if not r_lo["passed"]:
            return
        r_hi = eval_one(method_name, load_grid[hi])
        if r_hi["passed"]:
            best_idx = hi
        else:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if eval_one(method_name, load_grid[mid])["passed"]:
                    lo = mid
                else:
                    hi = mid
            best_idx = lo

        # Evaluate reference loads <= l_max (plus one or two intermediate points for smooth curves).
        extra_loads = sorted(
            {l for l in record_set if args.l_min <= l <= load_grid[best_idx]}
            | {load_grid[best_idx]}
        )
        for l_val in extra_loads:
            eval_one(method_name, l_val)

    try:
        cpu_methods = [m for m in args.methods if not specs[m]["device"].startswith("cuda")]
        gpu_methods = [m for m in args.methods if specs[m]["device"].startswith("cuda")]

        if cpu_methods:
            with ThreadPoolExecutor(max_workers=len(cpu_methods)) as coord_pool:
                list(coord_pool.map(sweep_method, cpu_methods))
        for m in gpu_methods:
            sweep_method(m)
    finally:
        if cpu_pool is not None:
            cpu_pool.shutdown()
        gpu_pool.shutdown()

    # Build summaries and sheets
    method_summaries: dict[str, dict] = {}
    summary_rows: list[list] = [
        [
            "method",
            "mesh_solver",
            "smoothing",
            "scheme",
            "device",
            "precision",
            "l_max",
            "l_fail_next",
            "peak_tip_uy_mm",
            "min_J_at_lmax",
            "min_q_at_lmax",
            "smooth_seconds_at_lmax",
            "fail_status",
            "fail_time",
            "fail_elem_id",
        ]
    ]

    for method_name in args.methods:
        m_recs = sorted(
            (r for (m, _), r in records_by_key.items() if m == method_name),
            key=lambda r: r["loading"],
        )
        passed_recs = [r for r in m_recs if r["passed"]]
        failed_recs = [r for r in m_recs if not r["passed"]]
        best_pass = passed_recs[-1] if passed_recs else None
        next_fail = next(
            (r for r in failed_recs if best_pass is None or r["loading"] > best_pass["loading"]),
            None,
        )
        spec = specs[method_name]
        ms = {
            "mesh_solver": spec["mesh_solver"],
            "smoothing": spec["smoothing"],
            "scheme": spec["scheme"],
            "device": spec["device"],
            "precision": spec["precision"],
            "l_pass_max": best_pass["loading"] if best_pass else None,
            "l_fail_next": next_fail["loading"] if next_fail else None,
            "pass_peak_tip_uy_mm": best_pass["peak_tip_uy_mm"] if best_pass else None,
            "pass_min_J": best_pass["min_J"] if best_pass else None,
            "pass_min_q": best_pass["min_q"] if best_pass else None,
            "pass_smooth_seconds": best_pass["smoothing_seconds"] if best_pass else None,
            "fail_status": next_fail["status"] if next_fail else None,
            "fail_time": next_fail["fail_time"] if next_fail else None,
            "fail_elem_id": next_fail["fail_elem_id"] if next_fail else None,
        }
        method_summaries[method_name] = ms
        summary_rows.append(
            [
                method_name,
                ms["mesh_solver"],
                ms["smoothing"],
                ms["scheme"],
                ms["device"],
                ms["precision"],
                ms["l_pass_max"],
                ms["l_fail_next"],
                ms["pass_peak_tip_uy_mm"],
                ms["pass_min_J"],
                ms["pass_min_q"],
                ms["pass_smooth_seconds"],
                ms["fail_status"],
                ms["fail_time"],
                ms["fail_elem_id"],
            ]
        )

    trial_fields = [
        "method",
        "loading",
        "dt",
        "mesh_solver",
        "smoothing",
        "scheme",
        "device",
        "precision",
        "passed",
        "status",
        "steps_completed",
        "total_steps",
        "peak_tip_uy_mm",
        "min_J",
        "min_q",
        "p05_q",
        "mean_q",
        "fail_time",
        "fail_elem_id",
        "smoothing_calls",
        "moved_vertices",
        "rejected_calls",
        "smoothing_seconds",
        "total_seconds",
    ]
    all_records = sorted(records_by_key.values(), key=lambda r: (r["method"], r["loading"]))
    trial_rows: list[list] = [trial_fields] + [[rec.get(k) for k in trial_fields] for rec in all_records]

    xlsx_path = args.out / "loading_levels.xlsx"
    png_path = args.out / "loading_levels.png"
    write_xlsx(
        xlsx_path,
        [
            ("Summary", summary_rows),
            ("All_Trials", trial_rows),
            ("Step_History", step_rows),
        ],
    )
    _plot_combined_figure(png_path, args.methods, method_summaries, all_records)

    elapsed = perf_counter() - t_start
    print(f"Done in {elapsed:.1f}s.")
    print(f"Workbook: {xlsx_path}")
    print(f"Figure:   {png_path}")


if __name__ == "__main__":
    main()
