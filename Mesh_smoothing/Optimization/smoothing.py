"""Unified mesh smoothing entry point for traditional (CPU FP64) and model (CPU/CUDA, FP32/FP64) methods."""
import ctypes as ct
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np

_OPT_DIR = Path(__file__).resolve().parent
_DEFAULT_LIB = _OPT_DIR / "build" / "libmesh_smoothing.so"
_TWO_SQRT3 = 2.0 * math.sqrt(3.0)
_EXPECTED_ABI = 2

TRADITIONAL_METHODS = {"prcg": 0, "smart_laplacian": 1}
MODEL_METHODS = {"dual_mlp", "vasonet", "mlp"}
ALL_METHODS = tuple(TRADITIONAL_METHODS) + tuple(MODEL_METHODS)
SCHEMES = {"gauss_seidel": 0, "jacobi": 1}

_LIB_CACHE = {}


@dataclass
class SmoothStats:
    selected: int = 0
    eligible: int = 0
    moved: int = 0
    seconds: float = 0.0
    rejected: int = 0


def _load_library(library_path=None):
    path = Path(library_path) if library_path is not None else _DEFAULT_LIB
    if not path.exists():
        for ext in (".so", ".dylib", ".dll"):
            alt = path.with_suffix(ext)
            if alt.exists():
                path = alt
                break

    key = str(path.resolve())
    lib = _LIB_CACHE.get(key)
    if lib is not None:
        return lib

    lib = ct.CDLL(key)
    lib.mesh_smoothing_abi_version.argtypes = []
    lib.mesh_smoothing_abi_version.restype = ct.c_int32
    if int(lib.mesh_smoothing_abi_version()) != _EXPECTED_ABI:
        raise RuntimeError(f"Incompatible libmesh_smoothing ABI (expected {_EXPECTED_ABI}). Please rebuild.")

    lib.mesh_smoothing_has_openmp.argtypes = []
    lib.mesh_smoothing_has_openmp.restype = ct.c_int32

    arr = np.ctypeslib.ndpointer
    lib.mesh_select_candidates.argtypes = [
        ct.c_int64, arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
        ct.c_double, ct.c_int64,
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
        arr(np.int64, ndim=1, flags="C_CONTIGUOUS"),
    ]
    lib.mesh_select_candidates.restype = ct.c_int64

    lib.mesh_check_positive.argtypes = [
        ct.c_int64,
        arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
    ]
    lib.mesh_check_positive.restype = ct.c_int32

    lib.mesh_smooth.argtypes = [
        ct.c_int64, arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
        ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32,
        ct.c_double, ct.c_double,
        ct.POINTER(ct.c_char), ct.c_uint64,
    ]
    lib.mesh_smooth.restype = ct.c_int
    _LIB_CACHE[key] = lib
    return lib


def try_load_library(library_path=None):
    try:
        return _load_library(library_path)
    except (FileNotFoundError, OSError, RuntimeError):
        return None


def prepare_backend(
    method: str,
    scheme: str,
    device: str,
    precision: str,
    *,
    weights_path: str | Path | None = None,
    library_path: str | Path | None = None,
):
    m, s, d, p = method.lower(), scheme.lower(), device.lower(), precision.lower()
    if m in TRADITIONAL_METHODS:
        if d != "cpu" or p != "fp64":
            raise ValueError(f"Traditional method '{m}' requires device='cpu', precision='fp64'")
        lib = _load_library(library_path)
        if s == "jacobi" and not bool(lib.mesh_smoothing_has_openmp()):
            raise RuntimeError("Traditional Jacobi requires libmesh_smoothing built with OpenMP")
        return lib

    if d.startswith("cuda") and s != "jacobi":
        raise ValueError("CUDA model execution only supports scheme='jacobi'")
    if not weights_path:
        raise ValueError(f"Model method '{m}' requires weights_path")

    from model_smoothing import prepare_model

    return prepare_model(m, d, p, weights_path)


def _tri_det_and_quality(coords3: np.ndarray, tris: np.ndarray):
    p0 = coords3[tris[:, 0], :2]
    p1 = coords3[tris[:, 1], :2]
    p2 = coords3[tris[:, 2], :2]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    det = e01[:, 0] * (p2[:, 1] - p0[:, 1]) - e01[:, 1] * (p2[:, 0] - p0[:, 0])
    denom = np.sum(e01 * e01 + e12 * e12 + e20 * e20, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(denom > 0.0, _TWO_SQRT3 * det / denom, 0.0)
    ok = np.isfinite(det) & np.isfinite(denom) & (denom > 0.0) & np.isfinite(q)
    return det, q, ok


def _smooth_prepared(
    coordinates: np.ndarray,
    tris: np.ndarray,
    fixed_u8: np.ndarray,
    m: str,
    s: str,
    p: str,
    backend,
    *,
    scan_lib=None,
    is_free_buf: np.ndarray | None = None,
    selected_buf: np.ndarray | None = None,
    ring_topology=None,
    num_threads: int = 0,
    quality_threshold: float = 0.5,
    budget: int = 0,
    inner: int = 10,
    outer: int = 10,
    delta: float = 1e-10,
    alpha: float = 50.0,
) -> tuple[np.ndarray, SmoothStats]:
    """Fast hot path: scan once -> smooth -> check inversion once."""
    stats = SmoothStats()
    nv = len(coordinates)
    ne = len(tris)
    if nv == 0 or ne == 0:
        return coordinates, stats

    if is_free_buf is None:
        is_free_buf = np.empty(nv, dtype=np.uint8)
    if selected_buf is None:
        selected_buf = np.empty(nv, dtype=np.int64)

    # 1. Single quality scan to select candidate vertices
    if scan_lib is not None:
        n_sel = int(
            scan_lib.mesh_select_candidates(
                nv, coordinates, ne, tris, fixed_u8,
                float(quality_threshold), int(budget),
                is_free_buf, selected_buf,
            )
        )
        stats.selected = n_sel
        if n_sel == 0:
            return coordinates, stats
        free_candidates = selected_buf[:n_sel]
    else:
        det, q, ok = _tri_det_and_quality(coordinates, tris)
        positive = ok & (det > 0.0)
        bad_tri = np.ones(ne, dtype=bool) if quality_threshold >= 1.0 else (~positive | (q < quality_threshold))
        candidate = np.zeros(nv, dtype=bool)
        candidate[tris[bad_tri].ravel()] = True
        free_candidates = np.flatnonzero(candidate & (fixed_u8 == 0))
        if budget > 0:
            free_candidates = free_candidates[: int(budget)]
        stats.selected = int(free_candidates.size)
        if stats.selected == 0:
            return coordinates, stats
        is_free_buf.fill(0)
        is_free_buf[free_candidates] = 1

    # 2. Run backend on isolated FP64 work copy
    work = coordinates.copy()
    started = perf_counter()
    if m in TRADITIONAL_METHODS:
        err_buf = ct.create_string_buffer(4096)
        status = backend.mesh_smooth(
            nv, work, ne, tris, is_free_buf,
            TRADITIONAL_METHODS[m], SCHEMES[s],
            int(num_threads),
            int(inner) if m == "prcg" else 0,
            int(outer),
            float(delta) if m == "prcg" else 0.0,
            float(alpha) if m == "prcg" else 0.0,
            err_buf, len(err_buf),
        )
        stats.seconds = perf_counter() - started
        if status != 0:
            raise RuntimeError(err_buf.value.decode("utf-8", errors="replace") or f"mesh_smooth failed ({status})")
        stats.eligible = stats.selected
    else:
        from model_smoothing import run_model_smoothing

        eligible = run_model_smoothing(
            work, tris, free_candidates,
            backend=backend, scheme=s, precision=p,
            num_threads=int(num_threads), outer=int(outer),
            ring_topology=ring_topology,
        )
        stats.seconds = perf_counter() - started
        stats.eligible = int(eligible)
        if stats.eligible == 0:
            return coordinates, stats

    # 3. Single inversion check after moving vertices, then commit
    if scan_lib is not None:
        valid = bool(scan_lib.mesh_check_positive(nv, coordinates, work, ne, tris, is_free_buf))
    else:
        touches = (is_free_buf[tris[:, 0]] | is_free_buf[tris[:, 1]] | is_free_buf[tris[:, 2]]).astype(bool)
        touched = tris[touches]
        b_det, _, b_ok = _tri_det_and_quality(coordinates, touched)
        guarded = touched[b_ok & (b_det > 0.0)]
        if len(guarded) > 0:
            a_det, _, a_ok = _tri_det_and_quality(work, guarded)
            valid = bool(np.all(a_ok & (a_det > 0.0)))
        else:
            valid = True

    if not valid:
        stats.rejected = 1
        return coordinates, stats

    moved_mask = np.any(work[free_candidates, :2] != coordinates[free_candidates, :2], axis=1)
    stats.moved = int(moved_mask.sum())
    if stats.moved > 0:
        coordinates[free_candidates, :2] = work[free_candidates, :2]
    return coordinates, stats


def smooth(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    fixed: np.ndarray,
    method: str = "prcg",
    *,
    scheme: str = "gauss_seidel",
    device: str = "cpu",
    precision: str = "fp64",
    num_threads: int = 0,
    quality_threshold: float = 0.5,
    budget: int = 0,
    inner: int = 10,
    outer: int = 10,
    delta: float = 1e-10,
    alpha: float = 50.0,
    weights_path: str | Path | None = None,
    library_path: str | Path | None = None,
) -> tuple[np.ndarray, SmoothStats]:
    """Standalone entry point: smooth a 2D planar triangle mesh in place."""
    m, s, d, p = method.lower(), scheme.lower(), device.lower(), precision.lower()
    backend = prepare_backend(m, s, d, p, weights_path=weights_path, library_path=library_path)
    scan_lib = backend if m in TRADITIONAL_METHODS else try_load_library(library_path)

    nv = len(coordinates)
    tris = np.ascontiguousarray(triangles, dtype=np.int64)
    fixed_u8 = np.ascontiguousarray(fixed, dtype=np.uint8)

    if coordinates.dtype == np.float64 and coordinates.shape[1] == 3 and coordinates.flags["C_CONTIGUOUS"]:
        return _smooth_prepared(
            coordinates, tris, fixed_u8, m, s, p, backend,
            scan_lib=scan_lib, num_threads=num_threads,
            quality_threshold=quality_threshold, budget=budget,
            inner=inner, outer=outer, delta=delta, alpha=alpha,
        )

    coords3 = np.zeros((nv, 3), dtype=np.float64)
    coords3[:, : coordinates.shape[1]] = coordinates
    _, stats = _smooth_prepared(
        coords3, tris, fixed_u8, m, s, p, backend,
        scan_lib=scan_lib, num_threads=num_threads,
        quality_threshold=quality_threshold, budget=budget,
        inner=inner, outer=outer, delta=delta, alpha=alpha,
    )
    if stats.moved > 0 and not stats.rejected:
        coordinates[:, :2] = coords3[:, :2].astype(coordinates.dtype, copy=False)
    return coordinates, stats
