"""Unified mesh smoothing entry point for traditional (CPU FP64) and model (CPU/CUDA, FP32/FP64) methods."""
import ctypes as ct
from dataclasses import dataclass
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np

_OPT_DIR = Path(__file__).resolve().parent
_DEFAULT_LIB = _OPT_DIR / "build" / "libmesh_smoothing.so"
_TWO_SQRT3 = 2.0 * math.sqrt(3.0)
_EXPECTED_ABI = 1
_DEVICE_RE = re.compile(r"cpu|cuda(?::[0-9]+)?")

TRADITIONAL_METHODS = {"prcg": 0, "smart_laplacian": 1}
MODEL_METHODS = {"dual_mlp", "vasonet", "mlp", "cnn", "gnn", "gcn"}
ALL_METHODS = tuple(TRADITIONAL_METHODS) + tuple(MODEL_METHODS)
SCHEMES = {"gauss_seidel": 0, "jacobi": 1}
PRECISIONS = ("fp64", "fp32")

_LIB_CACHE = {}


@dataclass
class SmoothStats:
    selected: int = 0   # vertices selected by quality_threshold and budget
    eligible: int = 0   # vertices supported by the chosen backend
    moved: int = 0      # vertices whose committed coordinates changed
    seconds: float = 0.0  # backend execution wall-clock time
    rejected: int = 0   # 1 if final writeback acceptance rejected the call


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def validate_config(
    method: str,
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
) -> tuple[str, str, str, str]:
    if not isinstance(method, str):
        raise ValueError(f"method must be a string, got {type(method).__name__}")
    if not isinstance(scheme, str):
        raise ValueError(f"scheme must be a string, got {type(scheme).__name__}")
    if not isinstance(device, str):
        raise ValueError(f"device must be a string, got {type(device).__name__}")
    if not isinstance(precision, str):
        raise ValueError(f"precision must be a string, got {type(precision).__name__}")

    m = method.lower()
    s = scheme.lower()
    d = device.lower()
    p = precision.lower()

    if m not in TRADITIONAL_METHODS and m not in MODEL_METHODS:
        raise ValueError(f"Unknown method '{method}'. Expected one of {ALL_METHODS}")
    if s not in SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'. Expected 'gauss_seidel' or 'jacobi'")
    if not _DEVICE_RE.fullmatch(d):
        raise ValueError(f"Unknown device '{device}'. Expected 'cpu', 'cuda', or 'cuda:<index>'")
    if p not in PRECISIONS:
        raise ValueError(f"Unknown precision '{precision}'. Expected 'fp64' or 'fp32'")

    if not _is_int(num_threads) or int(num_threads) < 0:
        raise ValueError(f"num_threads must be a non-negative integer, got {num_threads!r}")
    if not _is_int(budget) or int(budget) < 0:
        raise ValueError(f"budget must be a non-negative integer, got {budget!r}")
    if not _is_int(outer) or int(outer) < 1:
        raise ValueError(f"outer must be a positive integer, got {outer!r}")
    if not _is_real(quality_threshold) or not math.isfinite(float(quality_threshold)) or not (0.0 <= float(quality_threshold) <= 1.0):
        raise ValueError(f"quality_threshold must be a finite number in [0, 1], got {quality_threshold!r}")

    if m == "prcg":
        if not _is_int(inner) or int(inner) < 1:
            raise ValueError(f"PR-CG inner must be a positive integer, got {inner!r}")
        if not _is_real(delta) or not math.isfinite(float(delta)) or float(delta) <= 0.0:
            raise ValueError(f"PR-CG delta must be finite and > 0, got {delta!r}")
        if not _is_real(alpha) or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
            raise ValueError(f"PR-CG alpha must be finite and > 0, got {alpha!r}")

    if m in TRADITIONAL_METHODS:
        if d != "cpu":
            raise ValueError(f"Traditional method '{m}' only supports device='cpu', got '{device}'")
        if p != "fp64":
            raise ValueError(f"Traditional method '{m}' only supports precision='fp64', got '{precision}'")
    else:
        if d.startswith("cuda") and s != "jacobi":
            raise ValueError("CUDA model execution only supports scheme='jacobi'")
        if weights_path is None or not Path(weights_path).is_file():
            raise ValueError(f"Model method '{m}' requires an existing weights_path, got '{weights_path}'")

    return m, s, d, p


def _load_library(library_path=None):
    path = Path(library_path) if library_path is not None else _DEFAULT_LIB
    if not path.exists():
        for ext in (".so", ".dylib", ".dll"):
            alt = path.with_suffix(ext)
            if alt.exists():
                path = alt
                break
    if not path.exists():
        raise FileNotFoundError(f"Shared library not found: {path}")

    key = str(path.resolve())
    lib = _LIB_CACHE.get(key)
    if lib is not None:
        return lib

    lib = ct.CDLL(key)
    if not hasattr(lib, "mesh_smoothing_abi_version") or not hasattr(lib, "mesh_smoothing_has_openmp"):
        raise RuntimeError(f"Incompatible libmesh_smoothing (missing ABI symbols): {key}. Please rebuild.")

    lib.mesh_smoothing_abi_version.argtypes = []
    lib.mesh_smoothing_abi_version.restype = ct.c_int32
    abi = int(lib.mesh_smoothing_abi_version())
    if abi != _EXPECTED_ABI:
        raise RuntimeError(f"Incompatible libmesh_smoothing ABI {abi} (expected {_EXPECTED_ABI}). Please rebuild.")

    lib.mesh_smoothing_has_openmp.argtypes = []
    lib.mesh_smoothing_has_openmp.restype = ct.c_int32

    arr = np.ctypeslib.ndpointer
    lib.mesh_smooth.argtypes = [
        ct.c_int64, arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_double,
        ct.c_double,
        ct.POINTER(ct.c_char),
        ct.c_uint64,
    ]
    lib.mesh_smooth.restype = ct.c_int
    _LIB_CACHE[key] = lib
    return lib


def prepare_backend(
    method: str,
    scheme: str,
    device: str,
    precision: str,
    *,
    weights_path: str | Path | None = None,
    library_path: str | Path | None = None,
):
    """Verify backend availability, ABI/OpenMP capability, and preload model weights."""
    if method in TRADITIONAL_METHODS:
        lib = _load_library(library_path)
        if scheme == "jacobi" and not bool(lib.mesh_smoothing_has_openmp()):
            raise RuntimeError("Traditional Jacobi requires libmesh_smoothing built with OpenMP")
        return lib

    from model_smoothing import prepare_model

    return prepare_model(method, device, precision, weights_path)


def _checked_mesh(coordinates, triangles, fixed):
    if (
        not isinstance(coordinates, np.ndarray)
        or coordinates.ndim != 2
        or coordinates.shape[1] not in (2, 3)
        or coordinates.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or not coordinates.flags.writeable
    ):
        raise ValueError("coordinates must be writable FP32/FP64 with shape (nv, 2) or (nv, 3)")

    nv = len(coordinates)
    tris = np.asarray(triangles)
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.dtype.kind not in "iu":
        raise ValueError("triangles must be an integer array with shape (ne, 3)")
    if len(tris) > 0 and (np.any(tris < 0) or np.any(tris >= nv)):
        raise ValueError("triangles contains an out-of-range vertex index")

    flags = np.asarray(fixed)
    if flags.shape != (nv,) or flags.dtype.kind not in "biu":
        raise ValueError("fixed must be a boolean or integer array with shape (nv,)")
    if len(flags) > 0 and np.any((flags != 0) & (flags != 1)):
        raise ValueError("fixed must contain only 0 or 1")

    work = np.zeros((nv, 3), dtype=np.float64)
    work[:, : coordinates.shape[1]] = coordinates
    if not np.isfinite(work).all() or (nv > 0 and np.any(work[:, 2] != work[0, 2])):
        raise ValueError("coordinates must be finite and lie on one XY plane")

    return work, np.ascontiguousarray(tris, dtype=np.int64), flags.astype(bool)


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
    fixed_bool: np.ndarray,
    m: str,
    s: str,
    d: str,
    p: str,
    backend,
    *,
    num_threads: int = 0,
    quality_threshold: float = 0.5,
    budget: int = 0,
    inner: int = 10,
    outer: int = 10,
    delta: float = 1e-10,
    alpha: float = 50.0,
    weights_path: str | Path | None = None,
    work: np.ndarray | None = None,
) -> tuple[np.ndarray, SmoothStats]:
    """Run smoothing using already-validated config, backend handle, and topology."""
    stats = SmoothStats()
    scan_coords = coordinates if work is None else work
    nv = len(scan_coords)
    if nv == 0 or len(tris) == 0:
        return coordinates, stats

    # 1. Unified FP64 quality scan + budget vertex selection
    det, q, ok = _tri_det_and_quality(scan_coords, tris)
    positive = ok & (det > 0.0)
    bad_tri = np.ones(len(tris), dtype=bool) if quality_threshold >= 1.0 else (~positive | (q < quality_threshold))

    candidate = np.zeros(nv, dtype=bool)
    candidate[tris[bad_tri].ravel()] = True
    free_candidates = np.flatnonzero(candidate & ~fixed_bool)
    if budget > 0:
        free_candidates = free_candidates[: int(budget)]
    stats.selected = int(free_candidates.size)
    if stats.selected == 0:
        return coordinates, stats

    if work is None:
        work = coordinates.copy()

    is_free = np.zeros(nv, dtype=np.uint8)
    is_free[free_candidates] = 1
    touches_free = (is_free[tris[:, 0]] | is_free[tris[:, 1]] | is_free[tris[:, 2]]).astype(bool)
    guarded_tris = tris[positive & touches_free]

    # 2. Dispatch to traditional C++ or PyTorch model backend on isolated FP64 work buffer
    started = perf_counter()
    if m in TRADITIONAL_METHODS:
        err_buf = ct.create_string_buffer(4096)
        status = backend.mesh_smooth(
            nv, work,
            len(tris), tris,
            is_free,
            TRADITIONAL_METHODS[m],
            SCHEMES[s],
            int(num_threads),
            int(inner) if m == "prcg" else 0,
            int(outer),
            float(delta) if m == "prcg" else 0.0,
            float(alpha) if m == "prcg" else 0.0,
            err_buf,
            len(err_buf),
        )
        stats.seconds = perf_counter() - started
        if status != 0:
            msg = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(msg or f"mesh_smooth failed with status {status}")
        stats.eligible = stats.selected
    else:
        from model_smoothing import run_model_smoothing

        eligible = run_model_smoothing(
            work,
            tris,
            is_free.astype(bool),
            method=m,
            scheme=s,
            device=d,
            precision=p,
            num_threads=int(num_threads),
            outer=int(outer),
            weights_path=weights_path,
        )
        stats.seconds = perf_counter() - started
        stats.eligible = int(eligible)

    # 3. Unified FP64 acceptance check on exact writeback-precision coordinates, then atomic commit
    with np.errstate(over="ignore", invalid="ignore"):
        proposed_xy = work[free_candidates, :2].astype(coordinates.dtype)
    if not np.isfinite(proposed_xy).all():
        stats.rejected = 1
        return coordinates, stats

    work[:, :2] = coordinates[:, :2]
    work[free_candidates, :2] = proposed_xy
    if len(guarded_tris) > 0:
        g_det, _, g_ok = _tri_det_and_quality(work, guarded_tris)
        if not np.all(g_ok & (g_det > 0.0)):
            stats.rejected = 1
            return coordinates, stats

    stats.moved = int(np.any(proposed_xy != coordinates[free_candidates, :2], axis=1).sum())
    coordinates[free_candidates, :2] = proposed_xy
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
    """Smooth a 2D planar triangle mesh in place and return (coordinates, SmoothStats)."""
    m, s, d, p = validate_config(
        method,
        scheme=scheme,
        device=device,
        precision=precision,
        num_threads=num_threads,
        quality_threshold=quality_threshold,
        budget=budget,
        inner=inner,
        outer=outer,
        delta=delta,
        alpha=alpha,
        weights_path=weights_path,
    )
    backend = prepare_backend(
        m, s, d, p, weights_path=weights_path, library_path=library_path
    )
    work, tris, fixed_bool = _checked_mesh(coordinates, triangles, fixed)
    return _smooth_prepared(
        coordinates,
        tris,
        fixed_bool,
        m,
        s,
        d,
        p,
        backend,
        num_threads=num_threads,
        quality_threshold=quality_threshold,
        budget=budget,
        inner=inner,
        outer=outer,
        delta=delta,
        alpha=alpha,
        weights_path=weights_path,
        work=work,
    )
