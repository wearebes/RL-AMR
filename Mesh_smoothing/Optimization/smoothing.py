"""Thin Python ctypes wrapper for libmesh_smoothing (PR-CG, Smart Laplacian, VASONet)."""
import ctypes as ct
from pathlib import Path
import numpy as np

_OPT_DIR = Path(__file__).resolve().parent
_DEFAULT_LIB = _OPT_DIR / "build" / "libmesh_smoothing.so"

_METHODS = {
    "prcg": 0,
    "smart_laplacian": 1,
    "vasonet": 2,
    "model": 2,
}


class SmoothStats(ct.Structure):
    _fields_ = [("selected", ct.c_int64), ("seconds", ct.c_double), ("rejected", ct.c_int64)]


_LIB_CACHE = {}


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
    arr = np.ctypeslib.ndpointer
    lib.mesh_smooth.argtypes = [
        ct.c_int64, arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.int32, ndim=1, flags="C_CONTIGUOUS"),
        ct.c_int32,
        ct.c_double,
        ct.c_int64,
        ct.c_int32,
        ct.c_int32,
        ct.c_double,
        ct.c_double,
        ct.c_char_p,
        ct.POINTER(SmoothStats),
        ct.POINTER(ct.c_char),
        ct.c_uint64,
    ]
    lib.mesh_smooth.restype = ct.c_int
    _LIB_CACHE[key] = lib
    return lib


def smooth(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    fixed: np.ndarray,
    method: str = "prcg",
    *,
    quality_threshold: float = 0.5,
    budget: int = 0,
    inner: int = 10,
    outer: int = 10,
    delta: float = 1e-10,
    alpha: float = 50.0,
    weights_path: str | Path | None = None,
    library_path: str | Path | None = None,
):
    """Smooth 2D planar triangle mesh in place via libmesh_smoothing.

    Accepts coordinates of shape (nv, 2) or (nv, 3). Returns (coordinates, stats).
    """
    method_key = method.lower()
    if method_key not in _METHODS:
        raise ValueError(f"Unknown method '{method}'. Expected one of {tuple(_METHODS)}")

    if not isinstance(coordinates, np.ndarray) or coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3):
        raise ValueError("coordinates must be a 2D NumPy array of shape (nv, 2) or (nv, 3)")

    padded_2d = coordinates.shape[1] == 2
    if padded_2d:
        coords3 = np.zeros((len(coordinates), 3), dtype=np.float64)
        coords3[:, :2] = coordinates
    else:
        coords3 = np.ascontiguousarray(coordinates, dtype=np.float64)

    tris = np.ascontiguousarray(triangles, dtype=np.int64)
    fixed_i32 = np.ascontiguousarray(fixed, dtype=np.int32)
    weights_bytes = None if weights_path is None else str(weights_path).encode("utf-8")

    lib = _load_library(library_path)
    stats = SmoothStats()
    err_buf = ct.create_string_buffer(4096)

    status = lib.mesh_smooth(
        len(coords3), coords3,
        len(tris), tris,
        fixed_i32,
        _METHODS[method_key],
        float(quality_threshold),
        int(budget),
        int(inner),
        int(outer),
        float(delta),
        float(alpha),
        weights_bytes,
        ct.byref(stats),
        err_buf,
        len(err_buf),
    )
    if status != 0:
        msg = err_buf.value.decode("utf-8", errors="replace")
        raise RuntimeError(msg or f"mesh_smooth failed with status {status}")

    if padded_2d:
        coordinates[:, :2] = coords3[:, :2]
    elif coords3 is not coordinates:
        coordinates[...] = coords3
    return coordinates, stats
