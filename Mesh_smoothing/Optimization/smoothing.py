"""Unified mesh smoothing entry point for Mesquite (CPU FP64) and LibTorch DualMLP (CPU/CUDA, FP32/FP64)."""
from collections import defaultdict
import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

_OPT_DIR = Path(__file__).resolve().parent
_BUILD_DIR = _OPT_DIR / "build"
_DEFAULT_LIB = _BUILD_DIR / ("libmesh_smoothing.dylib" if sys.platform == "darwin" else "libmesh_smoothing.so")
_EXPECTED_ABI = 3

TRADITIONAL_METHODS = {"prcg": 0, "smart_laplacian": 1}
SCRIPT_METHODS = {"script", "cnns", "edge_cnns", "egnn", "gnnrl"}
SCHEMES = {"gauss_seidel": 0, "jacobi": 1}


@dataclass
class SmoothStats:
    selected: int = 0
    eligible: int = 0
    moved: int = 0
    seconds: float = 0.0
    rejected: int = 0


@cache
def _load_library(library_path):
    lib = ct.CDLL(str(library_path))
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

    lib.mesh_check_commit.argtypes = [
        ct.c_int64,
        arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
    ]
    lib.mesh_check_commit.restype = ct.c_int32

    lib.mesh_smooth.argtypes = [
        ct.c_int64, arr(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64, arr(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        arr(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
        ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32,
        ct.c_double, ct.c_double,
        ct.POINTER(ct.c_char), ct.c_uint64,
    ]
    lib.mesh_smooth.restype = ct.c_int
    return lib


@cache
def _load_torch_smoothing():
    if str(_BUILD_DIR) not in sys.path:
        sys.path.insert(0, str(_BUILD_DIR))
    import torch
    import torch_smoothing
    return torch, torch_smoothing


@cache
def prepare_model(device: str, precision: str, weights_path: str | Path):
    """Load and cache weights once into a LibTorch DualMLP model."""
    torch, torch_smoothing = _load_torch_smoothing()
    if precision == "fp32":
        torch.set_float32_matmul_precision("highest")
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False

    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    elif isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return torch_smoothing.DualMLP(sd, device, precision == "fp32")


@cache
def prepare_script_model(device: str, precision: str, weights_path: str | Path):
    """Load any Mesh_smoothing/model checkpoint via TorchScript into C++ LibTorch."""
    torch, torch_smoothing = _load_torch_smoothing()
    repo_root = str(_OPT_DIR.parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from Mesh_smoothing.model.models import DualMLP, MODELS

    if precision == "fp32":
        torch.set_float32_matmul_precision("highest")
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt and "config" in ckpt:
        model_name = ckpt["config"]["model"]
        state = {k.replace(".mlp.", "."): v for k, v in ckpt["model"].items()}
        options = {}
        if model_name == "edge_cnns":
            options = dict(
                channels=tuple(state[f"conv{i}.0.weight"].shape[0] for i in range(1, 5)),
                fuse_width=state["fuse.0.weight"].shape[0],
                head_widths=(state["head.0.weight"].shape[0], state["head.2.weight"].shape[0]),
            )
        model = MODELS[model_name](**options)
    else:
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model = DualMLP(coordinate_width=state["geo_mlp.0.weight"].shape[1])

    model.load_state_dict(state)
    fp32 = precision == "fp32"
    model = (model.float() if fp32 else model.double()).eval()
    max_valence = getattr(model, "coordinate_width", 0) // 2

    with NamedTemporaryFile(suffix=".ts.pt", delete=False) as tmp:
        script_path = Path(tmp.name)
    try:
        torch.jit.script(model).save(str(script_path))
        return torch_smoothing.ScriptModel(str(script_path), device, fp32, max_valence)
    finally:
        script_path.unlink(missing_ok=True)


def build_csr_rings(triangles, fixed, centers):
    """Extract CCW 1-rings in CSR layout for arbitrary vertex valences."""
    links = defaultdict(list)
    for a, b, c in triangles.tolist():
        for v, left, right in ((a, b, c), (b, c, a), (c, a, b)):
            if not fixed[v]:
                links[v].append((left, right))

    valid_centers = []
    offsets = [0]
    indices = []
    for v in centers.tolist():
        pairs = links.get(v)
        if not pairs or len(pairs) < 3:
            continue
        succ = dict(pairs)
        if len(succ) != len(pairs):
            continue
        ring = [min(succ)]
        while (nxt := succ.pop(ring[-1], None)) is not None and nxt != ring[0]:
            ring.append(nxt)
        if nxt == ring[0] and not succ:
            valid_centers.append(v)
            indices.extend(ring)
            offsets.append(len(indices))

    return (
        np.asarray(valid_centers, dtype=np.int64),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
    )


class RingTopology:
    """Store closed, ordered rings. Zero valence marks an ineligible vertex."""

    def __init__(self, triangles, fixed, max_valence):
        links = defaultdict(list)
        for a, b, c in triangles.tolist():
            for v, left, right in ((a, b, c), (b, c, a), (c, a, b)):
                if not fixed[v]:
                    links[v].append((left, right))

        self.valences = np.zeros(len(fixed), dtype=np.int64)
        self.rings = np.zeros((len(fixed), max_valence), dtype=np.int64)
        for v, pairs in links.items():
            val = len(pairs)
            if not 3 <= val <= max_valence:
                continue
            succ = dict(pairs)
            if len(succ) != val:
                continue
            ring = [min(succ)]
            while (nxt := succ.pop(ring[-1], None)) is not None and nxt != ring[0]:
                ring.append(nxt)
            if nxt == ring[0] and not succ:
                self.valences[v] = val
                self.rings[v, :val] = ring
                self.rings[v, val:] = ring[0]


def build_incidence(tris, nv):
    """Group triangle IDs by vertex once per topology."""
    vertices = tris.ravel()
    counts = np.bincount(vertices, minlength=nv)
    ends = counts.cumsum()
    return ends - counts, counts, vertices.argsort() // 3


def incident_triangles(tris, selected, incidence):
    starts, counts, incident = incidence
    lengths = counts[selected]
    offsets = lengths.cumsum() - lengths
    indices = np.repeat(starts[selected] - offsets, lengths) + np.arange(lengths.sum())
    return tris[np.unique(incident[indices])]


@dataclass
class MeshOperations:
    """Shared mesh operations for standalone calls and repeated Kratos moves."""

    method: str = "prcg"
    scheme: str = "gauss_seidel"
    device: str = "cpu"
    precision: str = "fp64"
    num_threads: int = 0
    quality_threshold: float = 0.5
    budget: int = 0
    inner: int = 10
    outer: int = 10
    delta: float = 1e-10
    alpha: float = 50.0
    weights_path: str | Path | None = None
    library_path: str | Path | None = None

    def __post_init__(self):
        self.method = self.method.lower()
        self.scheme = self.scheme.lower()
        self.device = self.device.lower()
        self.precision = self.precision.lower()
        self.lib = _load_library(Path(self.library_path).resolve() if self.library_path else _DEFAULT_LIB)
        if self.scheme not in SCHEMES:
            raise ValueError(f"Unknown smoothing scheme '{self.scheme}'")
        self.model = None
        self.is_script_model = False
        if self.method in TRADITIONAL_METHODS:
            if self.device != "cpu" or self.precision != "fp64":
                raise ValueError("Mesquite requires device='cpu', precision='fp64'")
            if self.scheme == "jacobi" and not self.lib.mesh_smoothing_has_openmp():
                raise RuntimeError("Traditional Jacobi requires OpenMP")
            return

        if self.method not in ({"dual_mlp", "mlp"} | SCRIPT_METHODS) or self.precision not in ("fp32", "fp64"):
            raise ValueError(f"Unsupported model or precision: {self.method}, {self.precision}")
        if (self.device.startswith("cuda") or self.device == "mps") and self.scheme != "jacobi":
            raise ValueError(f"{self.device.upper()} model execution only supports scheme='jacobi'")
        if self.device == "mps" and self.precision != "fp32":
            raise ValueError("MPS model execution requires precision='fp32'")
        if not self.weights_path:
            raise ValueError(f"Model method '{self.method}' requires weights_path")

        resolved = Path(self.weights_path).resolve()
        if self.method in ("dual_mlp", "mlp") and self.device != "mps":
            self.model = prepare_model(self.device, self.precision, resolved)
        else:
            self.model = prepare_script_model(self.device, self.precision, resolved)
            self.is_script_model = True

    def bind(self, triangles, fixed, *, reuse=True):
        """Rebuild only topology-dependent data after remeshing."""
        self.tris = np.ascontiguousarray(triangles, dtype=np.int64)
        self.fixed = np.ascontiguousarray(fixed, dtype=np.uint8)
        nv = len(fixed)
        if self.tris.ndim != 2 or self.tris.shape[1] != 3 or self.fixed.ndim != 1:
            raise ValueError("Expected triangles [M,3] and fixed flags [N]")
        if self.tris.size and (self.tris.min() < 0 or self.tris.max() >= nv):
            raise ValueError("Triangle vertex index outside the bound mesh")
        self.free = np.empty(nv, dtype=np.uint8)
        self.selected = np.empty(nv, dtype=np.int64)
        self.incidence = build_incidence(self.tris, nv) if reuse else None
        self.rings = (
            RingTopology(self.tris, self.fixed, self.model.max_valence)
            if reuse and self.model is not None and not self.is_script_model
            else None
        )

    def _mesquite(self, work, active, selected):
        error = ct.create_string_buffer(4096)
        status = self.lib.mesh_smooth(
            len(work), work, len(active), active, self.free,
            TRADITIONAL_METHODS[self.method], SCHEMES[self.scheme], int(self.num_threads),
            int(self.inner), int(self.outer), float(self.delta), float(self.alpha),
            error, len(error),
        )
        if status:
            raise RuntimeError(error.value.decode(errors="replace") or f"mesh_smooth failed ({status})")
        return len(selected)

    def _libtorch(self, work, selected):
        torch, torch_smoothing = _load_torch_smoothing()
        if self.num_threads > 0:
            torch.set_num_threads(int(self.num_threads))

        if self.is_script_model:
            centers, offsets, indices = build_csr_rings(self.tris, ~self.free.astype(bool), selected)
            if not len(centers):
                return 0
            coords = torch.from_numpy(work)
            ids = torch.from_numpy(centers)
            offs = torch.from_numpy(offsets)
            idxs = torch.from_numpy(indices)
            if self.scheme == "gauss_seidel":
                torch_smoothing.run_script_gauss_seidel_cpu(self.model, coords, ids, offs, idxs, int(self.outer))
            else:
                if self.incidence is None:
                    self.incidence = build_incidence(self.tris, len(work))
                adjacent = incident_triangles(self.tris, centers, self.incidence)
                torch_smoothing.run_script_jacobi(
                    self.model, coords, ids, offs, idxs, torch.from_numpy(adjacent), int(self.outer)
                )
            return len(centers)

        rings = self.rings or RingTopology(self.tris, ~self.free.astype(bool), self.model.max_valence)
        centers = selected[rings.valences[selected] > 0]
        if not len(centers):
            return 0

        coords = torch.from_numpy(work)
        ids = torch.from_numpy(centers)
        ring_ids = torch.from_numpy(rings.rings[centers])
        degrees = torch.from_numpy(rings.valences[centers])
        if self.scheme == "gauss_seidel":
            torch_smoothing.run_gauss_seidel_cpu(self.model, coords, ids, ring_ids, degrees, int(self.outer))
        else:
            if self.incidence is None:
                self.incidence = build_incidence(self.tris, len(work))
            adjacent = incident_triangles(self.tris, centers, self.incidence)
            torch_smoothing.run_jacobi(
                self.model, coords, ids, ring_ids, degrees, torch.from_numpy(adjacent), int(self.outer)
            )
        return len(centers)

    def apply(self, coordinates, *, output_dtype=np.float64):
        """Select, solve on a copy, validate and commit only accepted XY updates."""
        if coordinates.shape != (len(self.fixed), 3):
            raise ValueError("MeshOperations.apply requires coordinates [N,3] for the bound mesh")
        stats = SmoothStats()
        nv, ne = len(coordinates), len(self.tris)
        stats.selected = self.lib.mesh_select_candidates(
            nv, coordinates, ne, self.tris, self.fixed, float(self.quality_threshold),
            int(self.budget), self.free, self.selected,
        )
        if not stats.selected:
            return stats

        selected = self.selected[:stats.selected]
        if self.quality_threshold >= 1.0:
            counts = self.incidence[1] if self.incidence is not None else np.bincount(self.tris.ravel(), minlength=nv)
            selected = selected[counts[selected] > 0]
            if not len(selected):
                return stats
        active = self.tris
        if self.incidence is not None and len(selected) * 512 < ne:
            active = incident_triangles(self.tris, selected, self.incidence)

        work = coordinates.copy()
        started = perf_counter()
        if self.model is None:
            stats.eligible = self._mesquite(work, active, selected)
        else:
            stats.eligible = self._libtorch(work, selected)
        stats.seconds = perf_counter() - started
        if not stats.eligible:
            return stats

        if output_dtype != np.float64:
            work[selected, :2] = work[selected, :2].astype(output_dtype)
        if not self.lib.mesh_check_commit(nv, coordinates, work, len(active), active, self.free):
            stats.rejected = 1
            return stats
        stats.moved = int(np.any(work[selected, :2] != coordinates[selected, :2], axis=1).sum())
        if stats.moved:
            coordinates[selected, :2] = work[selected, :2]
        return stats


def smooth(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    fixed: np.ndarray,
    method: str = "prcg",
    **options,
) -> tuple[np.ndarray, SmoothStats]:
    """Smooth a 2D mesh in place using the same options as MeshOperations."""
    if coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3) or coordinates.dtype.kind != "f":
        raise ValueError("Expected floating-point coordinates [N,2] or [N,3]")
    ops = MeshOperations(method=method, **options)
    ops.bind(triangles, fixed, reuse=False)

    in_place = coordinates.dtype == np.float64 and coordinates.shape[1] == 3 and coordinates.flags["C_CONTIGUOUS"]
    coords3 = coordinates if in_place else np.zeros((len(coordinates), 3), dtype=np.float64)
    if not in_place:
        coords3[:, : coordinates.shape[1]] = coordinates

    stats = ops.apply(coords3, output_dtype=coordinates.dtype)
    if not in_place and stats.moved:
        coordinates[:, :2] = coords3[:, :2]
    return coordinates, stats
