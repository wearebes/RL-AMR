"""PyTorch model backend for 2D triangular mesh smoothing (CPU/CUDA, FP32/FP64, GS/Jacobi)."""
from pathlib import Path
import sys

import numpy as np
import torch

_ROOT_DIR = Path(__file__).resolve().parents[1]
for _cand in ("model", "Model"):
    _d = _ROOT_DIR / _cand
    if _d.is_dir():
        if str(_d) not in sys.path:
            sys.path.insert(0, str(_d))
        break

from Dual_MLP import DualMLP

_MODEL_CACHE = {}


def _canonical_model_name(method: str) -> str:
    m = method.lower()
    if m in ("dual_mlp", "vasonet", "mlp"):
        return "dual_mlp"
    raise ValueError(f"Unknown model method '{method}'")


def _load_model(method: str, weights_path: str | Path, device: torch.device, dtype: torch.dtype):
    kind = _canonical_model_name(method)
    resolved = str(Path(weights_path).resolve())
    key = (kind, resolved, str(device), dtype)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    sd = torch.load(resolved, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    coord_width = int(sd["geo_mlp.0.weight"].shape[1])
    max_valence = coord_width // 2
    model = DualMLP(coordinate_width=coord_width)

    model.load_state_dict(sd, strict=True)
    model.eval()
    model.to(device=device, dtype=dtype)
    _MODEL_CACHE[key] = (model, kind, max_valence)
    return model, kind, max_valence


def prepare_model(method: str, device: str, precision: str, weights_path: str | Path):
    """Load and cache weights once, returning execution handles."""
    target = torch.device(device)
    dtype = torch.float32 if precision == "fp32" else torch.float64
    model, kind, max_valence = _load_model(method, weights_path, target, dtype)
    return target, dtype, model, kind, max_valence


class RingTopology:
    """Precomputed closed 1-rings and incident triangles for one fixed mesh topology."""

    def __init__(self, triangles: np.ndarray, fixed: np.ndarray, max_valence: int):
        nv = len(fixed)
        free_mask = ~np.asarray(fixed, dtype=bool)
        links: dict[int, list[tuple[int, int]]] = {}
        inc_tris: dict[int, list[int]] = {}

        for e_idx, (a, b, c) in enumerate(triangles.tolist()):
            if free_mask[a]:
                links.setdefault(a, []).append((b, c))
                inc_tris.setdefault(a, []).append(e_idx)
            if free_mask[b]:
                links.setdefault(b, []).append((c, a))
                inc_tris.setdefault(b, []).append(e_idx)
            if free_mask[c]:
                links.setdefault(c, []).append((a, b))
                inc_tris.setdefault(c, []).append(e_idx)

        self.rings: dict[int, list[int]] = {}
        self.inc_tris: dict[int, list[int]] = {}
        for v, pairs in links.items():
            val = len(pairs)
            if not (3 <= val <= max_valence):
                continue
            succ = dict(pairs)
            if len(succ) != val:
                continue
            ring = [min(succ)]
            while True:
                nxt = succ.pop(ring[-1], None)
                if nxt is None or nxt == ring[0]:
                    break
                ring.append(nxt)
            if nxt == ring[0] and not succ:
                self.rings[v] = ring
                self.inc_tris[v] = inc_tris[v]

    def select(self, selected_vertices: np.ndarray):
        centers, rings, tri_ids = [], [], set()
        for v in selected_vertices.tolist():
            r = self.rings.get(v)
            if r is not None:
                centers.append(v)
                rings.append(r)
                tri_ids.update(self.inc_tris[v])
        return centers, rings, sorted(tri_ids)


def _build_closed_rings_adhoc(triangles: np.ndarray, selected_vertices: np.ndarray, max_valence: int):
    links = {int(v): [] for v in selected_vertices.tolist()}
    inc_tris = {int(v): [] for v in selected_vertices.tolist()}
    for e_idx, (a, b, c) in enumerate(triangles.tolist()):
        if a in links:
            links[a].append((b, c))
            inc_tris[a].append(e_idx)
        if b in links:
            links[b].append((c, a))
            inc_tris[b].append(e_idx)
        if c in links:
            links[c].append((a, b))
            inc_tris[c].append(e_idx)

    centers, rings, tri_ids = [], [], set()
    for v in selected_vertices.tolist():
        pairs = links[v]
        val = len(pairs)
        if not (3 <= val <= max_valence):
            continue
        succ = dict(pairs)
        if len(succ) != val:
            continue
        ring = [min(succ)]
        while True:
            nxt = succ.pop(ring[-1], None)
            if nxt is None or nxt == ring[0]:
                break
            ring.append(nxt)
        if nxt == ring[0] and not succ:
            centers.append(v)
            rings.append(ring)
            tri_ids.update(inc_tris[v])
    return centers, rings, sorted(tri_ids)


def _cross2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _guarded_triangles_subset(xy: np.ndarray, triangles: np.ndarray, tri_ids: list[int]) -> np.ndarray:
    if not tri_ids:
        return np.empty((0, 3), dtype=np.int64)
    sub = triangles[tri_ids]
    pts = xy[sub]
    det = (pts[:, 1, 0] - pts[:, 0, 0]) * (pts[:, 2, 1] - pts[:, 0, 1]) - (
        pts[:, 1, 1] - pts[:, 0, 1]
    ) * (pts[:, 2, 0] - pts[:, 0, 0])
    return sub[np.isfinite(det) & (det > 0.0)]


def run_model_smoothing(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    selected_vertices: np.ndarray,
    *,
    backend,
    scheme: str,
    precision: str,
    num_threads: int,
    outer: int,
    ring_topology: RingTopology | None = None,
) -> int:
    """Run model smoothing in place on an FP64 working array using a preloaded backend."""
    target_device, model_dtype, model, kind, max_valence = backend
    if ring_topology is not None:
        centers_list, rings_list, tri_ids = ring_topology.select(selected_vertices)
    else:
        centers_list, rings_list, tri_ids = _build_closed_rings_adhoc(
            triangles, selected_vertices, max_valence
        )

    eligible = len(centers_list)
    if eligible == 0:
        return 0

    prev_matmul_precision = None
    prev_cudnn_tf32 = None
    try:
        if precision == "fp32":
            prev_matmul_precision = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            if hasattr(torch.backends, "cudnn"):
                prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
                torch.backends.cudnn.allow_tf32 = False

        with torch.no_grad():
            if scheme == "jacobi":
                _run_jacobi(
                    coordinates, triangles, tri_ids, centers_list, rings_list,
                    model, kind, max_valence, target_device, model_dtype, outer,
                )
            else:
                _run_gauss_seidel_cpu(
                    coordinates, centers_list, rings_list,
                    model, kind, max_valence, model_dtype, outer,
                )
    finally:
        if prev_matmul_precision is not None:
            torch.set_float32_matmul_precision(prev_matmul_precision)
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    return eligible


def _run_jacobi(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    tri_ids: list[int],
    centers_list: list[int],
    rings_list: list[list[int]],
    model,
    kind: str,
    max_valence: int,
    device: torch.device,
    model_dtype: torch.dtype,
    outer: int,
) -> None:
    padded_rings = []
    padded_next = []
    valences = []
    for ring in rings_list:
        v = len(ring)
        pad = [ring[0]] * (max_valence - v)
        padded_rings.append(ring + pad)
        padded_next.append(ring[1:] + ring[:1] + pad)
        valences.append(v)

    xy = torch.as_tensor(np.ascontiguousarray(coordinates[:, :2], dtype=np.float64), device=device)
    centers = torch.tensor(centers_list, dtype=torch.long, device=device)
    rings = torch.tensor(padded_rings, dtype=torch.long, device=device)
    next_rings = torch.tensor(padded_next, dtype=torch.long, device=device)
    val_i64 = torch.tensor(valences, dtype=torch.long, device=device)
    valid = torch.arange(max_valence, device=device).unsqueeze(0) < val_i64.unsqueeze(1)
    val_col = val_i64.to(dtype=model_dtype).unsqueeze(1)

    guarded_np = _guarded_triangles_subset(coordinates[:, :2], triangles, tri_ids)
    guarded = torch.as_tensor(guarded_np, dtype=torch.long, device=device)

    for _ in range(outer):
        ring_xy = xy[rings]
        lower = ring_xy.amin(dim=1)
        scale = (ring_xy.amax(dim=1) - lower).amax(dim=-1)
        ok_scale = torch.isfinite(scale) & (scale > 0.0)
        inv_scale = torch.where(ok_scale, 1.0 / scale.clamp(min=1e-300), 0.0)
        norm_ring = torch.where(
            valid.unsqueeze(-1),
            (ring_xy - lower.unsqueeze(1)) * inv_scale[:, None, None],
            0.0,
        )

        pred = model(norm_ring.flatten(1).to(model_dtype), val_col).to(torch.float64)

        prop = pred * scale.unsqueeze(-1) + lower
        cur_c = xy[centers]
        next_xy = xy[next_rings]

        before_inv = (_cross2d(ring_xy - cur_c.unsqueeze(1), next_xy - cur_c.unsqueeze(1)) <= 0.0).masked_fill(~valid, False).sum(dim=1)
        after_inv = (_cross2d(ring_xy - prop.unsqueeze(1), next_xy - prop.unsqueeze(1)) <= 0.0).masked_fill(~valid, False).sum(dim=1)
        accept = ok_scale & torch.isfinite(prop).all(dim=-1) & (after_inv <= before_inv)
        target = torch.where(accept.unsqueeze(-1), prop, cur_c)
        delta = target - cur_c
        if not (delta != 0.0).any():
            break

        committed = False
        step = 1.0
        for _ in range(10):
            xy[centers] = cur_c + step * delta
            if guarded.numel() == 0:
                committed = True
                break
            g_pts = xy[guarded]
            det = _cross2d(g_pts[:, 1] - g_pts[:, 0], g_pts[:, 2] - g_pts[:, 0])
            if (torch.isfinite(det) & (det > 0.0)).all():
                committed = True
                break
            step *= 0.5

        if not committed:
            xy[centers] = cur_c
            break

    coordinates[:, :2] = xy.cpu().numpy()


def _run_gauss_seidel_cpu(
    coordinates: np.ndarray,
    centers_list: list[int],
    rings_list: list[list[int]],
    model,
    kind: str,
    max_valence: int,
    model_dtype: torch.dtype,
    outer: int,
) -> None:
    xy = coordinates[:, :2]
    val_lut = {v: torch.tensor([[float(v)]], dtype=model_dtype) for v in {len(r) for r in rings_list}}
    buf = np.zeros((1, max_valence, 2), dtype=np.float64)

    for _ in range(outer):
        moved = False
        for v, ring in zip(centers_list, rings_list):
            val = len(ring)
            ring_xy = xy[ring]
            lower = ring_xy.min(axis=0)
            scale = float((ring_xy.max(axis=0) - lower).max())
            if not np.isfinite(scale) or scale <= 0.0:
                continue

            buf.fill(0.0)
            buf[0, :val] = (ring_xy - lower) / scale
            norm_t = torch.from_numpy(buf).to(dtype=model_dtype)

            pred = model(norm_t.flatten(1), val_lut[val])

            p = pred[0].to(dtype=torch.float64).numpy() * scale + lower
            if not np.isfinite(p).all():
                continue

            nxt_xy = np.roll(ring_xy, -1, axis=0)
            cur = xy[v]
            before_inv = int(np.sum(((ring_xy[:, 0] - cur[0]) * (nxt_xy[:, 1] - cur[1]) - (ring_xy[:, 1] - cur[1]) * (nxt_xy[:, 0] - cur[0])) <= 0.0))
            after_inv = int(np.sum(((ring_xy[:, 0] - p[0]) * (nxt_xy[:, 1] - p[1]) - (ring_xy[:, 1] - p[1]) * (nxt_xy[:, 0] - p[0])) <= 0.0))
            if after_inv <= before_inv and (p[0] != cur[0] or p[1] != cur[1]):
                xy[v] = p
                moved = True
        if not moved:
            break
