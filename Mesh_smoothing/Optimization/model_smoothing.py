"""PyTorch model backend for 2D triangular mesh smoothing (CPU/CUDA, FP32/FP64, GS/Jacobi)."""
from pathlib import Path
import sys

import numpy as np
import torch

_MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
if str(_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_DIR))

from Dual_MLP import DualMLP
from CNN import CNNSmoothing
from GNN import GCNSmoothing

_MODEL_CACHE = {}


def _canonical_model_name(method: str) -> str:
    m = method.lower()
    if m in ("dual_mlp", "vasonet", "mlp"):
        return "dual_mlp"
    if m == "cnn":
        return "cnn"
    if m in ("gnn", "gcn"):
        return "gnn"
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

    if kind == "dual_mlp":
        coord_width = int(sd["geo_mlp.0.weight"].shape[1])
        max_valence = coord_width // 2
        model = DualMLP(coordinate_width=coord_width)
    elif kind == "cnn":
        max_valence = 9
        model = CNNSmoothing(in_channels=2)
    else:
        hidden_dim = int(sd["encoder.conv.weight"].shape[0])
        max_valence = 9
        model = GCNSmoothing(in_channels=2, hidden_dim=hidden_dim)

    model.load_state_dict(sd, strict=True)
    model.eval()
    model.to(device=device, dtype=dtype)
    _MODEL_CACHE[key] = (model, kind, max_valence)
    return model, kind, max_valence


def prepare_model(method: str, device: str, precision: str, weights_path: str | Path):
    """Validate device index, load and cache weights strictly, and return execution handles."""
    target = torch.device(device)
    if target.type == "cuda":
        count = torch.cuda.device_count()
        if count == 0:
            raise RuntimeError(f"Requested device='{device}', but CUDA is unavailable")
        index = torch.cuda.current_device() if target.index is None else target.index
        if index >= count:
            raise ValueError(f"Requested device='{device}', but only {count} CUDA device(s) are visible")
        target = torch.device("cuda", index)

    dtype = torch.float32 if precision == "fp32" else torch.float64
    model, kind, max_valence = _load_model(method, weights_path, target, dtype)
    return target, dtype, model, kind, max_valence


def _build_closed_rings(triangles: np.ndarray, is_free: np.ndarray, max_valence: int):
    free_ids = np.flatnonzero(is_free)
    links = {int(v): [] for v in free_ids}
    for a, b, c in triangles.tolist():
        if a in links:
            links[a].append((b, c))
        if b in links:
            links[b].append((c, a))
        if c in links:
            links[c].append((a, b))

    centers, rings = [], []
    for v in sorted(links):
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
    return centers, rings


def _make_gcn_adj(valence: int, max_valence: int) -> np.ndarray:
    adj = np.zeros((max_valence + 1, max_valence + 1), dtype=np.float32)
    ids = np.arange(1, valence + 1)
    adj[0, ids] = 1.0
    adj[ids, 0] = 1.0
    nxt = np.roll(ids, -1)
    adj[ids, nxt] = 1.0
    adj[nxt, ids] = 1.0
    return adj


def _cross2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _guarded_triangles(xy: np.ndarray, triangles: np.ndarray, is_free: np.ndarray) -> np.ndarray:
    touches_free = is_free[triangles[:, 0]] | is_free[triangles[:, 1]] | is_free[triangles[:, 2]]
    tri_pts = xy[triangles]
    det = (tri_pts[:, 1, 0] - tri_pts[:, 0, 0]) * (tri_pts[:, 2, 1] - tri_pts[:, 0, 1]) - (
        tri_pts[:, 1, 1] - tri_pts[:, 0, 1]
    ) * (tri_pts[:, 2, 0] - tri_pts[:, 0, 0])
    return triangles[touches_free & np.isfinite(det) & (det > 0.0)]


def run_model_smoothing(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    is_free: np.ndarray,
    *,
    method: str,
    scheme: str,
    device: str,
    precision: str,
    num_threads: int,
    outer: int,
    weights_path: str | Path,
) -> int:
    """Run model smoothing in place on an FP64 working array. Returns eligible vertex count."""
    target_device, model_dtype, model, kind, max_valence = prepare_model(
        method, device, precision, weights_path
    )
    centers_list, rings_list = _build_closed_rings(triangles, is_free, max_valence)
    eligible = len(centers_list)
    if eligible == 0:
        return 0

    prev_threads = torch.get_num_threads()
    prev_matmul_precision = None
    prev_cudnn_tf32 = None
    try:
        if target_device.type == "cpu" and num_threads > 0:
            torch.set_num_threads(num_threads)
        if precision == "fp32":
            prev_matmul_precision = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            if hasattr(torch.backends, "cudnn"):
                prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
                torch.backends.cudnn.allow_tf32 = False

        with torch.no_grad():
            if scheme == "jacobi":
                _run_jacobi(
                    coordinates, triangles, is_free, centers_list, rings_list,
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
        if target_device.type == "cpu" and num_threads > 0:
            torch.set_num_threads(prev_threads)

    return eligible


def _run_jacobi(
    coordinates: np.ndarray,
    triangles: np.ndarray,
    is_free: np.ndarray,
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

    adjs = None
    if kind == "gnn":
        adj_lut = {v: _make_gcn_adj(v, max_valence) for v in set(valences)}
        adj_np = np.stack([adj_lut[v] for v in valences], axis=0)
        adjs = torch.as_tensor(adj_np, dtype=model_dtype, device=device)

    guarded_np = _guarded_triangles(coordinates[:, :2], triangles, is_free)
    guarded = torch.as_tensor(guarded_np, dtype=torch.long, device=device)

    for _ in range(outer):
        ring_xy = xy[rings]  # (B, W, 2), float64
        lower = ring_xy.amin(dim=1)
        scale = (ring_xy.amax(dim=1) - lower).amax(dim=-1)
        ok_scale = torch.isfinite(scale) & (scale > 0.0)
        inv_scale = torch.where(ok_scale, 1.0 / scale.clamp(min=1e-300), 0.0)
        norm_ring = torch.where(
            valid.unsqueeze(-1),
            (ring_xy - lower.unsqueeze(1)) * inv_scale[:, None, None],
            0.0,
        )

        if kind == "dual_mlp":
            pred = model(norm_ring.flatten(1).to(model_dtype), val_col).to(torch.float64)
        elif kind == "cnn":
            pred = model(norm_ring.to(model_dtype)).to(torch.float64)
        else:
            centroid = norm_ring.sum(dim=1) / val_i64.to(torch.float64).unsqueeze(1)
            gcn_in = torch.cat((centroid.unsqueeze(1), norm_ring), dim=1).to(model_dtype)
            pred = model(gcn_in, adjs).to(torch.float64)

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

    # Copying back to CPU synchronizes CUDA work before returning.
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
    adj_lut = (
        {v: torch.as_tensor(_make_gcn_adj(v, max_valence), dtype=model_dtype).unsqueeze(0) for v in {len(r) for r in rings_list}}
        if kind == "gnn"
        else None
    )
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

            if kind == "dual_mlp":
                pred = model(norm_t.flatten(1), val_lut[val])
            elif kind == "cnn":
                pred = model(norm_t)
            else:
                centroid = torch.from_numpy(buf[0, :val].mean(axis=0, keepdims=True)).unsqueeze(0).to(dtype=model_dtype)
                pred = model(torch.cat((centroid, norm_t), dim=1), adj_lut[val])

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
