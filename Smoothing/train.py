"""Train CNN, GCN, or VASONet smoothing models on triangular 1-ring patches."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import CNNSmoothing, GCNSmoothing, VASONet


SMOOTHING_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = SMOOTHING_DIR / "data" / "smoothing_data" / "triangular.npz"
DEFAULT_OUTPUTS = {
    "cnn": SMOOTHING_DIR / "data" / "model" / "CNN_tri.pt",
    "gcn": SMOOTHING_DIR / "data" / "model" / "GCN_tri.pt",
    "vasonet": SMOOTHING_DIR / "data" / "model" / "MLP_tri_retrain.pt",
}


def build_adjacency(valence: int, max_nodes: int) -> np.ndarray:
    """Undirected 1-ring adjacency matrix: node 0 is center, nodes 1..v are CCW ring."""
    adj = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    ring_ids = np.arange(1, valence + 1)
    adj[0, ring_ids] = 1.0
    adj[ring_ids, 0] = 1.0
    next_ids = np.roll(ring_ids, -1)
    adj[ring_ids, next_ids] = 1.0
    adj[next_ids, ring_ids] = 1.0
    return adj


def load_raw_patches(dataset_path: Path):
    """Load and bounding-box normalize raw triangular one-ring patches."""
    with np.load(dataset_path) as data:
        ring_points = data["ring_points"].astype(np.float64)
        ring_offsets = data["ring_offsets"].astype(np.int64)
        valence = data["valence"].astype(np.int64)
        targets = data["target"].astype(np.float64)
        adj = data["adj"].astype(np.float32) if "adj" in data else None

    count = len(valence)
    max_valence = int(valence.max())
    if adj is None:
        max_nodes = max_valence + 1
        lut = {v: build_adjacency(v, max_nodes) for v in np.unique(valence)}
        adj = np.stack([lut[int(v)] for v in valence], axis=0)

    rings_norm = np.zeros((count, max_valence, 2), dtype=np.float32)
    targets_norm = np.zeros((count, 2), dtype=np.float32)
    centroids_norm = np.zeros((count, 2), dtype=np.float32)

    for i in range(count):
        s, e = int(ring_offsets[i]), int(ring_offsets[i + 1])
        ring = ring_points[s:e]
        lower = ring.min(axis=0)
        scale = float(np.ptp(ring, axis=0).max())
        norm_ring = (ring - lower) / scale
        rings_norm[i, : len(ring)] = norm_ring.astype(np.float32)
        centroids_norm[i] = norm_ring.mean(axis=0).astype(np.float32)
        targets_norm[i] = ((targets[i] - lower) / scale).astype(np.float32)

    return rings_norm, centroids_norm, valence, targets_norm, adj


def cyclic_ring_order(patch_ids, valence, positions):
    """Repeat each patch for every cyclic ring start, keeping its padding fixed."""
    counts = valence[patch_ids]
    expanded_ids = np.repeat(patch_ids, counts)
    starts = np.cumsum(counts) - counts
    shifts = np.arange(len(expanded_ids)) - np.repeat(starts, counts)
    ring_lengths = valence[expanded_ids, None]
    order = np.where(positions < ring_lengths, (positions + shifts[:, None]) % ring_lengths, positions)
    return expanded_ids, order


def make_datasets(model_name: str, dataset_path: Path, seed: int):
    if model_name not in DEFAULT_OUTPUTS:
        raise ValueError(f"Unknown model: {model_name}")
    rings_norm, centroids_norm, valence, targets_norm, adj = load_raw_patches(dataset_path)
    count, max_valence, _ = rings_norm.shape

    perm = np.random.default_rng(seed).permutation(count)
    n_train = 7 * count // 10
    n_val = 2 * count // 10
    splits = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }

    if model_name == "gcn":
        max_nodes = max_valence + 1
        if (
            adj.ndim != 3
            or adj.shape[0] != count
            or adj.shape[1] != adj.shape[2]
            or adj.shape[1] < max_nodes
        ):
            raise ValueError(
                f"Expected adjacency shape ({count}, N, N) with N >= {max_nodes}, "
                f"got {adj.shape}"
            )
        # A subset can retain the adjacency width of the original dataset.
        if np.any(adj[:, max_nodes:, :]) or np.any(adj[:, :, max_nodes:]):
            raise ValueError("Adjacency has edges outside the coordinate range")
        adj = adj[:, :max_nodes, :max_nodes]

    datasets = {}
    positions = np.arange(max_valence)
    for name, patch_ids in splits.items():
        # Split patches before augmentation. Keep VASONet's existing split expansion.
        if name == "train" or model_name == "vasonet":
            patch_ids, order = cyclic_ring_order(patch_ids, valence, positions)
        else:
            order = np.broadcast_to(positions, (len(patch_ids), max_valence))

        rings = torch.from_numpy(rings_norm[patch_ids[:, None], order])
        targets = torch.from_numpy(targets_norm[patch_ids])
        if model_name == "cnn":
            datasets[name] = TensorDataset(rings, targets)
        elif model_name == "gcn":
            centers = torch.from_numpy(centroids_norm[patch_ids, None, :])
            coords = torch.cat((centers, rings), dim=1)
            # Node 0 stays first; apply the ring permutation to both graph axes.
            nodes = np.pad(order + 1, ((0, 0), (1, 0)))
            graphs = adj[patch_ids[:, None, None], nodes[:, :, None], nodes[:, None, :]]
            datasets[name] = TensorDataset(coords, torch.from_numpy(graphs), targets)
        else:
            ring_lengths = torch.from_numpy(valence[patch_ids, None].astype(np.float32))
            datasets[name] = TensorDataset(rings.flatten(1), ring_lengths, targets)

    return datasets, max_valence


def build_model(model_name: str, max_valence: int, hidden_dim: int):
    if model_name == "cnn":
        return CNNSmoothing(in_channels=2)
    if model_name == "gcn":
        return GCNSmoothing(in_channels=2, hidden_dim=hidden_dim)
    if model_name == "vasonet":
        return VASONet(coordinate_width=2 * max_valence)
    raise ValueError(f"Unknown model: {model_name}")


def epoch_mse(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            *inputs, target = (t.to(device) for t in batch)
            pred = model(*inputs)
            error = loss_fn(pred, target)
            if training:
                optimizer.zero_grad(set_to_none=True)
                error.backward()
                optimizer.step()
            total += error.item() * len(target)
    return total / len(loader.dataset)


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(args.output) if args.output else DEFAULT_OUTPUTS[args.model]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    datasets, max_valence = make_datasets(args.model, Path(args.dataset), args.seed)
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False)

    model = build_model(args.model, max_valence, args.hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | Params: {n_params:,} | Device: {device}")
    print(f"Splits: train={len(datasets['train']):,}, val={len(datasets['val']):,}, test={len(datasets['test']):,}")

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)

    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    started = perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_mse = epoch_mse(model, train_loader, loss_fn, device, optimizer=optimizer)
        val_mse = epoch_mse(model, val_loader, loss_fn, device)
        print(f"{epoch:03d}/{args.epochs} | Train {train_mse:.8f} | Val {val_mse:.8f}", flush=True)
        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), output_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break
        scheduler.step()

    elapsed = perf_counter() - started
    model.load_state_dict(torch.load(output_path, map_location=device, weights_only=True))
    best_train_mse = epoch_mse(model, train_loader, loss_fn, device)
    test_mse = epoch_mse(model, test_loader, loss_fn, device)
    print(
        f"Best epoch {best_epoch} | Train {best_train_mse:.8f} | "
        f"Val {best_val:.8f} | Test {test_mse:.8f} | Time {elapsed:.2f}s"
    )
    print(f"Saved best FP32 weights to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train mesh smoothing models (VASONet hyperparameters).")
    parser.add_argument("--model", choices=("cnn", "gcn", "vasonet"), default="gcn")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden width for GCNSmoothing")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--gamma", type=float, default=0.916)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
