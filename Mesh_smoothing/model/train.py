import argparse
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import lr_scheduler
from torch.utils import data

if __name__ == "__main__" and not __package__:
    # Make the project package importable when running this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Mesh_smoothing.model.models import MODEL_DIRS, MODELS


class MeshDataset(data.Dataset):
    def __init__(self, path, *, use_target=True):
        with np.load(path) as arrays:
            self.points = torch.as_tensor(arrays["ring_points"], dtype=torch.float32)
            self.offsets = torch.as_tensor(arrays["ring_offsets"], dtype=torch.long)
            self.valence = torch.as_tensor(arrays["valence"], dtype=torch.long)
            self.target = torch.as_tensor(arrays["target"], dtype=torch.float32) if use_target else None

    def __len__(self):
        return len(self.valence)

    def __getitem__(self, index):
        start, end = self.offsets[index : index + 2]
        ring = self.points[start:end]
        return (ring,) if self.target is None else (ring, self.target[index])


class TetrahedralDataset(MeshDataset):
    def __init__(self, path, *, use_edges):
        super().__init__(path)
        if self.points.shape[1] != 3:
            raise ValueError("Tetrahedral training requires 3D ring points")
        self.edges = None
        if use_edges:
            with np.load(path) as arrays:
                faces = arrays["tet_faces"]
                face_offsets = arrays["tet_offsets"]
            if not np.array_equal(np.diff(face_offsets), 2 * self.valence.numpy() - 4):
                raise ValueError("Expected closed tetrahedral 1-rings with 2 * valence - 4 faces")
            self.edge_offsets = torch.as_tensor(3 * face_offsets, dtype=torch.long)
            edges = np.empty((3 * len(faces), 2), dtype=np.int32)
            for degree in self.valence.unique().tolist():
                ids = np.flatnonzero(self.valence.numpy() == degree)
                nfaces = 2 * degree - 4
                local = faces[face_offsets[ids, None] + np.arange(nfaces)]
                first = local.reshape(len(ids), -1)
                second = np.roll(local, -1, axis=2).reshape(len(ids), -1)
                keys = np.concatenate((degree * first + second, degree * second + first), axis=1)
                keys.sort(axis=1)
                unique = np.ones(keys.shape, dtype=bool)
                unique[:, 1:] = np.diff(keys, axis=1) != 0
                count = 3 * nfaces
                if np.any(unique.sum(axis=1) != count):
                    raise ValueError("Expected distinct oriented edge pairs on each 1-ring")
                packed = keys[unique].reshape(len(ids), count)
                offsets = 3 * face_offsets[ids, None] + np.arange(count)
                edges[offsets, 0] = packed // degree
                edges[offsets, 1] = packed % degree
            self.edges = torch.from_numpy(edges)

    def __getitem__(self, index):
        ids = torch.as_tensor(index, dtype=torch.long)
        degree = int(self.valence[ids.reshape(-1)[0]])
        ring = self.points[self.offsets[ids, None] + torch.arange(degree)]
        if self.edges is None:
            return ring, self.target[ids]
        count = 3 * (2 * degree - 4)
        edges = self.edges[self.edge_offsets[ids, None] + torch.arange(count)]
        return ring, self.target[ids], edges


def split_dataset(dataset, validation_fraction, test_fraction, seed):
    nval = round(len(dataset) * validation_fraction)
    ntest = round(len(dataset) * test_fraction)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    # Keep the original validation, held-out test, training order.
    return data.Subset(dataset, indices[nval + ntest :]), data.Subset(dataset, indices[:nval])


class ValenceBatchSampler:
    def __init__(self, subset, batch_size, generator=None):
        self.generator = generator
        self.groups = []
        valence = subset.dataset.valence[subset.indices]
        for degree in valence.unique():
            indices = torch.where(valence == degree)[0].tolist()
            sampler = indices
            if generator is not None:
                sampler = data.SubsetRandomSampler(indices, generator=generator)
            self.groups.append(data.BatchSampler(sampler, batch_size, drop_last=False))

    def __len__(self):
        return sum(map(len, self.groups))

    def __iter__(self):
        batches = [batch for group in self.groups for batch in group]
        if self.generator is None:
            yield from batches
        else:
            for index in data.SubsetRandomSampler(range(len(batches)), generator=self.generator):
                yield batches[index]


def make_loaders(path, settings, *, tetrahedral=False, use_edges=False):
    seed = settings["seed"]
    use_target = settings.get("loss", "supervised") == "supervised"
    if tetrahedral and not use_target:
        raise ValueError("Tetrahedral training uses supervised CG displacement targets")
    dataset = TetrahedralDataset(path, use_edges=use_edges) if tetrahedral else MeshDataset(path, use_target=use_target)
    train_set, val_set = split_dataset(
        dataset, settings["validation_fraction"], settings["test_fraction"], seed,
    )
    batch_size = settings["batch_size"]
    num_workers = settings.get("num_workers", 2)
    generator = torch.Generator().manual_seed(seed) if settings.get("shuffle", True) else None
    train_sampler = ValenceBatchSampler(train_set, batch_size, generator)
    val_sampler = ValenceBatchSampler(val_set, batch_size)
    if tetrahedral:
        # Each sampler item already contains a whole same-valence batch.
        return (
            data.DataLoader(train_set, batch_size=None, sampler=train_sampler, num_workers=num_workers),
            data.DataLoader(val_set, batch_size=None, sampler=val_sampler, num_workers=num_workers),
        )
    return (
        data.DataLoader(train_set, batch_sampler=train_sampler, num_workers=num_workers),
        data.DataLoader(val_set, batch_sampler=val_sampler, num_workers=num_workers),
    )


def ring_scale(ring):
    span = (ring.amax(1) - ring.amin(1)).amax(-1, keepdim=True)
    return torch.where(span > 0, span, 1.0)


def normalized_mse_loss(center, ring, target):
    scale = ring_scale(ring)
    return torch.nn.functional.mse_loss(center / scale, target / scale)


def patch_lse_quality_loss(center, ring, *, alpha):
    scale = ring_scale(ring)
    center = center / scale
    ring = ring / scale.unsqueeze(1)
    next_ring = torch.roll(ring, shifts=-1, dims=1)
    u = ring - center.unsqueeze(1)
    v = next_ring - center.unsqueeze(1)
    edge = next_ring - ring
    twice_area = u[..., 0] * edge[..., 1] - u[..., 1] * edge[..., 0]
    length2 = (u.square() + v.square() + edge.square()).sum(dim=-1)
    quality = 2.0 * math.sqrt(3.0) * twice_area / length2.clamp_min(1.0e-12)
    logits = alpha * (1.0 - quality)
    return ((torch.logsumexp(logits, dim=1) - math.log(ring.shape[1])) / alpha).mean()


def select_loss(settings):
    mode = settings.get("loss", "supervised")
    if mode == "supervised":
        return normalized_mse_loss, "val_mse", "Normalized MSE"
    if mode == "unsupervised":
        alpha = float(settings.get("quality_alpha", 50.0))
        return partial(patch_lse_quality_loss, alpha=alpha), "val_quality_loss", "LogSumExp quality loss"
    raise ValueError(f"Unknown training loss: {mode}")


def make_scheduler(optimizer, settings):
    warmup_epochs = settings["warmup_epochs"]
    warmup = lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    # Use the cosine floor in the last training epoch.
    cosine = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["epochs"] - warmup_epochs - 1, eta_min=settings["min_lr"],
    )
    return lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])


def batch_loss(model, batch, device, loss_fn, use_edges):
    ring, *targets = (tensor.to(device) for tensor in batch)
    prediction = model(ring, targets.pop()) if use_edges else model(ring)
    return loss_fn(prediction, ring, *targets), len(ring)


def train_epoch(model, loader, device, loss_fn, optimizer, *, use_edges=False):
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, size = batch_loss(model, batch, device, loss_fn, use_edges)
        loss.backward()
        optimizer.step()
        total += loss.item() * size
        count += size
    return total / count


@torch.no_grad()
def validate_epoch(model, loader, device, loss_fn, *, use_edges=False):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        loss, size = batch_loss(model, batch, device, loss_fn, use_edges)
        total += loss.item() * size
        count += size
    return total / count


def train(
    model, train_loader, val_loader, device, optimizer, scheduler, loss_fn,
    *, epochs, folder, config, loss_key, use_edges=False,
):
    folder.mkdir(parents=True, exist_ok=False)
    best, best_epoch = float("inf"), 0
    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, device, loss_fn, optimizer, use_edges=use_edges)
        val_loss = validate_epoch(model, val_loader, device, loss_fn, use_edges=use_edges)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        lr = scheduler.get_last_lr()[0]
        print(f"epoch {epoch} lr {lr:.3e} train {train_loss:.7f} val {val_loss:.7f}")
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save(
                {"model": model.state_dict(), "config": config, "epoch": epoch, loss_key: best},
                folder / "best.pt",
            )
        if epoch < epochs:
            scheduler.step()
    return train_losses, val_losses, best_epoch


def plot_loss(train_losses, val_losses, best_epoch, save_path, title, loss_name):
    try:
        from matplotlib.figure import Figure
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("Skipped loss.png because Matplotlib is unavailable.")
        return

    epochs = range(1, len(train_losses) + 1)
    best_val = val_losses[best_epoch - 1]
    fig = Figure(figsize=(7, 4.5), dpi=150)
    ax = fig.subplots()
    ax.plot(epochs, train_losses, label="Train", color="#1f77b4", lw=1.8)
    ax.plot(epochs, val_losses, label="Validation", color="#ff7f0e", lw=1.8)
    ax.axvline(
        best_epoch,
        color="red",
        linestyle="--",
        lw=1.4,
        label=f"Best epoch = {best_epoch} (val = {best_val:.2e})",
    )
    ax.scatter([best_epoch], [best_val], color="red", s=36, zorder=5)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(loss_name)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(save_path, backend="agg")
    print(f"Saved loss plot to {save_path}")


def select_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(config_path, model_name=None):
    config = yaml.safe_load(config_path.read_text())
    if model_name is not None:
        config["model"] = model_name
    name, settings = config["model"], config["training"]
    config_dir = config_path.parent

    torch.manual_seed(settings["seed"])
    device = select_device(settings.get("device", "auto"))
    tetrahedral = name in ("tet_edge_cnns", "tet_center_gnn")
    use_edges = name == "tet_edge_cnns"
    train_loader, val_loader = make_loaders(
        config_dir / config["data"], settings, tetrahedral=tetrahedral, use_edges=use_edges,
    )

    model = MODELS[name]().to(device)
    criterion, loss_key, loss_name = select_loss(settings)
    optimizer = torch.optim.Adam(model.parameters(), **settings["adam"])
    scheduler = make_scheduler(optimizer, settings)

    folder = config_dir / config["output"] / MODEL_DIRS[name]
    print(name, sum(p.numel() for p in model.parameters()), "parameters on", device)
    train_losses, val_losses, best_epoch = train(
        model, train_loader, val_loader, device, optimizer, scheduler, criterion,
        epochs=settings["epochs"], folder=folder, config=config, loss_key=loss_key, use_edges=use_edges,
    )
    print(f"Best epoch {best_epoch}, validation {loss_name} {val_losses[best_epoch - 1]:.7f}")
    plot_loss(train_losses, val_losses, best_epoch, folder / "loss.png", folder.name, loss_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".yaml"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    main(args.config, args.model)
