import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import BatchSampler, DataLoader, Dataset, SubsetRandomSampler, random_split
import yaml

if __name__ == "__main__" and not __package__:
    # Make the project package importable when running this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Mesh_smoothing.model.models import MODEL_DIRS, MODELS


class MeshDataset(Dataset):
    def __init__(self, path):
        with np.load(path) as data:
            self.points = torch.tensor(data["ring_points"], dtype=torch.float32)
            self.offsets = torch.tensor(data["ring_offsets"], dtype=torch.long)
            self.valence = torch.tensor(data["valence"], dtype=torch.long)
            self.adj = torch.tensor(data["adj"], dtype=torch.bool)
            self.target = torch.tensor(data["target"], dtype=torch.float32)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        start, end = self.offsets[index : index + 2]
        size = end - start + 1  # include center in adjacency
        return self.points[start:end], self.adj[index, :size, :size], self.target[index]


def split_dataset(path, settings):
    dataset = MeshDataset(path)
    seed = settings["seed"]
    nval = round(len(dataset) * settings["validation_fraction"])
    ntest = round(len(dataset) * settings["test_fraction"])
    # Preserve the existing validation, test, training order in the permutation.
    validation, test, training = random_split(
        dataset,
        (nval, ntest, len(dataset) - nval - ntest),
        generator=torch.Generator().manual_seed(seed),
    )
    return training, validation, test


def make_loader(subset, settings, *, shuffle=False, generator=None):
    valence = subset.dataset.valence[subset.indices]
    batches = []
    for degree in valence.unique():
        indices = torch.where(valence == degree)[0].tolist()
        sampler = SubsetRandomSampler(indices, generator=generator) if shuffle else indices
        batches.extend(BatchSampler(sampler, settings["batch_size"], drop_last=False))

    if shuffle:
        order = SubsetRandomSampler(range(len(batches)), generator=generator)
        batches = [batches[index] for index in order]

    return DataLoader(
        subset, batch_sampler=batches, num_workers=settings.get("num_workers", 2)
    )


def run_epoch(model, loader, device, optimizer=None, *, rotation_generator=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    for ring, adj, target in loader:
        if rotation_generator is not None:
            angle = torch.rand((), generator=rotation_generator) * (2 * torch.pi)
            c, s = torch.cos(angle), torch.sin(angle)
            rotation = torch.tensor([[c, s], [-s, c]])
            ring, target = ring @ rotation, target @ rotation

        span = (ring.amax(1) - ring.amin(1)).amax(-1, keepdim=True)
        scale = torch.where(span > 0, span, 1.0)
        ring, adj, target, scale = (x.to(device) for x in (ring, adj, target, scale))
        with torch.set_grad_enabled(training):
            delta = model(ring, adj)
            loss = nn.functional.mse_loss(delta / scale, target / scale)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total += loss.detach().item() * len(ring)
        count += len(ring)
    return total / count


def plot_loss(train_losses, val_losses, best_epoch, save_path, title):
    epochs = np.arange(1, len(train_losses) + 1)
    best_val = val_losses[best_epoch - 1]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot(epochs, train_losses, label="Train MSE", color="#1f77b4", lw=1.8)
    ax.plot(epochs, val_losses, label="Val MSE", color="#ff7f0e", lw=1.8)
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
    ax.set_ylabel("Normalized MSE Loss")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def train(config):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    cfg = yaml.safe_load(config.read_text())
    name, settings = cfg["model"], cfg["training"]
    epochs = settings["epochs"]
    warmup_epochs = settings["warmup_epochs"]
    min_lr = settings["min_lr"]
    if not 0 < warmup_epochs < epochs - 1:
        raise ValueError("warmup_epochs must be positive and leave at least two cosine epochs")
    if not 0 <= min_lr <= settings["adam"]["lr"]:
        raise ValueError("min_lr must be between zero and the peak Adam learning rate")

    seed = settings["seed"]
    torch.manual_seed(seed)
    train_set, val_set, _ = split_dataset(config.parent / cfg["data"], settings)
    val_loader = make_loader(val_set, settings)
    generator = torch.Generator().manual_seed(seed)
    shuffle = settings.get("shuffle", True)
    rotation_generator = generator if settings["rotate"] else None
    model = MODELS[name]().to(device)
    print(name, sum(p.numel() for p in model.parameters()), "parameters on", device)
    optimizer = torch.optim.Adam(model.parameters(), **settings["adam"])
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    # Cosine starts at its peak and uses the floor in the last training epoch.
    cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs - 1, eta_min=min_lr)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])
    folder = config.parent / cfg["output"] / MODEL_DIRS[name]
    folder.mkdir(parents=True, exist_ok=False)
    best, best_epoch = float("inf"), 0
    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        train_loader = make_loader(train_set, settings, shuffle=shuffle, generator=generator)
        train_loss = run_epoch(
            model, train_loader, device, optimizer, rotation_generator=rotation_generator
        )
        val_loss = run_epoch(model, val_loader, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        lr = scheduler.get_last_lr()[0]
        print(f"epoch {epoch} lr {lr:.3e} train {train_loss:.7f} val {val_loss:.7f}")
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save(
                dict(model=model.state_dict(), config=cfg, epoch=epoch, val_mse=best),
                folder / "best.pt",
            )
        if epoch < epochs:
            scheduler.step()
    plot_loss(
        train_losses,
        val_losses,
        best_epoch,
        folder / "loss.png",
        title=MODEL_DIRS[name],
    )
    print(f"Best epoch {best_epoch}, validation MSE {best:.7f}")
    print(f"Saved loss plot to {folder / 'loss.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_suffix(".yaml")
    )
    train(parser.parse_args().config)
