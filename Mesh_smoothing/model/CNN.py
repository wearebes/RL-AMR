import torch
from torch import nn


class CNNSmoothing(nn.Module):
    """Pointwise 1D CNN + global max pooling for 2D 1-ring patch smoothing."""

    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=1), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=1), nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, in_channels),
        )

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        # coordinates: (B, W, 2)
        h = self.encoder(coordinates.transpose(1, 2))
        return self.decoder(h.amax(dim=-1))
