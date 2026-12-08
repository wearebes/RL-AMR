import torch
from torch import nn


class DualMLP(nn.Module):
    """Dual-branch MLP (VASONet) for 2D 1-ring patch smoothing."""
    def __init__(self, coordinate_width: int = 18):
        super().__init__()
        self.coordinate_width = coordinate_width
        self.geo_mlp = nn.Sequential(
            nn.Linear(coordinate_width, 320), nn.ReLU(), nn.Dropout(0.0064),
        )
        self.topo_mlp = nn.Sequential(
            nn.Linear(1, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(352, 512), nn.ReLU(), nn.Dropout(0.0330),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.0330),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.0330),
            nn.Linear(512, 2),
        )

    def forward(self, coordinates: torch.Tensor, valence: torch.Tensor) -> torch.Tensor:
        hg = self.geo_mlp(coordinates.reshape(-1, self.coordinate_width))
        ht = self.topo_mlp(valence.reshape(-1, 1))
        return self.decoder(torch.cat((hg, ht), dim=1))
