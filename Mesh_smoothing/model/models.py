import torch
from torch import nn

def normalize_box(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale each [N, D] point set into a unit-span bounding box."""
    minimum = points.amin(dim=1, keepdim=True)
    maximum = points.amax(dim=1, keepdim=True)
    scale = (maximum - minimum).amax(dim=2, keepdim=True)
    scale = torch.where(scale > 0, scale, 1.0)
    return (points - minimum) / scale, minimum.squeeze(1), scale.squeeze(1)

class DualMLP(nn.Module):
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

    def forward(self, ring: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        batch, n, _ = ring.shape
        points, minimum, scale = normalize_box(ring)

        coordinates = ring.new_zeros(batch, self.coordinate_width)
        coordinates[:, : 2 * n] = points.flatten(1)
        valence = ring.new_full((batch, 1), n)

        hg = self.geo_mlp(coordinates)
        ht = self.topo_mlp(valence)
        position = self.decoder(torch.cat((hg, ht), dim=1))
        return position * scale + minimum

class CNNS(nn.Module):
    def __init__(self, dim: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(dim, 64),
            nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 1024),
            nn.LayerNorm(1024), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, dim),
        )

    def forward(self, ring: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        points, minimum, scale = normalize_box(ring)
        pooled = self.features(points).amax(dim=1)
        return self.head(pooled) * scale + minimum

class EdgeCNNS(nn.Module):
    def __init__(self, dim: int = 2):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Linear(2 * dim, 32), nn.LayerNorm(32), nn.LeakyReLU(0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Linear(64, 32), nn.LayerNorm(32), nn.LeakyReLU(0.2),
        )
        self.conv3 = nn.Sequential(
            nn.Linear(64, 64), nn.LayerNorm(64), nn.LeakyReLU(0.2),
        )
        self.conv4 = nn.Sequential(
            nn.Linear(128, 64), nn.LayerNorm(64), nn.LeakyReLU(0.2),
        )
        self.conv5 = nn.Sequential(
            nn.Linear(128, 64), nn.LayerNorm(64), nn.LeakyReLU(0.2),
        )
        self.fuse = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.LeakyReLU(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, dim),
        )

    def _ring_edges(self, x: torch.Tensor) -> torch.Tensor:
        prev_edge = torch.cat((x, torch.roll(x, shifts=1, dims=1) - x), dim=-1)
        next_edge = torch.cat((x, torch.roll(x, shifts=-1, dims=1) - x), dim=-1)
        return torch.stack((prev_edge, next_edge), dim=2)

    def forward(self, ring: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        points, minimum, scale = normalize_box(ring)
        h1 = self.conv1(self._ring_edges(points)).amax(dim=2)
        h2 = self.conv2(self._ring_edges(h1)).amax(dim=2)
        h3 = self.conv3(self._ring_edges(h2)).amax(dim=2)
        h4 = self.conv4(self._ring_edges(h3)).amax(dim=2)
        h5 = self.conv5(self._ring_edges(h4)).amax(dim=2)
        feat = self.fuse(torch.cat((h1, h2, h3, h4, h5), dim=-1))
        pooled = torch.cat((feat.amax(dim=1), feat.mean(dim=1)), dim=-1)
        return self.head(pooled) * scale + minimum



MODELS = {
    "dual_mlp": DualMLP,
    "cnns": CNNS,
    "edge_cnns": EdgeCNNS,
}

MODEL_DIRS = {
    "dual_mlp": "Dual_MLP",
    "cnns": "CNNS",
    "edge_cnns": "Edge_cnns",
}
