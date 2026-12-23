from functools import partial

import torch
from torch import nn

def normalize_box(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """min-max normalization"""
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
    def conv(self, in_dim: int, out_dim: int):
        return nn.Sequential(
            nn.Linear(2 * in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.2),
        )

    def __init__(self, dim: int = 2):
        super().__init__()
        self.conv1 = self.conv(dim, 32)
        self.conv2 = self.conv(32, 32)
        self.conv3 = self.conv(32, 64)
        self.conv4 = self.conv(64, 64)
        self.conv5 = self.conv(64, 64)
        self.fuse = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.LeakyReLU(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, dim),
        )

    def edge_conv(self, layer: nn.Module, x: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        batch, n, channels = x.shape
        center = x.unsqueeze(2).expand(-1, -1, 2, -1)
        neighbor = x.index_select(1, neighbors).reshape(batch, n, 2, channels)
        edges = torch.cat((center, neighbor - center), dim=-1)
        return layer(edges).amax(dim=2)

    def relocate(self, points, minimum, scale, neighbors):
        h1 = self.edge_conv(self.conv1, points, neighbors)
        h2 = self.edge_conv(self.conv2, h1, neighbors)
        h3 = self.edge_conv(self.conv3, h2, neighbors)
        h4 = self.edge_conv(self.conv4, h3, neighbors)
        h5 = self.edge_conv(self.conv5, h4, neighbors)
        feat = self.fuse(torch.cat((h1, h2, h3, h4, h5), dim=-1))
        pooled = torch.cat((feat.amax(dim=1), feat.mean(dim=1)), dim=-1)
        return self.head(pooled) * scale + minimum

    def forward(self, ring: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        points, minimum, scale = normalize_box(ring)
        order = torch.arange(-1, points.shape[1] + 1, device=points.device).remainder(points.shape[1])
        neighbors = torch.stack((order[:-2], order[2:]), dim=1).reshape(-1)
        return self.relocate(points, minimum, scale, neighbors)


class TetrahedralEdgeCNNS(EdgeCNNS):
    def __init__(self):
        super().__init__(dim=3)

    def edge_conv(self, layer: nn.Module, x: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        batch, n, channels = x.shape
        source, destination = neighbors.unbind(dim=1)
        flat = x.reshape(batch * n, channels)
        center = flat.index_select(0, source)
        neighbor = flat.index_select(0, destination)
        messages = layer(torch.cat((center, neighbor - center), dim=1))
        result = messages.new_full((batch * n, messages.shape[1]), -torch.inf)
        result = result.scatter_reduce(0, source[:, None].expand_as(messages), messages, reduce="amax")
        return result.reshape(batch, n, messages.shape[1])

    def forward(self, ring: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        points, minimum, scale = normalize_box(ring)
        offsets = torch.arange(points.shape[0], device=points.device) * points.shape[1]
        neighbors = (adj + offsets[:, None, None]).reshape(-1, 2)
        return self.relocate(points, minimum, scale, neighbors)


class CenterRelocationGNN(nn.Module):
    def __init__(self, dim: int = 2):
        super().__init__()
        hidden_dim = 64
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, ring: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        # The original center is the origin in ring coordinates.
        origin = ring.new_zeros((ring.size(0), 1, ring.size(2)))
        points, _, scale = normalize_box(torch.cat((origin, ring), dim=1))
        center, neighbors = points[:, :1], points[:, 1:]
        edges = torch.cat((neighbors, center.expand_as(neighbors), neighbors - center), dim=-1)
        pooled = self.edge_mlp(edges).mean(dim=1)
        return self.decoder(torch.cat((center.squeeze(1), pooled), dim=-1)) * scale


MODELS = {
    "dual_mlp": DualMLP,
    "cnns": CNNS,
    "edge_cnns": EdgeCNNS,
    "center_gnn": CenterRelocationGNN,
    "tet_edge_cnns": TetrahedralEdgeCNNS,
    "tet_center_gnn": partial(CenterRelocationGNN, dim=3),
}

MODEL_DIRS = {
    "dual_mlp": "Dual_MLP",
    "cnns": "CNNS",
    "edge_cnns": "Edge_cnns",
    "center_gnn": "Center_GNN",
    "tet_edge_cnns": "Tet_Edge_cnns",
    "tet_center_gnn": "Tet_Center_GNN",
}
