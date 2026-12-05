from functools import partial
from typing import Any
import torch
from torch import nn

class VASONet(nn.Module):
    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def __init__(self, coordinate_width=18):
        super().__init__()
        self.coordinate_width = coordinate_width
        linear = partial(nn.Linear, dtype=torch.float32)
        self.geo_mlp = nn.Sequential(
            linear(coordinate_width, 320), nn.ReLU(), nn.Dropout(0.0064)
        )
        self.topo_mlp = nn.Sequential(
            linear(1, 32), nn.ReLU(),
            linear(32, 32), nn.ReLU(),
            linear(32, 32), nn.ReLU(),
            linear(32, 32), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            linear(352, 512), nn.ReLU(), nn.Dropout(0.0330),
            linear(512, 512), nn.ReLU(), nn.Dropout(0.0330),
            linear(512, 512), nn.ReLU(), nn.Dropout(0.0330),
            linear(512, 2)
        )
        self.apply(self.init_weights)

    def forward(self, coordinates, valence):
        x = coordinates.reshape(-1, self.coordinate_width)
        n = valence.reshape(-1, 1)

        hg = self.geo_mlp(x)
        ht = self.topo_mlp(n)

        h = torch.cat([hg, ht], dim=1)
        return self.decoder(h)

    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def __init__(self, input_points=36):
        super().__init__()
        self.coordinate_width = input_points
        linear=partial(nn.Linear, dtype=torch.float32)
        self.geo_mlp = nn.Sequential(
            linear(input_points, 320), nn.ReLU(), nn.Dropout(0.0064)
        )

        self.topo_mlp = nn.Sequential(
            linear(1, 32), nn.ReLU(),
            linear(32, 32), nn.ReLU(),
            linear(32, 32), nn.ReLU(),
            linear(32, 32), nn.ReLU()
        )

        self.decoder = nn.Sequential(
            linear(352, 512), nn.ReLU(), nn.Dropout(0.0330),
            linear(512, 512), nn.ReLU(), nn.Dropout(0.0330),
            linear(512, 512), nn.ReLU(), nn.Dropout(0.0330),
            linear(512, 2)
        )
        self.apply(self.init_weights)

    def forward(self, coordinates, valence):
        x = coordinates.reshape(-1, self.coordinate_width)
        n = valence.reshape(-1, 1)

        hg = self.geo_mlp(x)
        ht = self.topo_mlp(n)

        h = torch.cat([hg, ht], dim=1)
        return self.decoder(h)

class CNNSmoothing(nn.Module):
    max_neighbors = 20
    def __init__(self, in_channels=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=1), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=1), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=1), nn.ReLU(),
            nn.Conv1d(128, 1024, kernel_size=1), nn.ReLU(),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.decoder = nn.Sequential(
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, in_channels),
        )

    def forward(self, coordinates):
        x = coordinates.transpose(1, 2)
        padding = self.max_neighbors - x.size(-1)
        if padding < 0:
            raise ValueError(f"Expected at most {self.max_neighbors} neighbors, got {x.size(-1)}")
        if padding > 0:
            x = nn.functional.pad(x, (0, padding))
        x = self.encoder(x)
        x = self.pool(x).squeeze(-1)
        return self.decoder(x)


class GraphConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, adj_norm):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return torch.bmm(adj_norm, h)


class ResGCNBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.act = nn.ReLU()
        self.gcn = GraphConv(dim, dim)

    def forward(self, h, a_norm):
        return h + self.gcn(self.act(self.norm(h)), a_norm)


class GCNSmoothing(nn.Module):
    """Predict the displacement of node 0 from its input coordinate."""

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def __init__(self, in_channels=2, hidden_dim=128):
        super().__init__()
        self.encoder = GraphConv(in_channels, hidden_dim)
        self.relu = nn.ReLU()
        self.blocks = nn.ModuleList(ResGCNBlock(hidden_dim) for _ in range(4))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_channels),
        )
        self.apply(self.init_weights)

    @staticmethod
    def normalize_adj(adj):
        eye = torch.eye(adj.size(-1), device=adj.device, dtype=adj.dtype)
        a_hat = adj + eye
        deg_inv_sqrt = a_hat.sum(dim=-1).clamp(min=1e-12).rsqrt()
        return deg_inv_sqrt.unsqueeze(-1) * a_hat * deg_inv_sqrt.unsqueeze(-2)

    def forward(self, coordinates, adj):
        a_norm = self.normalize_adj(adj)
        center = coordinates[:, 0, :]
        rel_coords = coordinates - center.unsqueeze(1)
        h = self.relu(self.encoder(rel_coords, a_norm))
        for block in self.blocks:
            h = block(h, a_norm)
        delta = self.decoder(h[:, 0, :])
        return center + delta
