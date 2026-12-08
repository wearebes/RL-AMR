import torch
from torch import nn


class GraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return torch.bmm(adj_norm, h)


class ResGCNBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.act = nn.ReLU()
        self.gcn = GraphConv(dim, dim)

    def forward(self, h: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return h + self.gcn(self.act(self.norm(h)), adj_norm)


class GCNSmoothing(nn.Module):
    """Residual GCN for 2D 1-ring patch smoothing."""

    def __init__(self, in_channels: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.encoder = GraphConv(in_channels, hidden_dim)
        self.relu = nn.ReLU()
        self.blocks = nn.ModuleList(ResGCNBlock(hidden_dim) for _ in range(2))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_channels),
        )

    @staticmethod
    def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(adj.size(-1), device=adj.device, dtype=adj.dtype)
        a_hat = adj + eye
        deg_inv_sqrt = a_hat.sum(dim=-1).clamp(min=1e-12).rsqrt()
        return deg_inv_sqrt.unsqueeze(-1) * a_hat * deg_inv_sqrt.unsqueeze(-2)

    def forward(self, coordinates: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a_norm = self.normalize_adj(adj)
        center = coordinates[:, 0, :]
        h = self.relu(self.encoder(coordinates - center.unsqueeze(1), a_norm))
        for block in self.blocks:
            h = block(h, a_norm)
        return center + self.decoder(h[:, 0, :])
