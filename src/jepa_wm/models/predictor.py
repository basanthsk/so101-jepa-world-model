"""Action-conditioned residual predictor and a no-action baseline head."""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionConditionedPredictor(nn.Module):
    """Predict the next latent from (z_t, action_t, state_t)."""

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        state_dim: int,
        hidden: int,
        layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        in_dim = embed_dim + action_dim + state_dim
        blocks: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(max(0, layers - 1)):
            blocks.extend([nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU()])
        blocks.append(nn.Linear(hidden, embed_dim))
        self.net = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, z: torch.Tensor, action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        delta = self.net(torch.cat([z, action, state], dim=-1))
        return self.norm(z + delta)


class NoActionPredictor(nn.Module):
    """Same residual MLP without actions. Used only as an evaluation baseline."""

    def __init__(self, embed_dim: int, state_dim: int, hidden: int, layers: int) -> None:
        super().__init__()
        in_dim = embed_dim + state_dim
        blocks: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(max(0, layers - 1)):
            blocks.extend([nn.Linear(hidden, hidden), nn.GELU()])
        blocks.append(nn.Linear(hidden, embed_dim))
        self.net = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, z: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        delta = self.net(torch.cat([z, state], dim=-1))
        return self.norm(z + delta)
