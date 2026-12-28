"""Action-conditioned residual predictor and a no-action baseline head.

Actions enter through FiLM at every hidden layer, after an action embedding
that is wide enough not to be drowned by the latent. The head predicts a
latent delta and adds it to the current latent. There is no LayerNorm on
that sum: normalizing the absolute latent would erase small action-dependent
changes and reward the copy-current-frame shortcut.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FiLM(nn.Module):
    """Feature-wise affine modulation from the action and start-state condition."""

    def __init__(self, cond_dim: int, hidden: int) -> None:
        super().__init__()
        self.to_scale_shift = nn.Linear(cond_dim, hidden * 2)

    def forward(self, hidden: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.to_scale_shift(cond).chunk(2, dim=-1)
        return hidden * (1.0 + scale) + shift


class FiLMBlock(nn.Module):
    def __init__(self, hidden: int, cond_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.linear = nn.Linear(hidden, hidden)
        self.film = FiLM(cond_dim, hidden)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = hidden
        hidden = self.linear(self.norm(hidden))
        hidden = self.film(hidden, cond)
        hidden = self.dropout(self.act(hidden))
        return residual + hidden


class ActionConditionedPredictor(nn.Module):
    """Predict the next latent from (z_t, action_t, state_0).

    ``state`` is the proprioception at the start of the rollout, not a future
    ground-truth state. Future state already reflects the action and would
    make the action input redundant.
    """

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
        self.action_embed = nn.Sequential(
            nn.Linear(action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.state_embed = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.input = nn.Linear(embed_dim + hidden, hidden)
        n_blocks = max(1, layers)
        self.blocks = nn.ModuleList([FiLMBlock(hidden, hidden, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.delta = nn.Linear(hidden, embed_dim)
        nn.init.normal_(self.delta.weight, std=0.02)
        nn.init.zeros_(self.delta.bias)

    def condition(self, action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.action_embed(action) + self.state_embed(state)

    def forward(self, z: torch.Tensor, action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        cond = self.condition(action, state)
        hidden = self.input(torch.cat([z, cond], dim=-1))
        for block in self.blocks:
            hidden = block(hidden, cond)
        delta = self.delta(self.out_norm(hidden))
        return z + delta


class NoActionPredictor(nn.Module):
    """Same residual FiLM stack, conditioned on start state only.

    Used as a trained evaluation baseline. It never sees actions.
    """

    def __init__(
        self,
        embed_dim: int,
        state_dim: int,
        hidden: int,
        layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.state_embed = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.input = nn.Linear(embed_dim + hidden, hidden)
        n_blocks = max(1, layers)
        self.blocks = nn.ModuleList([FiLMBlock(hidden, hidden, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.delta = nn.Linear(hidden, embed_dim)
        nn.init.normal_(self.delta.weight, std=0.02)
        nn.init.zeros_(self.delta.bias)

    def forward(self, z: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        cond = self.state_embed(state)
        hidden = self.input(torch.cat([z, cond], dim=-1))
        for block in self.blocks:
            hidden = block(hidden, cond)
        delta = self.delta(self.out_norm(hidden))
        return z + delta


class StateHead(nn.Module):
    """Linear readout of proprioceptive state from a latent."""

    def __init__(self, embed_dim: int, state_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(embed_dim, state_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class InverseDynamicsHead(nn.Module):
    """Predict the action chunk from a pair of online latents.

    This auxiliary loss forces consecutive embeddings to retain the action
    that connects them. It does not replace the latent prediction loss.
    """

    def __init__(self, embed_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        delta = z_tp1 - z_t
        return self.net(torch.cat([z_t, z_tp1, delta], dim=-1))
