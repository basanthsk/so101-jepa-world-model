"""Latent prediction loss and VICReg-style collapse regularizers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth L1 between predicted and stop-grad target embeddings.

    pred/target: [B, H, D] or [B, D].
    """
    return F.smooth_l1_loss(pred, target.detach())


def variance_loss(z: torch.Tensor, target_std: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Hinge that keeps each embedding dimension's batch std above target_std."""
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return F.relu(target_std - std).mean()


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """Penalize off-diagonal covariance so dimensions do not collapse together."""
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    n, d = z.shape
    if n < 2:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / d


def collapse_stats(z: torch.Tensor) -> dict[str, float]:
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    z = z.detach().float()
    std = z.std(dim=0, unbiased=False)
    return {
        "embed_std_mean": float(std.mean().item()),
        "embed_std_min": float(std.min().item()),
        "frac_dims_std_below_0.1": float((std < 0.1).float().mean().item()),
    }
