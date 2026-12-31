"""Action-use metrics shared by training and evaluation."""

from __future__ import annotations

import torch


def action_gain(pred_error: float, baseline_error: float, eps: float = 1e-8) -> float:
    """Relative improvement of the action-conditioned error over a baseline.

    gain = (baseline - pred) / baseline. Positive means actions helped.
    """
    return float((baseline_error - pred_error) / max(baseline_error, eps))


def action_gain_per_horizon(pred: list[float], baseline: list[float]) -> list[float]:
    if len(pred) != len(baseline):
        raise ValueError("pred and baseline horizon lists must have the same length")
    return [action_gain(p, b) for p, b in zip(pred, baseline, strict=True)]


def mse_per_horizon(pred: torch.Tensor, target: torch.Tensor) -> list[float]:
    """Mean squared error at each horizon. pred/target: [B, H, D]."""
    err = (pred - target).pow(2).mean(dim=(0, 2))
    return [float(x) for x in err.detach().cpu()]


def mean_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).pow(2).mean().detach().cpu())


def shuffle_actions(actions: torch.Tensor) -> torch.Tensor:
    """Permute action sequences across the batch, keeping each sequence intact.

    A model that uses actions should get worse. If the batch has one row,
    reverse the horizon so the sequence is still wrong for that window.
    """
    if actions.shape[0] == 1:
        return actions.flip(dims=[1])
    perm = torch.randperm(actions.shape[0], device=actions.device)
    # Avoid the identity permutation when the draw happens to be sorted.
    if torch.equal(perm, torch.arange(actions.shape[0], device=actions.device)):
        perm = perm.roll(1)
    return actions[perm]
