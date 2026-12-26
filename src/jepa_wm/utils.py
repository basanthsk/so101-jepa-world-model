"""Seeding, device selection, and small tensor helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_amp_dtype(device: torch.device, amp: bool, amp_dtype: str) -> torch.dtype | None:
    if not amp or device.type != "cuda":
        return None
    if amp_dtype == "fp32":
        return None
    if amp_dtype == "bf16":
        return torch.bfloat16
    if amp_dtype == "fp16":
        return torch.float16
    # auto: bf16 on Ampere+ (A100, L4), fp16 on T4.
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    params = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def effective_rank(embeddings: torch.Tensor) -> float:
    """Entropy-based effective rank of a [N, D] embedding matrix."""
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        return 0.0
    x = embeddings.float()
    x = x - x.mean(dim=0, keepdim=True)
    # Singular values of the covariance via SVD of the centered matrix.
    try:
        singular = torch.linalg.svdvals(x)
    except RuntimeError:
        return 0.0
    power = singular.clamp_min(0).square()
    total = power.sum()
    if total <= 0:
        return 0.0
    probs = power / total
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    return float(entropy.exp().item())
