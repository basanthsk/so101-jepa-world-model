"""Evaluation: horizon error, collapse diagnostics, linear probe, optional planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from jepa_wm.checkpoint import latest_checkpoint, load_checkpoint
from jepa_wm.config import ExperimentConfig
from jepa_wm.data import Normalizer, build_datasets, make_loader
from jepa_wm.losses import collapse_stats
from jepa_wm.models.jepa import JEPAWorldModel
from jepa_wm.planning import cem_plan, try_pusht_env_rollout
from jepa_wm.train import build_model
from jepa_wm.utils import effective_rank, move_batch, resolve_device, seed_everything


def _ridge_probe(z: torch.Tensor, y: torch.Tensor, ridge: float) -> dict[str, float]:
    """Fit a linear map z -> y on half the rows and score the rest."""
    n = z.shape[0]
    if n < 4:
        return {"probe_r2": float("nan"), "probe_mse": float("nan")}
    split = n // 2
    z_train, z_test = z[:split], z[split:]
    y_train, y_test = y[:split], y[split:]
    ones = torch.ones(z_train.shape[0], 1)
    x = torch.cat([z_train, ones], dim=1)
    xtx = x.T @ x
    xtx = xtx + ridge * torch.eye(xtx.shape[0])
    weights = torch.linalg.solve(xtx, x.T @ y_train)
    pred = torch.cat([z_test, torch.ones(z_test.shape[0], 1)], dim=1) @ weights
    mse = torch.mean((pred - y_test) ** 2).item()
    var = torch.var(y_test, unbiased=False).clamp_min(1e-8).item()
    r2 = 1.0 - mse / var
    return {"probe_r2": float(r2), "probe_mse": float(mse)}


@torch.no_grad()
def collect_eval_tensors(
    model: JEPAWorldModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> dict[str, torch.Tensor]:
    model.eval()
    online, target, visual, states, actions = [], [], [], [], []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = move_batch(batch, device)
        z = model.encode_sequence(batch["images"], batch["state"], target=False)
        zt = model.encode_sequence(batch["images"], batch["state"], target=True)
        vis = model.encode_visual(batch["images"][:, 0])
        online.append(z.cpu())
        target.append(zt.cpu())
        visual.append(vis.cpu())
        states.append(batch["state"].cpu())
        actions.append(batch["action"].cpu())
    return {
        "online": torch.cat(online, dim=0),
        "target": torch.cat(target, dim=0),
        "visual": torch.cat(visual, dim=0),
        "state": torch.cat(states, dim=0),
        "action": torch.cat(actions, dim=0),
    }


@torch.no_grad()
def horizon_errors(model: JEPAWorldModel, tensors: dict[str, torch.Tensor], device: torch.device) -> dict[str, list[float]]:
    model.eval()
    online = tensors["online"].to(device)
    target = tensors["target"].to(device)
    state = tensors["state"].to(device)
    action = tensors["action"].to(device)
    horizon = action.shape[1]
    pred = model.rollout(online[:, 0], action, state[:, :-1], use_actions=True)
    no_action = model.rollout(online[:, 0], action, state[:, :-1], use_actions=False)
    copy_last = online[:, :1].expand_as(pred)
    target_future = target[:, 1:]
    def mse_per_h(a: torch.Tensor, b: torch.Tensor) -> list[float]:
        err = (a - b).pow(2).mean(dim=(0, 2))
        return [float(x) for x in err.cpu()]
    return {
        "model": mse_per_h(pred, target_future),
        "copy_last": mse_per_h(copy_last, target_future),
        "no_action": mse_per_h(no_action, target_future),
        "horizon": list(range(1, horizon + 1)),
    }


def _plot_horizon(errors: dict[str, list[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    xs = errors["horizon"]
    ax.plot(xs, errors["model"], marker="o", label="action-conditioned JEPA")
    ax.plot(xs, errors["copy_last"], marker="s", label="copy last latent")
    ax.plot(xs, errors["no_action"], marker="^", label="no-action predictor")
    ax.set_xlabel("Rollout horizon (model steps)")
    ax.set_ylabel("Latent MSE vs EMA target")
    ax.set_title("Latent prediction error vs horizon")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_collapse(std: torch.Tensor, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(std.cpu().numpy(), bins=30, color="#3b6ea5")
    ax.set_xlabel("Per-dimension std of online embeddings")
    ax.set_ylabel("Count")
    ax.set_title("Embedding collapse diagnostic")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def load_trained_model(cfg: ExperimentConfig, device: torch.device) -> tuple[JEPAWorldModel, dict[str, Any], Normalizer]:
    ckpt_path = latest_checkpoint(cfg.train.checkpoint_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint in {cfg.train.checkpoint_dir}")
    payload = load_checkpoint(ckpt_path, map_location=device)
    extra = payload.get("extra") or {}
    info = extra.get("info")
    if info is None:
        _, _, _, info = build_datasets(cfg.data)
    model = build_model(cfg, info, device)
    model.load_state_dict(payload["model"])
    model.eval()
    if "normalizer" in extra:
        normalizer = Normalizer.from_state_dict(extra["normalizer"])
    else:
        _, _, normalizer, _ = build_datasets(cfg.data)
    return model, {"checkpoint": str(ckpt_path), "step": payload.get("step"), "info": info}, normalizer


def evaluate(cfg: ExperimentConfig) -> dict[str, Any]:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    out_dir = Path(cfg.eval.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, eval_ds, _, info = build_datasets(cfg.data)
    loader = make_loader(eval_ds, cfg.eval.batch_size, shuffle=False, num_workers=cfg.data.num_workers)
    model, meta, normalizer = load_trained_model(cfg, device)
    tensors = collect_eval_tensors(model, loader, device, cfg.eval.max_batches)
    errors = horizon_errors(model, tensors, device)

    flat_z = tensors["online"][:, 0]
    collapse = collapse_stats(flat_z)
    collapse["effective_rank"] = effective_rank(flat_z)
    collapse["embed_dim"] = int(flat_z.shape[-1])

    # Probe the visual embedding, not the fused latent. The fused latent already
    # receives proprioceptive state as an input, so a probe on it would be trivial.
    probe = _ridge_probe(tensors["visual"], tensors["state"][:, 0], cfg.eval.probe_ridge)

    _plot_horizon(errors, out_dir / "horizon_error.png")
    _plot_collapse(flat_z.std(dim=0, unbiased=False), out_dir / "embedding_std.png")

    planning_result: dict[str, Any] | None = None
    if cfg.eval.planning:
        planning_result = _run_planning(cfg, model, eval_ds, normalizer, device, out_dir)

    report = {
        "checkpoint": meta["checkpoint"],
        "step": meta["step"],
        "n_eval_windows_used": int(tensors["online"].shape[0]),
        "horizon_mse": errors,
        "collapse": collapse,
        "linear_probe_state": probe,
        "planning": planning_result,
        "notes": [
            "Horizon MSE compares predicted latents to the EMA target encoder.",
            "copy_last repeats the current online latent.",
            "no_action uses a separately trained predictor that never sees actions.",
            "Planning is experimental and scores latent distance, not task success, unless gym-pusht is installed.",
            "The linear probe maps the visual embedding (before state fusion) to robot state.",
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def _run_planning(
    cfg: ExperimentConfig,
    model: JEPAWorldModel,
    eval_ds,
    normalizer: Normalizer,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    n = min(cfg.eval.planning_episodes, len(eval_ds))
    planned_costs = []
    random_costs = []
    env_results = []
    for i in range(n):
        sample = eval_ds[i]
        images = sample["images"][0:1].to(device)
        state = sample["state"][0:1].to(device)
        goal_images = sample["images"][-1:].to(device)
        goal_state = sample["state"][-1:].to(device)
        result = cem_plan(
            model,
            images,
            state,
            goal_images,
            goal_state,
            horizon=cfg.data.horizon,
            action_dim=sample["action"].shape[-1],
            iters=cfg.eval.cem_iters,
            samples=cfg.eval.cem_samples,
            elites=cfg.eval.cem_elites,
        )
        planned_costs.append(float(result["planned_cost"].mean()))
        random_costs.append(float(result["random_cost"].mean()))
        if cfg.data.repo_id == "lerobot/pusht" and cfg.data.frame_skip == 1:
            raw_actions = normalizer.denormalize_action(
                result["actions"][0, :, : normalizer.action_mean.numel()].cpu()
            )
            env_out = try_pusht_env_rollout(raw_actions, max_steps=cfg.data.horizon)
            if env_out is not None:
                env_results.append(env_out)

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.bar(["CEM plan", "random actions"], [sum(planned_costs) / n, sum(random_costs) / n], color=["#3b6ea5", "#b0b0b0"])
    ax.set_ylabel("Latent MSE to goal")
    ax.set_title("Experimental latent CEM vs random actions")
    fig.tight_layout()
    fig.savefig(out_dir / "planning_cem.png", dpi=140)
    plt.close(fig)
    return {
        "experimental": True,
        "n": n,
        "mean_planned_latent_mse": float(sum(planned_costs) / n),
        "mean_random_latent_mse": float(sum(random_costs) / n),
        "gym_pusht": env_results or None,
        "label": "EXPERIMENTAL: latent CEM toward a goal image from the same window.",
    }
