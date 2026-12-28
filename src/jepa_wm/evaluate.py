"""Evaluation: horizon error, collapse diagnostics, linear probe, optional planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from jepa_wm.checkpoint import latest_checkpoint, load_checkpoint
from jepa_wm.config import ExperimentConfig
from jepa_wm.data import Normalizer, build_datasets, make_loader
from jepa_wm.losses import collapse_stats
from jepa_wm.metrics import action_gain, action_gain_per_horizon, mse_per_horizon, shuffle_actions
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
    online, target, visual, states, actions, images = [], [], [], [], [], []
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
        images.append(batch["images"][:, 0, 0].cpu())
    return {
        "online": torch.cat(online, dim=0),
        "target": torch.cat(target, dim=0),
        "visual": torch.cat(visual, dim=0),
        "state": torch.cat(states, dim=0),
        "action": torch.cat(actions, dim=0),
        "image": torch.cat(images, dim=0),
    }


@torch.no_grad()
def horizon_errors(model: JEPAWorldModel, tensors: dict[str, torch.Tensor], device: torch.device) -> dict[str, list[float]]:
    model.eval()
    online = tensors["online"].to(device)
    target = tensors["target"].to(device)
    state = tensors["state"].to(device)
    action = tensors["action"].to(device)
    horizon = action.shape[1]
    state0 = state[:, 0]
    pred = model.rollout(online[:, 0], action, state0, use_actions=True)
    no_action = model.rollout(online[:, 0], action, state0, use_actions=False)
    shuffled = model.rollout(online[:, 0], shuffle_actions(action), state0, use_actions=True)
    copy_last = online[:, :1].expand_as(pred)
    target_future = target[:, 1:]
    model_err = mse_per_horizon(pred, target_future)
    no_action_err = mse_per_horizon(no_action, target_future)
    copy_err = mse_per_horizon(copy_last, target_future)
    shuffled_err = mse_per_horizon(shuffled, target_future)
    return {
        "model": model_err,
        "copy_last": copy_err,
        "no_action": no_action_err,
        "shuffled_action": shuffled_err,
        "action_gain": action_gain_per_horizon(model_err, no_action_err),
        "action_gain_vs_copy_last": action_gain_per_horizon(model_err, copy_err),
        "action_gain_vs_shuffled": action_gain_per_horizon(model_err, shuffled_err),
        "mean_action_gain": action_gain(
            float(sum(model_err) / len(model_err)),
            float(sum(no_action_err) / len(no_action_err)),
        ),
        "horizon": list(range(1, horizon + 1)),
    }


def _plot_horizon(errors: dict[str, list[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    xs = errors["horizon"]
    ax.plot(xs, errors["model"], marker="o", label="action-conditioned JEPA")
    ax.plot(xs, errors["copy_last"], marker="s", label="copy last latent")
    ax.plot(xs, errors["no_action"], marker="^", label="no-action predictor")
    if "shuffled_action" in errors:
        ax.plot(xs, errors["shuffled_action"], marker="x", label="shuffled actions")
    ax.set_xlabel("Rollout horizon (model steps)")
    ax.set_ylabel("Latent MSE vs EMA target")
    ax.set_title("Latent prediction error vs horizon")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _pca_2d(z: torch.Tensor) -> torch.Tensor:
    x = z.float()
    x = x - x.mean(dim=0, keepdim=True)
    # Economy SVD is enough for a 2-D scatter of held-out embeddings.
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return x @ vh[:2].T


def _plot_latent_pca(z: torch.Tensor, path: Path) -> None:
    coords = _pca_2d(z).cpu()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=torch.arange(coords.shape[0]), cmap="viridis", s=12)
    fig.colorbar(sc, ax=ax, label="eval window index")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Held-out latent PCA")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_nearest_neighbors(images: torch.Tensor, z: torch.Tensor, path: Path, n_queries: int = 4) -> None:
    """Show each query frame and its nearest held-out latent neighbor."""
    n = min(n_queries, images.shape[0])
    if n < 2:
        return
    z = F.normalize(z.float(), dim=-1)
    sim = z @ z.T
    sim.fill_diagonal_(-1.0)
    nn_idx = sim.argmax(dim=1)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.4))
    if n == 1:
        axes = axes.reshape(2, 1)
    for col in range(n):
        query = images[col].permute(1, 2, 0).clamp(0, 1).numpy()
        neigh = images[int(nn_idx[col])].permute(1, 2, 0).clamp(0, 1).numpy()
        axes[0, col].imshow(query)
        axes[0, col].set_title(f"query {col}")
        axes[0, col].axis("off")
        axes[1, col].imshow(neigh)
        axes[1, col].set_title(f"nn {int(nn_idx[col])}")
        axes[1, col].axis("off")
    fig.suptitle("Latent nearest neighbors")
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
    # Eval windows are stored in episode order. The first batches are adjacent
    # frames, which makes collapse stats look worse than the held-out set.
    # Score evenly spaced windows instead.
    n_keep = min(len(eval_ds), max(1, cfg.eval.max_batches * cfg.eval.batch_size))
    if n_keep < len(eval_ds):
        indices = torch.linspace(0, len(eval_ds) - 1, steps=n_keep).round().long().unique().tolist()
        eval_view = Subset(eval_ds, indices)
    else:
        eval_view = eval_ds
    loader = make_loader(eval_view, cfg.eval.batch_size, shuffle=False, num_workers=cfg.data.num_workers)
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
    _plot_latent_pca(flat_z, out_dir / "latent_pca.png")
    if "image" in tensors:
        _plot_nearest_neighbors(tensors["image"], flat_z, out_dir / "latent_nn.png")

    planning_result: dict[str, Any] | None = None
    if cfg.eval.planning:
        planning_result = _run_planning(cfg, model, eval_ds, normalizer, device, out_dir)

    report = {
        "checkpoint": meta["checkpoint"],
        "step": meta["step"],
        "n_eval_windows_used": int(tensors["online"].shape[0]),
        "horizon_mse": errors,
        "action_gain": errors["action_gain"],
        "mean_action_gain": errors["mean_action_gain"],
        "collapse": collapse,
        "linear_probe_state": probe,
        "planning": planning_result,
        "results_table": _results_table(errors),
        "notes": [
            "Horizon MSE compares predicted latents to the EMA target encoder.",
            "copy_last repeats the current online latent.",
            "no_action uses a separately trained predictor that never sees actions.",
            "shuffled_action rolls the same model with another window's action sequence.",
            "action_gain = (no_action_error - pred_error) / no_action_error at each horizon.",
            "The predictor sees start proprioception only. Future ground-truth state is not an input.",
            "Planning is experimental and scores latent distance, not task success, unless gym-pusht is installed.",
            "The linear probe maps the visual embedding (before state fusion) to robot state.",
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(_format_results_table(errors))
    print(json.dumps(report, indent=2))
    return report


def _results_table(errors: dict[str, list[float]]) -> list[dict[str, float]]:
    rows = []
    for i, horizon in enumerate(errors["horizon"]):
        rows.append(
            {
                "horizon": horizon,
                "pred_error": errors["model"][i],
                "no_action_error": errors["no_action"][i],
                "copy_last_error": errors["copy_last"][i],
                "shuffled_action_error": errors["shuffled_action"][i],
                "action_gain": errors["action_gain"][i],
            }
        )
    return rows


def _format_results_table(errors: dict[str, list[float]]) -> str:
    lines = [
        "horizon | pred error | no-action error | copy-last | shuffled actions | action gain",
        "--- | --- | --- | --- | --- | ---",
    ]
    for row in _results_table(errors):
        lines.append(
            f"{int(row['horizon'])} | {row['pred_error']:.4f} | {row['no_action_error']:.4f} | "
            f"{row['copy_last_error']:.4f} | {row['shuffled_action_error']:.4f} | {100.0 * row['action_gain']:.1f}%"
        )
    return "\n".join(lines)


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
