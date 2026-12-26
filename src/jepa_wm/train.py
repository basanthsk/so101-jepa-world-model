"""Config-driven training loop with AMP, accumulation, EMA, and resume."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from jepa_wm.checkpoint import latest_checkpoint, load_checkpoint, restore_rng, save_checkpoint
from jepa_wm.config import ExperimentConfig, save_config
from jepa_wm.data import build_datasets, make_loader
from jepa_wm.losses import collapse_stats
from jepa_wm.models.jepa import JEPAWorldModel
from jepa_wm.utils import count_parameters, move_batch, resolve_amp_dtype, resolve_device, seed_everything


def _ema_tau(step: int, total: int, start: float, end: float) -> float:
    if total <= 1:
        return end
    progress = min(1.0, step / (total - 1))
    return start + (end - start) * progress


def _maybe_wandb(cfg: ExperimentConfig):
    if not cfg.train.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("train.wandb is true but wandb is not installed. pip install wandb") from exc
    wandb.init(project=cfg.train.wandb_project, name=cfg.name, config=cfg.to_dict())
    return wandb


def build_model(cfg: ExperimentConfig, info: dict[str, Any], device: torch.device) -> JEPAWorldModel:
    model = JEPAWorldModel(
        cfg.model,
        cfg.loss,
        image_size=cfg.data.image_size,
        state_dim=info["state_dim"],
        action_dim=info["chunk_action_dim"],
        n_cameras=info["n_cameras"],
    )
    return model.to(device)


def train(cfg: ExperimentConfig) -> dict[str, Any]:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    amp_dtype = resolve_amp_dtype(device, cfg.train.amp, cfg.train.amp_dtype)
    ckpt_dir = Path(cfg.train.checkpoint_dir)
    log_dir = Path(cfg.train.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, ckpt_dir / "config.yaml")

    train_ds, eval_ds, normalizer, info = build_datasets(cfg.data)
    loader = make_loader(train_ds, cfg.train.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    model = build_model(cfg, info, device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    start_step = 0
    if cfg.train.resume:
        ckpt_path = latest_checkpoint(ckpt_dir)
        if ckpt_path is not None:
            payload = load_checkpoint(ckpt_path, map_location=device)
            model.load_state_dict(payload["model"])
            optimizer.load_state_dict(payload["optimizer"])
            if scaler is not None and payload.get("scaler"):
                scaler.load_state_dict(payload["scaler"])
            restore_rng(payload.get("rng"))
            start_step = int(payload["step"])
            print(f"Resumed from {ckpt_path} at step {start_step}")

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(log_dir))
    except Exception:
        writer = None
    wandb = _maybe_wandb(cfg)

    print(
        json.dumps(
            {
                "device": str(device),
                "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
                "trainable_params": count_parameters(model, True),
                "total_params": count_parameters(model, False),
                **info,
            },
            indent=2,
        )
    )

    model.train()
    data_iter = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    last_metrics: dict[str, float] = {}
    progress = tqdm(range(start_step, cfg.train.steps), initial=start_step, total=cfg.train.steps)
    for step in progress:
        accum_metrics = []
        for _ in range(cfg.train.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(batch)
                loss = out["loss"] / cfg.train.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_metrics.append(out)

        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        tau = _ema_tau(step, cfg.train.steps, cfg.train.ema_tau, cfg.train.ema_tau_end)
        model.update_target(tau)

        metrics = {
            "loss": float(torch.stack([m["loss"].detach() for m in accum_metrics]).mean()),
            "pred_loss": float(torch.stack([m["pred_loss"] for m in accum_metrics]).mean()),
            "no_action_loss": float(torch.stack([m["no_action_loss"] for m in accum_metrics]).mean()),
            "var_loss": float(torch.stack([m["var_loss"] for m in accum_metrics]).mean()),
            "cov_loss": float(torch.stack([m["cov_loss"] for m in accum_metrics]).mean()),
            "ema_tau": tau,
        }
        metrics.update(collapse_stats(accum_metrics[-1]["online_z"]))
        last_metrics = metrics
        progress.set_postfix(loss=f"{metrics['loss']:.4f}", pred=f"{metrics['pred_loss']:.4f}")

        if (step + 1) % cfg.train.log_every == 0 or step == start_step:
            if writer is not None:
                for key, value in metrics.items():
                    writer.add_scalar(f"train/{key}", value, step + 1)
            if wandb is not None:
                wandb.log({f"train/{k}": v for k, v in metrics.items()}, step=step + 1)
            print(
                f"step {step + 1}/{cfg.train.steps} "
                f"loss={metrics['loss']:.4f} pred={metrics['pred_loss']:.4f} "
                f"std={metrics['embed_std_mean']:.3f}"
            )

        if (step + 1) % cfg.train.ckpt_every == 0 or (step + 1) == cfg.train.steps:
            extra = {"normalizer": normalizer.state_dict(), "info": info, "metrics": metrics}
            save_checkpoint(
                ckpt_dir / f"step_{step + 1:07d}.pt",
                step=step + 1,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                config=cfg.to_dict(),
                extra=extra,
            )
            save_checkpoint(
                ckpt_dir / "last.pt",
                step=step + 1,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                config=cfg.to_dict(),
                extra=extra,
            )

    elapsed = time.time() - t0
    summary = {
        "steps": cfg.train.steps,
        "elapsed_sec": elapsed,
        "device": str(device),
        "final_metrics": last_metrics,
        "checkpoint": str(ckpt_dir / "last.pt"),
        "eval_windows": len(eval_ds),
    }
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    if writer is not None:
        writer.close()
    if wandb is not None:
        wandb.finish()
    print(json.dumps(summary, indent=2))
    return summary
