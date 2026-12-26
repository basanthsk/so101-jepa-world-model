"""JEPA world model: online encoder, EMA target encoder, action-conditioned predictor."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from jepa_wm.config import LossConfig, ModelConfig
from jepa_wm.losses import covariance_loss, prediction_loss, variance_loss
from jepa_wm.models.encoder import ObservationEncoder, build_visual_encoder
from jepa_wm.models.predictor import ActionConditionedPredictor, NoActionPredictor


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    for target_param, online_param in zip(target.parameters(), online.parameters(), strict=True):
        target_param.data.mul_(tau).add_(online_param.data, alpha=1.0 - tau)
    for target_buf, online_buf in zip(target.buffers(), online.buffers(), strict=True):
        target_buf.data.copy_(online_buf.data)


class JEPAWorldModel(nn.Module):
    def __init__(
        self,
        model_cfg: ModelConfig,
        loss_cfg: LossConfig,
        *,
        image_size: int,
        state_dim: int,
        action_dim: int,
        n_cameras: int,
    ) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.loss_cfg = loss_cfg
        self.state_dim = state_dim
        self.action_dim = action_dim
        visual = build_visual_encoder(model_cfg, image_size=image_size)
        self.encoder = ObservationEncoder(visual, model_cfg.embed_dim, state_dim, n_cameras)
        self.target_encoder = copy.deepcopy(self.encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        self.predictor = ActionConditionedPredictor(
            embed_dim=model_cfg.embed_dim,
            action_dim=action_dim,
            state_dim=state_dim,
            hidden=model_cfg.predictor_hidden,
            layers=model_cfg.predictor_layers,
            dropout=model_cfg.dropout,
        )
        self.no_action_predictor = NoActionPredictor(
            embed_dim=model_cfg.embed_dim,
            state_dim=state_dim,
            hidden=model_cfg.predictor_hidden,
            layers=model_cfg.predictor_layers,
        )

    def encode(self, images: torch.Tensor, state: torch.Tensor, target: bool = False) -> torch.Tensor:
        encoder = self.target_encoder if target else self.encoder
        return encoder(images, state)

    def encode_visual(self, images: torch.Tensor) -> torch.Tensor:
        """Visual embedding before proprioceptive fusion. Used by the linear probe."""
        if images.ndim == 4:
            images = images.unsqueeze(1)
        return self.encoder.encode_visual(images)

    def encode_sequence(self, images: torch.Tensor, state: torch.Tensor, target: bool = False) -> torch.Tensor:
        """images: [B, T, Cam, C, H, W], state: [B, T, S] -> [B, T, D]."""
        b, t = images.shape[:2]
        flat_img = images.reshape(b * t, *images.shape[2:])
        flat_state = state.reshape(b * t, state.shape[-1])
        z = self.encode(flat_img, flat_state, target=target)
        return z.reshape(b, t, -1)

    def rollout(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        use_actions: bool = True,
    ) -> torch.Tensor:
        """Autoregressive latent rollout.

        z0: [B, D]
        actions: [B, H, A]
        states: [B, H, S]  # state at the current step of each transition
        returns: [B, H, D]
        """
        preds = []
        z = z0
        horizon = actions.shape[1]
        for h in range(horizon):
            if use_actions:
                z = self.predictor(z, actions[:, h], states[:, h])
            else:
                z = self.no_action_predictor(z, states[:, h])
            preds.append(z)
        return torch.stack(preds, dim=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        images = batch["images"]
        state = batch["state"]
        action = batch["action"]
        online_z = self.encode_sequence(images, state, target=False)
        with torch.no_grad():
            target_z = self.encode_sequence(images, state, target=True)
        pred = self.rollout(online_z[:, 0], action, state[:, :-1], use_actions=True)
        no_action_pred = self.rollout(online_z[:, 0].detach(), action, state[:, :-1], use_actions=False)
        target_future = target_z[:, 1:]
        pred_loss = prediction_loss(pred, target_future)
        no_action_loss = prediction_loss(no_action_pred, target_future.detach())
        var = variance_loss(online_z, target_std=self.loss_cfg.var_target)
        cov = covariance_loss(online_z)
        loss = (
            self.loss_cfg.pred_weight * pred_loss
            + self.loss_cfg.var_weight * var
            + self.loss_cfg.cov_weight * cov
            + self.loss_cfg.no_action_weight * no_action_loss
        )
        return {
            "loss": loss,
            "pred_loss": pred_loss.detach(),
            "no_action_loss": no_action_loss.detach(),
            "var_loss": var.detach(),
            "cov_loss": cov.detach(),
            "online_z": online_z.detach(),
            "pred_z": pred.detach(),
        }

    @torch.no_grad()
    def update_target(self, tau: float) -> None:
        ema_update(self.target_encoder, self.encoder, tau)
