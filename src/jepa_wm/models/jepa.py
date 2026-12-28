"""JEPA world model: online encoder, EMA target encoder, action-conditioned predictor."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_wm.config import LossConfig, ModelConfig
from jepa_wm.losses import covariance_loss, prediction_loss, variance_loss
from jepa_wm.metrics import action_gain, mean_mse, shuffle_actions
from jepa_wm.models.encoder import ObservationEncoder, build_visual_encoder
from jepa_wm.models.predictor import (
    ActionConditionedPredictor,
    InverseDynamicsHead,
    NoActionPredictor,
    StateHead,
)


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
            dropout=model_cfg.dropout,
        )
        self.inverse_dynamics = InverseDynamicsHead(
            embed_dim=model_cfg.embed_dim,
            action_dim=action_dim,
            hidden=model_cfg.predictor_hidden,
        )
        self.state_head = StateHead(model_cfg.embed_dim, state_dim)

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
        state0: torch.Tensor,
        use_actions: bool = True,
    ) -> torch.Tensor:
        """Autoregressive latent rollout from the start observation only.

        z0: [B, D]
        actions: [B, H, A]
        state0: [B, S] start proprioception, reused at every imagined step.
            Future ground-truth state is not an input. Passing it would leak
            the action outcome into the predictor.
        returns: [B, H, D]
        """
        if state0.ndim != 2:
            raise ValueError(f"state0 must be [B, S], got shape {tuple(state0.shape)}")
        preds = []
        z = z0
        horizon = actions.shape[1]
        for h in range(horizon):
            if use_actions:
                z = self.predictor(z, actions[:, h], state0)
            else:
                z = self.no_action_predictor(z, state0)
            preds.append(z)
        return torch.stack(preds, dim=1)

    def _inverse_dynamics_loss(self, online_z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z_t = online_z[:, :-1].reshape(-1, online_z.shape[-1])
        z_tp1 = online_z[:, 1:].reshape(-1, online_z.shape[-1])
        target_action = action.reshape(-1, action.shape[-1])
        pred_action = self.inverse_dynamics(z_t, z_tp1)
        return F.mse_loss(pred_action, target_action)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        images = batch["images"]
        state = batch["state"]
        action = batch["action"]
        state0 = state[:, 0]
        online_z = self.encode_sequence(images, state, target=False)
        with torch.no_grad():
            target_z = self.encode_sequence(images, state, target=True)
        pred = self.rollout(online_z[:, 0], action, state0, use_actions=True)
        no_action_pred = self.rollout(online_z[:, 0].detach(), action, state0, use_actions=False)
        target_future = target_z[:, 1:]
        pred_loss = prediction_loss(pred, target_future)
        no_action_loss = prediction_loss(no_action_pred, target_future.detach())
        b, t = images.shape[:2]
        prenorm = self.encoder.fuse_prenorm(
            images.reshape(b * t, *images.shape[2:]),
            state.reshape(b * t, state.shape[-1]),
        )
        # Pre-norm terms are down-weighted so collapse checks cannot dominate
        # the latent prediction loss. The LayerNormed latent keeps the main VICReg terms.
        var = variance_loss(online_z, target_std=self.loss_cfg.var_target) + 0.25 * variance_loss(
            prenorm, target_std=self.loss_cfg.var_target
        )
        cov = covariance_loss(online_z) + 0.25 * covariance_loss(prenorm)
        inv = self._inverse_dynamics_loss(online_z, action)
        shuffled_train = self.rollout(online_z[:, 0], shuffle_actions(action), state0, use_actions=True)
        shuffled_loss = prediction_loss(shuffled_train, target_future)
        # If the predictor ignores actions, true and shuffled rollouts score the same.
        # The hinge asks the true-action rollout to beat the shuffled rollout by a margin.
        contrast = torch.relu(pred_loss - shuffled_loss + self.loss_cfg.action_contrast_margin)
        visual_now = self.encode_visual(images[:, 0])
        visual_state_loss = F.smooth_l1_loss(self.state_head(visual_now), state[:, 0])
        # Next-state readout is applied to the action-conditioned rollout only.
        # Matching the future latent is not enough if that latent ignores the
        # action-dependent change in proprioception.
        next_state_loss = F.smooth_l1_loss(self.state_head(pred), state[:, 1:])
        loss = (
            self.loss_cfg.pred_weight * pred_loss
            + self.loss_cfg.var_weight * var
            + self.loss_cfg.cov_weight * cov
            + self.loss_cfg.no_action_weight * no_action_loss
            + self.loss_cfg.inv_dyn_weight * inv
            + self.loss_cfg.action_contrast_weight * contrast
            + self.loss_cfg.visual_state_weight * visual_state_loss
            + self.loss_cfg.next_state_weight * next_state_loss
        )
        with torch.no_grad():
            copy_last = online_z[:, :1].expand_as(pred)
            shuffled = self.rollout(online_z[:, 0], shuffle_actions(action), state0, use_actions=True)
            pred_mse = mean_mse(pred, target_future)
            no_action_mse = mean_mse(no_action_pred, target_future)
            copy_mse = mean_mse(copy_last, target_future)
            shuffled_mse = mean_mse(shuffled, target_future)
        return {
            "loss": loss,
            "pred_loss": pred_loss.detach(),
            "no_action_loss": no_action_loss.detach(),
            "var_loss": var.detach(),
            "cov_loss": cov.detach(),
            "inv_dyn_loss": inv.detach(),
            "action_contrast_loss": contrast.detach(),
            "visual_state_loss": visual_state_loss.detach(),
            "next_state_loss": next_state_loss.detach(),
            "pred_mse": pred.new_tensor(pred_mse),
            "no_action_mse": pred.new_tensor(no_action_mse),
            "copy_last_mse": pred.new_tensor(copy_mse),
            "shuffled_action_mse": pred.new_tensor(shuffled_mse),
            "action_gain": pred.new_tensor(action_gain(pred_mse, no_action_mse)),
            "online_z": online_z.detach(),
            "target_z": target_z.detach(),
            "pred_z": pred.detach(),
        }

    @torch.no_grad()
    def update_target(self, tau: float) -> None:
        ema_update(self.target_encoder, self.encoder, tau)
