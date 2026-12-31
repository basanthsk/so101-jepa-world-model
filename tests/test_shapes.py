import torch

from jepa_wm.config import LossConfig, ModelConfig
from jepa_wm.models.jepa import JEPAWorldModel


def _batch(batch=4, horizon=3, cams=1, size=32, state_dim=2, action_dim=2):
    return {
        "images": torch.rand(batch, horizon + 1, cams, 3, size, size),
        "state": torch.randn(batch, horizon + 1, state_dim),
        "action": torch.randn(batch, horizon, action_dim),
    }


def test_forward_shapes_and_finite_loss():
    model = JEPAWorldModel(
        ModelConfig(encoder="cnn", embed_dim=32, predictor_hidden=64, cnn_channels=[8, 16]),
        LossConfig(),
        image_size=32,
        state_dim=2,
        action_dim=2,
        n_cameras=1,
    )
    out = model(_batch())
    assert out["loss"].ndim == 0
    assert torch.isfinite(out["loss"])
    assert out["online_z"].shape == (4, 4, 32)
    assert out["pred_z"].shape == (4, 3, 32)
    assert out["action_gain"].ndim == 0
    assert torch.isfinite(out["inv_dyn_loss"])
    assert torch.isfinite(out["copy_last_mse"])
    assert torch.isfinite(out["shuffled_action_mse"])


def test_rollout_loss_shapes_follow_horizon():
    horizon = 6
    model = JEPAWorldModel(
        ModelConfig(encoder="cnn", embed_dim=16, predictor_hidden=32, predictor_layers=2, cnn_channels=[8, 16]),
        LossConfig(),
        image_size=32,
        state_dim=2,
        action_dim=4,
        n_cameras=1,
    )
    batch = _batch(batch=3, horizon=horizon, action_dim=4)
    out = model(batch)
    assert out["pred_z"].shape == (3, horizon, 16)
    pred = model.rollout(out["online_z"][:, 0], batch["action"], batch["state"][:, 0], use_actions=True)
    assert pred.shape == (3, horizon, 16)
    no_action = model.rollout(out["online_z"][:, 0], batch["action"], batch["state"][:, 0], use_actions=False)
    assert no_action.shape == pred.shape


def test_rollout_does_not_read_future_proprioception():
    model = JEPAWorldModel(
        ModelConfig(encoder="cnn", embed_dim=16, predictor_hidden=32, cnn_channels=[8, 16]),
        LossConfig(),
        image_size=32,
        state_dim=2,
        action_dim=2,
        n_cameras=1,
    )
    model.eval()
    batch = _batch(batch=2, horizon=4)
    with torch.no_grad():
        z0 = model.encode_sequence(batch["images"], batch["state"])[:, 0]
        pred_a = model.rollout(z0, batch["action"], batch["state"][:, 0])
        changed = batch["state"].clone()
        changed[:, 1:] = changed[:, 1:] + 5.0
        z0_changed = model.encode_sequence(batch["images"], changed)[:, 0]
        pred_b = model.rollout(z0_changed, batch["action"], changed[:, 0])
    assert torch.allclose(z0, z0_changed)
    assert torch.allclose(pred_a, pred_b)


def test_changing_actions_changes_the_rollout():
    model = JEPAWorldModel(
        ModelConfig(encoder="cnn", embed_dim=16, predictor_hidden=32, cnn_channels=[8, 16]),
        LossConfig(),
        image_size=32,
        state_dim=2,
        action_dim=2,
        n_cameras=1,
    )
    model.eval()
    batch = _batch(batch=2, horizon=3)
    with torch.no_grad():
        z0 = model.encode_sequence(batch["images"], batch["state"])[:, 0]
        pred = model.rollout(z0, batch["action"], batch["state"][:, 0])
        other = model.rollout(z0, batch["action"] + 1.5, batch["state"][:, 0])
    assert not torch.allclose(pred, other)


def test_multicamera_vit_tiny_shapes():
    model = JEPAWorldModel(
        ModelConfig(
            encoder="vit_tiny",
            embed_dim=32,
            predictor_hidden=64,
            vit_patch_size=8,
            vit_depth=2,
            vit_heads=4,
        ),
        LossConfig(),
        image_size=32,
        state_dim=6,
        action_dim=6,
        n_cameras=2,
    )
    out = model(_batch(batch=2, horizon=2, cams=2, size=32, state_dim=6, action_dim=6))
    assert out["pred_z"].shape == (2, 2, 32)
    assert torch.isfinite(out["loss"])
