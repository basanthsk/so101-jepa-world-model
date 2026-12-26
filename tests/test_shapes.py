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
