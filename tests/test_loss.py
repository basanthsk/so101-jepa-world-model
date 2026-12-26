import torch

from jepa_wm.losses import covariance_loss, prediction_loss, variance_loss


def test_prediction_loss_is_zero_for_identical_tensors():
    z = torch.randn(8, 4, 16)
    assert prediction_loss(z, z).item() == 0.0


def test_prediction_loss_does_not_backprop_into_target():
    pred = torch.randn(4, 8, requires_grad=True)
    target = torch.randn(4, 8, requires_grad=True)
    loss = prediction_loss(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert target.grad is None


def test_variance_loss_is_high_when_collapsed():
    collapsed = torch.ones(32, 8)
    spread = torch.randn(32, 8) * 2
    assert variance_loss(collapsed).item() > variance_loss(spread).item()


def test_covariance_loss_penalizes_correlated_dims():
    base = torch.randn(64, 1)
    correlated = base.repeat(1, 6)
    independent = torch.randn(64, 6)
    assert covariance_loss(correlated).item() > covariance_loss(independent).item()
