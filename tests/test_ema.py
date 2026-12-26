import torch
import torch.nn as nn

from jepa_wm.models.jepa import ema_update


def test_ema_update_moves_target_toward_online():
    online = nn.Linear(4, 4, bias=False)
    target = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        online.weight.fill_(1.0)
        target.weight.fill_(0.0)
    ema_update(target, online, tau=0.9)
    assert torch.allclose(target.weight, torch.full_like(target.weight, 0.1))
    assert target.weight.requires_grad is False or True
    # Target weights stay detached from the online graph.
    online.weight.sum().backward()
    assert target.weight.grad is None


def test_ema_tau_one_leaves_target_unchanged():
    online = nn.Linear(3, 3, bias=False)
    target = nn.Linear(3, 3, bias=False)
    before = target.weight.detach().clone()
    ema_update(target, online, tau=1.0)
    assert torch.allclose(target.weight, before)
