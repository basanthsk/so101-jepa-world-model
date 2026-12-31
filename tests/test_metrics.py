import torch

from jepa_wm.metrics import action_gain, action_gain_per_horizon, shuffle_actions


def test_action_gain_is_relative_improvement():
    assert abs(action_gain(0.8, 1.0) - 0.2) < 1e-9
    assert action_gain(1.0, 1.0) == 0.0
    assert action_gain(1.2, 1.0) < 0.0


def test_action_gain_per_horizon_matches_scalar_formula():
    pred = [0.10, 0.20, 0.40]
    baseline = [0.20, 0.25, 0.50]
    gains = action_gain_per_horizon(pred, baseline)
    assert gains == [action_gain(p, b) for p, b in zip(pred, baseline)]
    assert gains[0] > gains[1]


def test_shuffle_actions_changes_the_batch():
    actions = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    shuffled = shuffle_actions(actions)
    assert shuffled.shape == actions.shape
    assert not torch.equal(shuffled, actions)
    # Each shuffled row is one of the original sequences.
    original = {tuple(row.reshape(-1).tolist()) for row in actions}
    for row in shuffled:
        assert tuple(row.reshape(-1).tolist()) in original
