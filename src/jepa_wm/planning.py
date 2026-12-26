"""Experimental latent CEM planner for PushT-style goal images.

This is a diagnostic, not a controller benchmark. It searches action sequences
that drive the predicted latent toward a goal-image latent. Closed-loop gym
rollouts run only when gym-pusht is installed.
"""

from __future__ import annotations

from typing import Any

import torch

from jepa_wm.models.jepa import JEPAWorldModel


@torch.no_grad()
def cem_plan(
    model: JEPAWorldModel,
    images: torch.Tensor,
    state: torch.Tensor,
    goal_images: torch.Tensor,
    goal_state: torch.Tensor,
    horizon: int,
    action_dim: int,
    *,
    iters: int = 4,
    samples: int = 64,
    elites: int = 8,
    action_std: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Plan a normalized action sequence with CEM in latent space.

    images/goal_images: [B, Cam, C, H, W]
    state/goal_state: [B, S]
    """
    model.eval()
    device = images.device
    batch = images.shape[0]
    z_goal = model.encode(goal_images, goal_state, target=True)
    mean = torch.zeros(batch, horizon, action_dim, device=device)
    std = torch.full_like(mean, action_std)
    best_actions = mean.clone()
    best_cost = torch.full((batch,), float("inf"), device=device)

    for _ in range(iters):
        noise = torch.randn(batch, samples, horizon, action_dim, device=device)
        candidates = mean[:, None] + std[:, None] * noise
        flat_actions = candidates.reshape(batch * samples, horizon, action_dim)
        z0 = model.encode(images, state, target=False).repeat_interleave(samples, dim=0)
        # Open-loop: reuse the start state at every predicted step. The model was
        # trained with true intermediate states; this is a known approximation.
        states = state.repeat_interleave(samples, dim=0)[:, None, :].expand(-1, horizon, -1)
        pred = model.rollout(z0, flat_actions, states, use_actions=True)
        z_final = pred[:, -1]
        cost = (z_final - z_goal.repeat_interleave(samples, dim=0)).pow(2).mean(dim=-1)
        cost = cost.reshape(batch, samples)
        elite_idx = cost.topk(elites, dim=1, largest=False).indices
        elite_actions = torch.gather(
            candidates,
            1,
            elite_idx[:, :, None, None].expand(-1, -1, horizon, action_dim),
        )
        mean = elite_actions.mean(dim=1)
        std = elite_actions.std(dim=1, unbiased=False).clamp_min(1e-3)
        min_cost, min_idx = cost.min(dim=1)
        improved = min_cost < best_cost
        chosen = torch.gather(
            candidates,
            1,
            min_idx[:, None, None, None].expand(-1, 1, horizon, action_dim),
        ).squeeze(1)
        best_actions = torch.where(improved[:, None, None], chosen, best_actions)
        best_cost = torch.minimum(best_cost, min_cost)

    z0 = model.encode(images, state, target=False)
    states = state[:, None, :].expand(-1, horizon, -1)
    planned = model.rollout(z0, best_actions, states, use_actions=True)[:, -1]
    random_actions = torch.randn_like(best_actions)
    random_final = model.rollout(z0, random_actions, states, use_actions=True)[:, -1]
    return {
        "actions": best_actions,
        "planned_cost": (planned - z_goal).pow(2).mean(dim=-1),
        "random_cost": (random_final - z_goal).pow(2).mean(dim=-1),
        "cem_cost": best_cost,
    }


def try_pusht_env_rollout(actions: torch.Tensor, max_steps: int) -> dict[str, Any] | None:
    """Optional closed-loop PushT rollout. Returns None if gym-pusht is missing."""
    try:
        import gymnasium as gym
        import gym_pusht  # noqa: F401
    except Exception:
        return None
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    obs, _ = env.reset(seed=0)
    rewards = []
    steps = min(max_steps, actions.shape[0])
    for t in range(steps):
        action = actions[t].detach().cpu().numpy()
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    env.close()
    return {"steps": len(rewards), "return": float(sum(rewards)), "max_reward": float(max(rewards) if rewards else 0.0)}
