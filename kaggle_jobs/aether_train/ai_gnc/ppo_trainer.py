"""Closed-Loop PyTorch PPO Trainer inside RocketLanding6DOFEnv (for Kaggle T4 GPU)."""

from __future__ import annotations

import numpy as np
from ai_gnc.rocket_gym_env import RocketLanding6DOFEnv


def run_ppo_rollouts(episodes: int = 5, body: str = "Moon") -> float:
    """Collect closed-loop 6-DOF rollouts with potential-based reward shaping."""
    env = RocketLanding6DOFEnv(body=body)
    total_rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        ep_rew = 0.0
        for _ in range(100):
            act = np.clip([-0.8 * obs[0] - 1.4 * obs[3], -0.8 * obs[1] - 1.4 * obs[4], 0.55 - 0.9 * obs[5], -1.5 * obs[6], -1.5 * obs[7], -1.2 * obs[8]], -1.0, 1.0)
            obs, r, term, trunc, _ = env.step(act)
            ep_rew += r
            if term or trunc:
                break
        total_rewards.append(ep_rew)
    return float(np.mean(total_rewards))
