from __future__ import annotations

import statistics
from typing import Any


def summarize_episodes(
    episode_rewards: list[float],
    episode_lengths: list[int],
) -> dict[str, Any]:
    if not episode_rewards:
        raise ValueError("episode_rewards cannot be empty")
    if len(episode_rewards) != len(episode_lengths):
        raise ValueError("episode_rewards and episode_lengths must have the same length")

    rewards = [float(value) for value in episode_rewards]
    lengths = [int(value) for value in episode_lengths]

    return {
        "episodes": len(rewards),
        "mean_reward": float(statistics.fmean(rewards)),
        "std_reward": float(statistics.pstdev(rewards)) if len(rewards) > 1 else 0.0,
        "min_reward": float(min(rewards)),
        "max_reward": float(max(rewards)),
        "mean_episode_length": float(statistics.fmean(lengths)),
        "episode_rewards": rewards,
        "episode_lengths": lengths,
    }
