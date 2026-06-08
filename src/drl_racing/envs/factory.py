from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecFrameStack, VecMonitor, VecTransposeImage
from drl_racing.envs.wrappers import OffRoadPenaltyWrapper


def _seed_spaces(env: gym.Env, seed: int) -> None:
    env.action_space.seed(seed)
    env.observation_space.seed(seed)


def _needs_transpose(env: VecEnv) -> bool:
    shape = getattr(env.observation_space, "shape", None)
    return bool(shape and len(shape) == 3 and shape[0] not in (1, 3, 4) and shape[-1] in (1, 3, 4))

def _apply_offroad_wrapper(
    env: gym.Env,
    offroad_config: dict[str, Any] | None = None,
) -> gym.Env:
    if not offroad_config:
        return env

    if not offroad_config.get("enabled", False):
        return env

    wrapper_kwargs = dict(offroad_config)
    wrapper_kwargs.pop("enabled", None)

    return OffRoadPenaltyWrapper(env, **wrapper_kwargs)


def _make_env_thunk(
    env_id: str,
    seed: int,
    rank: int,
    render_mode: str | None,
    env_kwargs: dict[str, Any] | None,
    offroad_config: dict[str, Any] | None,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env = gym.make(env_id, render_mode=render_mode, **(env_kwargs or {}))
        env = _apply_offroad_wrapper(env, offroad_config)

        env.reset(seed=seed + rank)
        _seed_spaces(env, seed + rank)
        return env

    return _init


def make_vec_env(
    env_id: str,
    n_envs: int = 1,
    seed: int = 0,
    render_mode: str | None = None,
    frame_stack: int = 1,
    vec_monitor_path: str | Path | None = None,
    env_kwargs: dict[str, Any] | None = None,
    offroad_config: dict[str, Any] | None = None,
) -> VecEnv:
    if n_envs < 1:
        raise ValueError("n_envs must be >= 1")
    if frame_stack < 1:
        raise ValueError("frame_stack must be >= 1")

    env = DummyVecEnv(
        [
            _make_env_thunk(
                env_id=env_id,
                seed=seed,
                rank=rank,
                render_mode=render_mode,
                env_kwargs=env_kwargs,
                offroad_config=offroad_config,
            )
            for rank in range(n_envs)
        ]
    )

    if vec_monitor_path is not None:
        monitor_file = Path(vec_monitor_path)
        monitor_file.parent.mkdir(parents=True, exist_ok=True)
        env = VecMonitor(env, filename=str(monitor_file))
    else:
        env = VecMonitor(env)

    if _needs_transpose(env):
        env = VecTransposeImage(env)

    if frame_stack > 1:
        env = VecFrameStack(env, n_stack=frame_stack)

    return env