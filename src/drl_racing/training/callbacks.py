from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import VecEnv


def build_callbacks(config: dict[str, Any], eval_env: VecEnv, run_dir: Path):
    env_cfg = config["env"]
    eval_cfg = config["eval"]

    n_envs = int(env_cfg.get("n_envs", 1))
    eval_freq = max(int(eval_cfg.get("eval_freq", 25_000)) // max(n_envs, 1), 1)

    return EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir / "models"),
        log_path=str(run_dir / "eval"),
        eval_freq=eval_freq,
        n_eval_episodes=int(eval_cfg.get("n_eval_episodes", 10)),
        deterministic=bool(eval_cfg.get("deterministic", True)),
        render=bool(eval_cfg.get("render", False)),
        verbose=1,
    )
