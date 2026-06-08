from __future__ import annotations

from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv


def create_ppo_model(config: dict[str, Any], env: VecEnv, seed: int) -> PPO:
    algo_cfg = config["algo"]
    exp_cfg = config["experiment"]

    return PPO(
        policy=algo_cfg["policy"],
        env=env,
        learning_rate=algo_cfg["learning_rate"],
        n_steps=algo_cfg["n_steps"],
        batch_size=algo_cfg["batch_size"],
        n_epochs=algo_cfg.get("n_epochs", 10),
        gamma=algo_cfg.get("gamma", 0.99),
        gae_lambda=algo_cfg.get("gae_lambda", 0.95),
        clip_range=algo_cfg.get("clip_range", 0.2),
        ent_coef=algo_cfg.get("ent_coef", 0.0),
        vf_coef=algo_cfg.get("vf_coef", 0.5),
        max_grad_norm=algo_cfg.get("max_grad_norm", 0.5),
        seed=seed,
        device=exp_cfg.get("device", "auto"),
        verbose=1,
    )


def load_ppo_model(model_path: str, config: dict[str, Any], env: VecEnv) -> PPO:
    return PPO.load(model_path, env=env, device=config["experiment"].get("device", "auto"))
