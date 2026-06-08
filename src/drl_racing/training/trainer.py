from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import stable_baselines3
import torch

from drl_racing.config import save_config_copy
from drl_racing.envs import make_vec_env
from drl_racing.json_utils import to_python_types
from drl_racing.paths import create_run_dir
from drl_racing.seeds import set_global_seed
from drl_racing.training.callbacks import build_callbacks
from drl_racing.training.model import create_ppo_model, load_ppo_model


def _make_training_envs(config: dict[str, Any], run_dir: Path):
    env_cfg = config["env"]
    seed = int(config["experiment"]["seed"])

    train_env = make_vec_env(
        env_id=env_cfg["id"],
        n_envs=int(env_cfg.get("n_envs", 1)),
        seed=seed,
        render_mode=env_cfg.get("train_render_mode"),
        frame_stack=int(env_cfg.get("frame_stack", 1)),
        vec_monitor_path=run_dir / "train_monitor.csv",
        env_kwargs=env_cfg.get("kwargs"),
        offroad_config=env_cfg.get("offroad_penalty"),
    )

    eval_env = make_vec_env(
        env_id=env_cfg["id"],
        n_envs=1,
        seed=seed + 10_000,
        render_mode=env_cfg.get("eval_render_mode"),
        frame_stack=int(env_cfg.get("frame_stack", 1)),
        vec_monitor_path=run_dir / "eval" / "eval_monitor.csv",
        env_kwargs=env_cfg.get("kwargs"),
        offroad_config=env_cfg.get("offroad_penalty"),
    )

    return train_env, eval_env


def train_from_config(
    config: dict[str, Any],
    config_path: str | Path,
    root_dir: str | Path,
    run_name: str | None = None,
    total_timesteps: int | None = None,
    resume_from: str | None = None,
) -> Path:
    root_dir = Path(root_dir)
    output_dir = root_dir / config["project"].get("output_dir", "runs")

    exp_cfg = config["experiment"]
    env_cfg = config["env"]
    algo_cfg = config["algo"]

    seed = int(exp_cfg["seed"])
    set_global_seed(seed, deterministic_torch=bool(exp_cfg.get("deterministic_torch", False)))

    experiment_name = run_name or exp_cfg["name"]
    run_dir = create_run_dir(output_dir, experiment_name)
    save_config_copy(config_path, run_dir)

    train_env = None
    eval_env = None

    try:
        train_env, eval_env = _make_training_envs(config, run_dir)
        callbacks = build_callbacks(config, eval_env, run_dir)

        if resume_from:
            model = load_ppo_model(resume_from, config, train_env)
            reset_num_timesteps = False
        else:
            model = create_ppo_model(
                config=config,
                env=train_env,
                seed=seed,
            )
            reset_num_timesteps = True

        steps = int(total_timesteps or algo_cfg["total_timesteps"])
        model.learn(total_timesteps=steps, callback=callbacks, reset_num_timesteps=reset_num_timesteps)

        final_model_path = run_dir / "models" / "model_final"
        model.save(final_model_path)

        best_model_path = run_dir / "models" / "best_model.zip"
        summary = {
            "run_dir": str(run_dir),
            "experiment_name": experiment_name,
            "env_id": env_cfg["id"],
            "seed": seed,
            "device": exp_cfg.get("device", "auto"),
            "n_envs": env_cfg.get("n_envs", 1),
            "frame_stack": env_cfg.get("frame_stack", 1),
            "total_timesteps_requested": steps,
            "resume_from": resume_from,
            "final_model_path": str(final_model_path.with_suffix(".zip")),
            "best_model_path": str(best_model_path) if best_model_path.exists() else None,
            "eval_log_path": str(run_dir / "eval" / "evaluations.npz"),
            "stable_baselines3_version": stable_baselines3.__version__,
            "torch_version": torch.__version__,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

        with (run_dir / "training_summary.json").open("w", encoding="utf-8") as file:
            json.dump(to_python_types(summary), file, indent=2, ensure_ascii=False)

        print(f"Training finished. Run directory: {run_dir}")
        print(f"Final model: {final_model_path.with_suffix('.zip')}")
        if best_model_path.exists():
            print(f"Best model: {best_model_path}")

        return run_dir
    finally:
        if eval_env is not None:
            eval_env.close()
        if train_env is not None:
            train_env.close()
