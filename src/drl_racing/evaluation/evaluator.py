from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from drl_racing.envs import make_vec_env
from drl_racing.evaluation.metrics import summarize_episodes
from drl_racing.json_utils import to_python_types


def infer_output_dir(model_path: str | Path) -> Path:
    model_path = Path(model_path).resolve()

    if model_path.parent.name == "models":
        return model_path.parent.parent / "eval"
    if model_path.parent.name == "checkpoints" and model_path.parent.parent.name == "models":
        return model_path.parent.parent.parent / "eval"
    return model_path.parent / "eval"


def evaluate_model(
    config: dict[str, Any],
    model_path: str | Path,
    output_dir: str | Path | None = None,
    episodes: int | None = None,
    seed: int | None = None,
    render: bool = False,
) -> dict[str, Any]:
    model_path = Path(model_path).resolve()
    output_dir = Path(output_dir) if output_dir else infer_output_dir(model_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg = config["experiment"]
    env_cfg = config["env"]
    eval_cfg = config["eval"]

    eval_seed = int(seed if seed is not None else exp_cfg["seed"] + 20_000)
    n_eval_episodes = int(episodes or eval_cfg.get("n_eval_episodes", 10))
    frame_stack = int(env_cfg.get("frame_stack", 1))

    render_mode = None
    if render:
        render_mode = "human"

    env = make_vec_env(
        env_id=env_cfg["id"],
        n_envs=1,
        seed=eval_seed,
        render_mode=render_mode,
        frame_stack=frame_stack,
        vec_monitor_path=output_dir / "eval_monitor.csv",
        env_kwargs=env_cfg.get("kwargs"),
        offroad_config=env_cfg.get("offroad_penalty"),
    )

    try:
        model = PPO.load(str(model_path), device=exp_cfg.get("device", "auto"))
        episode_rewards, episode_lengths = evaluate_policy(
            model,
            env,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            render=render,
            return_episode_rewards=True,
        )

        summary = summarize_episodes(episode_rewards, episode_lengths)
        summary.update(
            {
                "model_path": str(model_path),
                "seed": eval_seed,
                "deterministic": True,
                "frame_stack": frame_stack,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        )

        summary_path = output_dir / f"eval_summary_{datetime.now():%Y%m%d_%H%M%S}.json"
        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(to_python_types(summary), file, indent=2, ensure_ascii=False)

        summary["summary_path"] = str(summary_path)
        return to_python_types(summary)
    finally:
        env.close()
