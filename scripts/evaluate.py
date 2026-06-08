from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drl_racing.config import load_config
from drl_racing.evaluation import evaluate_model

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved PPO model.")
    parser.add_argument("--model", type=str, required=True, help="Path to a Stable-Baselines3 .zip model.")
    parser.add_argument("--config", type=str, required=True, help="Path to the YAML config used for evaluation.")
    parser.add_argument("--episodes", type=int, default=None, help="Override the number of evaluation episodes.")
    parser.add_argument("--seed", type=int, default=None, help="Override the evaluation seed.")
    parser.add_argument("--render", action="store_true", help="Show human render during evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    summary = evaluate_model(
        config=config,
        model_path=args.model,
        episodes=args.episodes,
        seed=args.seed,
        render=args.render,
    )

    print(f"Model: {summary['model_path']}")
    print(f"Episodes: {summary['episodes']}")
    print(f"Deterministic: {summary['deterministic']}")
    print(f"Mean reward: {summary['mean_reward']:.2f}")
    print(f"Std reward: {summary['std_reward']:.2f}")
    print(f"Min reward: {summary['min_reward']:.2f}")
    print(f"Max reward: {summary['max_reward']:.2f}")
    print(f"Mean episode length: {summary['mean_episode_length']:.2f}")
    print(f"Evaluation summary saved to: {summary['summary_path']}")


if __name__ == "__main__":
    main()
