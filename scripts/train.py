from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drl_racing.config import load_config
from drl_racing.training import train_from_config

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PPO agent on Gymnasium CarRacing.")
    parser.add_argument("--config", type=str, help="Path to a YAML config file.")
    parser.add_argument(
        "--total-timesteps",
        "--total_timesteps",
        dest="total_timesteps",
        type=int,
        default=None,
        help="Override algo.total_timesteps from the config.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional path to a previous PPO .zip model to continue training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    train_from_config(
        config=config,
        config_path=args.config,
        root_dir=ROOT_DIR,
        total_timesteps=args.total_timesteps,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
