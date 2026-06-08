from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import yaml


REQUIRED_TOP_LEVEL_KEYS = {"project", "experiment", "env", "algo", "eval"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must define a YAML mapping: {config_path}")

    missing = REQUIRED_TOP_LEVEL_KEYS.difference(config)
    if missing:
        raise ValueError(f"Config file is missing required sections: {sorted(missing)}")

    return config


def save_config_copy(config_path: str | Path, destination_dir: str | Path) -> Path:
    source = Path(config_path)
    destination = Path(destination_dir) / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination

