from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re


def slugify(value: str) -> str:
    value = value.strip().lower().replace(" ", "_")
    value = re.sub(r"[^a-z0-9_\-.]+", "", value)
    return value or "experiment"


def create_run_dir(output_dir: str | Path, experiment_name: str) -> Path:
    output_path = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    run_name = f"{slugify(experiment_name)}_{timestamp}"
    run_dir = output_path / run_name

    for subdir in ("models", "eval"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    return run_dir
