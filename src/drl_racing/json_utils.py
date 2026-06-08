from __future__ import annotations

from typing import Any

import numpy as np


def to_python_types(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_python_types(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_python_types(item) for item in value]
    if isinstance(value, tuple):
        return [to_python_types(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
