import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PPOTrackingChunk:
    executed_qpos_36: np.ndarray
    reference_qpos_36: np.ndarray
    actions: np.ndarray | None
    start_frame: int
    steps: int


def _insert_path(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def _unwrap_base_env(env: Any) -> Any:
    while hasattr(env, "base_env"):
        env = env.base_env
    return env
