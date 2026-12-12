from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MotionPlan:
    qpos_36: np.ndarray
    motion_features: np.ndarray
    fps: float
    metadata: dict[str, Any] = field(default_factory=dict)
