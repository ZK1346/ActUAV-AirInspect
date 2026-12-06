"""速度安全修正（精简版补全：直通）。"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


class SafetyFilter:
    def __init__(self, avoidance_cfg: Dict):
        self.cfg = avoidance_cfg or {}

    def apply(self, v_desired, world_points, current_pos, forward_blocked: bool, max_speed: float):
        return np.asarray(v_desired, dtype=float).copy()
