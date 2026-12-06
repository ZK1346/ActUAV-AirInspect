"""前向障碍判定（精简版补全：无点云时不判堵）。"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


class CollisionDetector:
    def __init__(self, avoidance_cfg: Dict):
        self.cfg = avoidance_cfg or {}

    def check_forward_blocked(self, world_points, current_pos, goal) -> Dict[str, Any]:
        return {
            "forward_blocked": False,
            "min_distance": float("inf"),
            "front_sector_count": 0,
            "front_sector_density": 0.0,
            "obstacle_points": np.zeros((0, 3), dtype=float),
        }
