"""全局路径跟踪（精简版补全：默认不跟路径）。"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import numpy as np


class PathTracker:
    def __init__(self, apf_planner, safety_filter, velocity_applier: Callable):
        self.apf_planner = apf_planner
        self.safety_filter = safety_filter
        self.velocity_applier = velocity_applier
        self.following = False
        self.global_path: Optional[List[np.ndarray]] = None
        self.global_path_index = 0

    def set_path(self, initial_path, current_pos_array) -> None:
        if initial_path and len(initial_path) > 0:
            self.global_path = [np.array(p, dtype=float) for p in initial_path]
            self.global_path_index = 0
            self.following = True
        else:
            self.reset()

    def step(self, current_pos, world_points, adaptive_speed, arrival_threshold) -> Tuple[bool, Any]:
        return False, None

    def reset(self) -> None:
        self.following = False
        self.global_path = None
        self.global_path_index = 0
