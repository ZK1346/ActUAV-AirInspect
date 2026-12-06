"""重规划触发（精简版补全：默认不重规划）。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class ReplanTrigger:
    def __init__(self, avoidance_cfg: Dict, astar_planner, grid_mapper):
        self.cfg = avoidance_cfg or {}
        self.astar_planner = astar_planner
        self.grid_mapper = grid_mapper
        self.use_astar = bool(astar_planner and avoidance_cfg.get("use_astar", False))
        self.replan_search_radius = float(avoidance_cfg.get("replan_search_radius", 8.0))

    def should_replan(
        self, obstacle_info, current_pos, current_goal, path_tracker, current_speed: float
    ) -> Tuple[bool, str]:
        return False, "stub"

    def trigger(self, world_points, current_pos_array, goal) -> Optional[List]:
        return None
