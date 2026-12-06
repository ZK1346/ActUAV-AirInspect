"""障碍时重规划编排（精简版补全：不执行重规划）。"""

from __future__ import annotations

from typing import Any, Dict


class ReplanHandler:
    def __init__(
        self,
        cfg: Dict,
        replan_trigger,
        path_tracker,
        fallback_handler,
        climb_manager,
        trajectory_logger,
    ):
        self.cfg = cfg
        self.continuous_avoidance_count = 0

    def handle_obstacle_blocked(
        self,
        current_pos,
        current_goal,
        world_points,
        sensor_processor,
        api,
        velocity_lock,
        max_speed,
        arrival_threshold,
        iteration,
    ) -> Any:
        return None

    def reset_continuous_count(self) -> None:
        self.continuous_avoidance_count = 0
