"""A/B 阶段切换状态机（精简版补全，行为保守）。"""

from __future__ import annotations

import time
from typing import Dict


class ABTransitionState:
    def __init__(self):
        self.current_phase = "A"
        self.phase_start_time = time.time()
        self.area_ratio_big = 0.0
        self._last_detected = False
        self._last_estimated_distance = float("inf")
        self._default_a_altitude = 25.0
        self._default_a_speed = 5.0

    def update_observation(
        self, area_ratio: float, estimated_distance: float, detected: bool
    ) -> None:
        if detected and area_ratio > self.area_ratio_big:
            self.area_ratio_big = area_ratio
        self._last_detected = detected
        self._last_estimated_distance = estimated_distance

    def update_platform_state(self, avoiding: bool, yaw_rate_deg: float, height: float) -> None:
        pass

    def should_enter_B(self) -> bool:
        if self.current_phase != "A":
            return False
        if not self._last_detected:
            return False
        if self._last_estimated_distance == float("inf"):
            return False
        if self._last_estimated_distance < 55.0:
            return True
        if self.area_ratio_big >= 1e-4:
            return True
        return False

    def switch_to_phase(self, phase: str) -> None:
        self.current_phase = phase
        self.phase_start_time = time.time()
        if phase == "A":
            self.area_ratio_big = 0.0

    def get_A_phase_params(self) -> Dict[str, float]:
        return {"altitude": self._default_a_altitude, "speed": self._default_a_speed}
