"""爬升管理（精简版补全：不主动爬升）。"""

from __future__ import annotations

from typing import Any, Dict, Optional


class ClimbManager:
    def __init__(self, avoidance_cfg: Dict):
        self.cfg = avoidance_cfg or {}
        self.safe_altitude = float(avoidance_cfg.get("safe_altitude", 10.0))

    def reset(self) -> None:
        pass

    def check_climb_status(self, current_pos, api, velocity_lock) -> Optional[str]:
        return None

    def can_try_climb(self) -> bool:
        return False

    def start_climb(self, current_height, api, velocity_lock) -> bool:
        return False
