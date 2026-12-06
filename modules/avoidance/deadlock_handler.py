"""死锁检测与恢复：位移停滞 + 侧向扰动注入 MinimalAvoidance APF。"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np

from utils.logger import get_logger

_logger = get_logger()


class DeadlockHandler:
    _HISTORY_LEN = 30
    _STEP_STD_STUCK_M = 0.05
    _MIN_GOAL_DIST_M = 2.0

    def __init__(self, avoidance_cfg: Dict):
        self.cfg = avoidance_cfg or {}
        self._pos_hist: deque = deque(maxlen=self._HISTORY_LEN)

    def reset(self) -> None:
        self._pos_hist.clear()

    def check_stuck(
        self,
        current_pos,
        time_since_takeoff: float,
        velocity_array,
        goal_pos=None,
    ) -> bool:
        del time_since_takeoff, velocity_array  # 预留接口，当前判定仅用位姿历史
        if goal_pos is None:
            return False
        try:
            p = np.asarray(current_pos, dtype=float).reshape(-1)[:3]
            g = np.asarray(goal_pos, dtype=float).reshape(-1)[:3]
        except (TypeError, ValueError):
            return False
        self._pos_hist.append(p.copy())
        if len(self._pos_hist) < self._HISTORY_LEN:
            return False
        dist_goal = float(np.linalg.norm(p - g))
        if dist_goal <= self._MIN_GOAL_DIST_M:
            return False
        pts = np.stack(list(self._pos_hist), axis=0)
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if len(steps) < 2:
            return False
        step_std = float(np.std(steps))
        return step_std < self._STEP_STD_STUCK_M

    def recover(
        self,
        current_pos,
        goal,
        max_speed,
        api,
        velocity_lock,
        sensor_cache,
        normalize_pos,
        minimal_avoidance=None,
    ) -> Tuple[bool, Optional[np.ndarray]]:
        del max_speed, api, velocity_lock, sensor_cache
        if minimal_avoidance is None or not hasattr(
            minimal_avoidance, "request_lateral_escape"
        ):
            _logger.warning(
                "[Deadlock] recover skipped: minimal_avoidance missing or no request_lateral_escape"
            )
            return True, None
        try:
            if normalize_pos is not None:
                cp = normalize_pos(current_pos)
                if cp is None:
                    return True, None
                cur = np.asarray(cp, dtype=float).reshape(3)
            else:
                cur = np.asarray(current_pos, dtype=float).reshape(-1)[:3]
            gl = np.asarray(goal, dtype=float).reshape(-1)[:3]
            _logger.warning("[Deadlock] Requesting lateral escape")
            minimal_avoidance.request_lateral_escape(cur, gl)
        except Exception:
            pass
        return True, None
