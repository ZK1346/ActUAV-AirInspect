"""将 SensorCache + API 转为 APF 循环所需的 world_points（精简版补全）。"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional

import numpy as np

from api.airsim_api import AirSimAPI


class SensorProcessor:
    def __init__(self, sensor_cache, grid_mapper, normalize_pos: Callable, config=None):
        self.sensor_cache = sensor_cache
        self.grid_mapper = grid_mapper
        self._normalize_pos = normalize_pos
        self.config = config or {}

    def get_processed_data(
        self, api: AirSimAPI, velocity_lock: threading.Lock
    ) -> Optional[Dict[str, Any]]:
        try:
            with velocity_lock:
                pos = api.get_position()
            if pos is None:
                pos = self.sensor_cache.get_latest().get("position")
            if pos is None:
                return None
            current_pos = np.array(pos, dtype=float)
            sensors = self.sensor_cache.get_latest()
            # 不做坐标系精细变换：空点云时 APF 仅沿目标方向飞行；有 LiDAR 时再交给 APF
            world_points = np.zeros((0, 3), dtype=float)
            lidar = sensors.get("lidar")
            if lidar is not None and len(lidar) > 0:
                lp = np.asarray(lidar, dtype=float)
                if lp.ndim == 2 and lp.shape[1] >= 3:
                    world_points = lp[:, :3].copy()
                elif lp.size >= 3 and lp.ndim == 1:
                    world_points = lp.reshape(-1, 3).copy()
            return {
                "current_pos": current_pos,
                "world_points": world_points,
                "sensors": sensors,
            }
        except Exception:
            return None
