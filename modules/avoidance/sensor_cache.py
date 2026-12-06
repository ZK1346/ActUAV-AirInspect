"""后台缓存位姿与 LiDAR（精简版补全，供 AvoidancePlanner 使用）。"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from api.airsim_api import AirSimAPI


class SensorCache:
    def __init__(self, api: AirSimAPI, update_rate: float = 10.0):
        self.api = api
        self._period = 1.0 / max(float(update_rate), 0.1)
        self._lock = threading.Lock()
        self._latest: Dict[str, Any] = {
            "position": None,
            "orientation": (1.0, 0.0, 0.0, 0.0),
            "lidar": None,
        }
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _poll_once(self) -> None:
        pos = None
        ori = (1.0, 0.0, 0.0, 0.0)
        lidar = None
        try:
            pos = self.api.get_position()
        except Exception:
            pass
        try:
            o = self.api.get_orientation()
            if o is not None:
                ori = o
        except Exception:
            pass
        try:
            if hasattr(self.api, "get_lidar_points"):
                lp = self.api.get_lidar_points()
                if lp is not None and len(lp) > 0:
                    lidar = np.asarray(lp, dtype=float)
        except Exception:
            pass
        with self._lock:
            self._latest["position"] = pos
            self._latest["orientation"] = ori
            self._latest["lidar"] = lidar

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            time.sleep(self._period)

    def get_latest(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest)
