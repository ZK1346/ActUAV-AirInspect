"""Fallback 策略占位（精简版补全）。"""

from __future__ import annotations

from typing import Any, Dict


class FallbackHandler:
    def __init__(self, avoidance_cfg: Dict):
        self.cfg = avoidance_cfg or {}
