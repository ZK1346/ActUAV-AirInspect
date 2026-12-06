"""
滑动窗口质量门控（论文：可达性 / 可执行性解耦，抗单帧抖动）。

- g_TE: Target→Evidence，近场稳定 + 面积比 + 置信度
- g_qual: Evidence 质量，清晰度 + 目标居中
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Optional, Tuple, Any, List

import numpy as np
from utils.logger import get_logger

logger = get_logger()


class SlidingWindowGate(ABC):
    """维护 maxlen=K 的布尔队列，仅当「达标帧比例 ≥ pass_ratio」时 is_passed() 为真。"""

    def __init__(self, window_size: int, pass_ratio: float) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not 0.0 < pass_ratio <= 1.0:
            raise ValueError("pass_ratio must be in (0, 1]")
        self.window_size = int(window_size)
        self.pass_ratio = float(pass_ratio)
        self._frames: Deque[bool] = deque(maxlen=self.window_size)

    def push(self, ok: bool) -> None:
        self._frames.append(bool(ok))

    def reset(self) -> None:
        self._frames.clear()

    def is_passed(self) -> bool:
        if len(self._frames) < self.window_size:
            return False
        n = len(self._frames)
        good = sum(1 for x in self._frames if x)
        return (good / n) >= self.pass_ratio

    @abstractmethod
    def observe_frame(self, *args, **kwargs) -> None:
        """子类实现：从传感器数据计算本帧是否达标并 push。"""


class TargetToEvidenceGate(SlidingWindowGate):
    """
    g_TE：连续 K 帧满足「低速悬停稳定 + 近场面积比 + 置信度」才允许进入 E 阶段。

    输入：速度矢量 (3,)、best_bbox 面积比 area_ratio、置信度 conf。
    """

    def __init__(
        self,
        window_size: int = 5,
        pass_ratio: float = 0.8,
        velocity_stable_thresh: float = 0.25,
        area_ratio_near_thresh: float = 0.02,
        conf_thresh: float = 0.08,
    ) -> None:
        super().__init__(window_size, pass_ratio)
        self.velocity_stable_thresh = float(velocity_stable_thresh)
        self.area_ratio_near_thresh = float(area_ratio_near_thresh)
        self.conf_thresh = float(conf_thresh)

    def observe_frame(
        self,
        velocity_world: np.ndarray,
        area_ratio: float,
        conf: float,
    ) -> None:
        v = np.asarray(velocity_world, dtype=float).reshape(-1)
        if v.size < 3:
            v = np.pad(v, (0, max(0, 3 - v.size)))
        speed = float(np.linalg.norm(v))
        stable = speed < self.velocity_stable_thresh
        near = float(area_ratio) > self.area_ratio_near_thresh
        confident = float(conf) > self.conf_thresh or (near and float(conf) > 0.04)
        logger.info(
            "[g_TE] stable=%s near=%s confident=%s speed=%.3f area_ratio=%.5f conf=%.3f",
            stable,
            near,
            confident,
            speed,
            float(area_ratio),
            float(conf),
        )
        self.push(stable and near and confident)


class EvidenceQualityGate(SlidingWindowGate):
    """
    g_qual：连续 K 帧「清晰度足够 + 目标足够居中」才允许触发 VLM。

    - sharpness: 可用拉普拉斯方差等，由调用方计算后传入
    - center_offset: 建议为归一化偏移度量，例如 |cx-0.5|+|cy-0.5|（越小越居中）
    """

    def __init__(
        self,
        window_size: int = 3,
        pass_ratio: float = 1.0,
        sharpness_min: float = 50.0,
        max_center_offset: float = 0.18,
    ) -> None:
        super().__init__(window_size, pass_ratio)
        self.sharpness_min = float(sharpness_min)
        self.max_center_offset = float(max_center_offset)

    def observe_frame(self, sharpness: float, center_offset: float) -> None:
        ok = float(sharpness) >= self.sharpness_min and float(center_offset) <= self.max_center_offset
        self.push(ok)


def laplacian_sharpness_gray(gray: np.ndarray) -> float:
    """简单图像清晰度：拉普拉斯响应方差（灰度图，纯 numpy）。"""
    g = np.asarray(gray, dtype=np.float32)
    if g.ndim == 3:
        g = g[:, :, 0]
    if g.size < 9:
        return 0.0
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    h, w = g.shape
    acc = []
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            patch = g[i - 1 : i + 2, j - 1 : j + 2]
            acc.append(float(np.sum(k * patch)))
    if not acc:
        return 0.0
    a = np.array(acc, dtype=np.float32)
    return float(np.var(a))


def bbox_center_offset_norm(xyxy, image_shape) -> float:
    """归一化中心偏移：L1 距离到图像中心，0 为完美居中。"""
    x1, y1, x2, y2 = [float(t) for t in xyxy]
    h, w = int(image_shape[0]), int(image_shape[1])
    if w <= 0 or h <= 0:
        return 1.0
    cx = 0.5 * (x1 + x2) / w
    cy = 0.5 * (y1 + y2) / h
    return abs(cx - 0.5) + abs(cy - 0.5)

