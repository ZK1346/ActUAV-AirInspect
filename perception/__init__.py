"""
Perception 层：传感器/地图处理
"""

from .obstacle_detector import ObstacleDetector, ObstacleInfo
from .quality_gates import (
    EvidenceQualityGate,
    SlidingWindowGate,
    TargetToEvidenceGate,
    laplacian_sharpness_gray,
    bbox_center_offset_norm,
)

__all__ = [
    "ObstacleDetector",
    "ObstacleInfo",
    "SlidingWindowGate",
    "TargetToEvidenceGate",
    "EvidenceQualityGate",
    "laplacian_sharpness_gray",
    "bbox_center_offset_norm",
]

