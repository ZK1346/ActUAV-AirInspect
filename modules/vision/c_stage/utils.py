"""
C阶段工具函数

包含纯函数工具：
- get_det_name: 统一获取检测语义名（DetectionAdapter）
- calculate_yaw_for_view: 根据视角计算目标yaw（修补点3）
- normalize_angle: 角度归一化到 [-π, π]
"""

import math
from typing import Dict, Optional


def get_det_name(detection: Dict) -> str:
    """
    统一获取检测语义名（DetectionAdapter）
    
    规则：统一检测语义名字段 det_name = (label or class_name or name or cls_text or "").lower()
    任何阶段只读 det_name，禁止各stage自行拼字段。
    
    Args:
        detection: 检测结果字典
        
    Returns:
        det_name: 统一后的语义名（小写），如果所有字段都为空则返回空字符串
    """
    det_name = (
        detection.get("label") or
        detection.get("class_name") or
        detection.get("name") or
        detection.get("cls_text") or
        ""
    ).lower()
    return det_name


def normalize_angle(angle: float) -> float:
    """
    将角度归一化到 [-π, π] 范围
    
    Args:
        angle: 输入角度（弧度）
    
    Returns:
        归一化后的角度（弧度，范围 [-π, π]）
    """
    # 使用 atan2(sin, cos) 方法，更优雅且高效
    return math.atan2(math.sin(angle), math.cos(angle))


def normalize_angle_deg(angle_deg: float) -> float:
    """
    将角度归一化到 [-180, 180] 范围（度）
    
    Args:
        angle_deg: 输入角度（度）
    
    Returns:
        归一化后的角度（度，范围 [-180, 180]）
    """
    while angle_deg > 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return angle_deg


def calculate_yaw_for_view(view: str, current_body_yaw_rad: float) -> float:
    """
    根据视角计算目标yaw（修补点3：修正left/right视角的yaw偏移）
    
    Args:
        view: 'front'|'left'|'right'|'downward'
        current_body_yaw_rad: 当前机体yaw（弧度）
    
    Returns:
        target_yaw_rad: 目标yaw（弧度）
    """
    view_offsets = {
        'front': 0.0,
        'left': -math.pi / 2,   # 左相机：机体需要左转90度
        'right': math.pi / 2,    # 右相机：机体需要右转90度
        'downward': 0.0  # 下视不改变yaw
    }
    offset_rad = view_offsets.get(view, 0.0)
    return (current_body_yaw_rad + offset_rad) % (2 * math.pi)
