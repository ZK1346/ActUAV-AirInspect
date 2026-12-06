"""
四元数转换工具模块
统一处理四元数到欧拉角的转换
"""

import numpy as np
from typing import Tuple


def quaternion_to_euler(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    """
    将四元数转换为欧拉角 (roll, pitch, yaw)
    使用 ZYX 旋转顺序（航向-俯仰-横滚）
    
    Args:
        w, x, y, z: 四元数 (w, x, y, z)
    
    Returns:
        (roll, pitch, yaw) 欧拉角（度）
    """
    # 计算旋转矩阵元素
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)
    
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def quaternion_to_yaw(w: float, x: float, y: float, z: float, degrees: bool = False) -> float:
    """
    从四元数提取yaw角度
    
    Args:
        w, x, y, z: 四元数 (w, x, y, z)
        degrees: 是否返回度（默认False，返回弧度）
    
    Returns:
        yaw角度（弧度或度）
    """
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    if degrees:
        return np.degrees(yaw)
    return yaw


def normalize_angle(angle: float) -> float:
    """
    归一化角度到[-180, 180]范围（度）或[-π, π]范围（弧度）
    
    Args:
        angle: 角度（度或弧度）
    
    Returns:
        归一化后的角度
    """
    # 判断是度还是弧度（如果 > 10，假设是度）
    if abs(angle) > 10:
        # 度
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
    else:
        # 弧度
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
    return angle

