"""
坐标转换工具模块
统一处理AirSim NED坐标系的转换和高度计算
"""

import numpy as np
from typing import Tuple, Optional, Union


def get_height_from_airsim_z(z: float) -> float:
    """
    从AirSim NED坐标系的Z值计算实际高度
    
    AirSim使用NED坐标系（North-East-Down）：
    - Z < 0: 在地面以上，实际高度 = -Z
    - Z >= 0: 在地面或地面以下，实际高度 = Z（异常情况）
    
    Args:
        z: AirSim Z坐标值（米）
    
    Returns:
        实际高度（米），始终 >= 0
    """
    if z < 0:
        return -z  # 正常情况：在地面上方
    else:
        return z  # 异常情况：已撞地或在地面下方


def get_airsim_z_from_height(height: float) -> float:
    """
    从实际高度计算AirSim NED坐标系的Z值
    
    Args:
        height: 实际高度（米），应该 >= 0
    
    Returns:
        AirSim Z坐标值（米），通常为负值
    """
    if height < 0:
        height = 0.0  # 确保高度非负
    return -height


def get_height_from_position(pos: Union[Tuple[float, float, float], np.ndarray]) -> float:
    """
    从AirSim位置（x, y, z）计算实际高度
    
    Args:
        pos: 位置元组或数组 (x, y, z)
    
    Returns:
        实际高度（米）
    """
    if isinstance(pos, (tuple, list)):
        z = pos[2]
    elif isinstance(pos, np.ndarray):
        z = float(pos[2])
    else:
        raise TypeError(f"不支持的位置类型: {type(pos)}")
    
    return get_height_from_airsim_z(z)


def normalize_position(pos: Optional[Union[Tuple[float, float, float], np.ndarray]]) -> Optional[Tuple[float, float, float]]:
    """
    标准化AirSim位置（确保Z值非负，用于某些需要统一坐标系的场景）
    
    注意：此函数会将Z值转换为非负值，但会丢失NED坐标系信息
    建议使用 get_height_from_position() 来获取高度
    
    Args:
        pos: 位置元组或数组 (x, y, z)，或None
    
    Returns:
        标准化后的位置元组 (x, y, z)，Z值 >= 0，或None
    """
    if pos is None:
        return None
    
    if isinstance(pos, (tuple, list)):
        x, y, z = pos[0], pos[1], pos[2]
    elif isinstance(pos, np.ndarray):
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    else:
        raise TypeError(f"不支持的位置类型: {type(pos)}")
    
    # 确保Z值非负
    if z < 0:
        z = -z
    
    return (x, y, z)


def is_position_valid(pos: Union[Tuple[float, float, float], np.ndarray], 
                      min_height: float = 0.0, 
                      max_height: float = 100.0) -> Tuple[bool, Optional[str]]:
    """
    检查位置是否有效
    
    Args:
        pos: 位置元组或数组 (x, y, z)
        min_height: 最小允许高度（米）
        max_height: 最大允许高度（米）
    
    Returns:
        (是否有效, 错误信息)
    """
    try:
        height = get_height_from_position(pos)
        
        if height < min_height:
            return False, f"高度过低: {height:.2f}m < {min_height:.2f}m"
        
        if height > max_height:
            return False, f"高度过高: {height:.2f}m > {max_height:.2f}m"
        
        # 检查是否撞地（高度接近0）
        if height < 0.5:
            return False, f"可能已撞地: 高度 {height:.2f}m < 0.5m"
        
        return True, None
    
    except Exception as e:
        return False, f"位置验证异常: {e}"


def calculate_height_error(current_pos: Union[Tuple[float, float, float], np.ndarray],
                          target_height: float) -> float:
    """
    计算当前高度与目标高度的误差
    
    Args:
        current_pos: 当前位置 (x, y, z)
        target_height: 目标高度（米）
    
    Returns:
        高度误差（米），正数表示需要上升，负数表示需要下降
    """
    current_height = get_height_from_position(current_pos)
    return target_height - current_height


def calculate_airsim_z_error(current_pos: Union[Tuple[float, float, float], np.ndarray],
                            target_z: float) -> float:
    """
    计算当前Z值与目标Z值的误差（AirSim NED坐标系）
    
    Args:
        current_pos: 当前位置 (x, y, z)
        target_z: 目标Z值（AirSim NED坐标系）
    
    Returns:
        Z值误差（米），用于直接控制AirSim
    """
    if isinstance(current_pos, (tuple, list)):
        current_z = current_pos[2]
    elif isinstance(current_pos, np.ndarray):
        current_z = float(current_pos[2])
    else:
        raise TypeError(f"不支持的位置类型: {type(current_pos)}")
    
    return target_z - current_z

