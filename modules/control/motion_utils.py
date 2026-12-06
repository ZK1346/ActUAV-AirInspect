"""
运动指令工具函数：避免IOLoop死锁

核心原则：
1. 运动指令永远不join()，使用fire-and-forget模式
2. 动作完成用状态轮询判断，而不是等future
3. 所有运动类API（moveToZAsync, moveByVelocityAsync等）都不join
"""

import time
from typing import Optional
from utils.logger import get_logger

logger = get_logger()


def wait_height_agl(api, target_h: float, eps: float = 0.08, stable_ticks: int = 5, timeout: float = 4.0, dt: float = 0.1) -> bool:
    """
    🔥 P0修复：等待高度到位（轮询状态，不join future）
    
    用于替代moveToZAsync(...).join()，避免IOLoop死锁
    
    Args:
        api: AirSimAPI实例
        target_h: 目标高度（AGL，米，从NED z计算：abs(z) if z < 0 else z）
        eps: 到位误差阈值（米）
        stable_ticks: 连续稳定帧数
        timeout: 超时时间（秒）
        dt: 轮询间隔（秒）
    
    Returns:
        True表示成功到位，False表示超时
    """
    start_time = time.time()
    stable_count = 0
    
    while time.time() - start_time < timeout:
        # 获取当前高度（优先使用缓存）
        pose = api.get_cached_pose(max_age_s=0.5)
        if pose is None:
            time.sleep(dt)
            continue
        
        # 计算当前高度（NED坐标系，z为负值）
        current_z = pose[2]
        current_h = abs(current_z) if current_z < 0 else current_z
        
        # 检查是否到位
        height_error = abs(current_h - target_h)
        if height_error <= eps:
            stable_count += 1
            if stable_count >= stable_ticks:
                elapsed = time.time() - start_time
                logger.debug(f"  ✓ 高度到位（目标: {target_h:.2f}m，当前: {current_h:.2f}m，误差: {height_error:.3f}m，耗时: {elapsed:.2f}s）")
                return True
        else:
            stable_count = 0  # 重置稳定计数
        
        time.sleep(dt)
    
    # 超时
    elapsed = time.time() - start_time
    logger.warning(f"  ⚠️ 高度到位超时（目标: {target_h:.2f}m，超时: {timeout:.1f}s，耗时: {elapsed:.2f}s）")
    return False


def wait_position_reached(api, target_pos: tuple, eps: float = 0.5, timeout: float = 10.0, dt: float = 0.1) -> bool:
    """
    🔥 P0修复：等待位置到位（轮询状态，不join future）
    
    用于替代moveToPositionAsync(...).join()，避免IOLoop死锁
    
    Args:
        api: AirSimAPI实例
        target_pos: 目标位置 (x, y, z) NED坐标系
        eps: 到位误差阈值（米）
        timeout: 超时时间（秒）
        dt: 轮询间隔（秒）
    
    Returns:
        True表示成功到位，False表示超时
    """
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        # 获取当前位置（优先使用缓存）
        pose = api.get_cached_pose(max_age_s=0.5)
        if pose is None:
            time.sleep(dt)
            continue
        
        current_pos = (pose[0], pose[1], pose[2])
        
        # 计算距离
        dx = current_pos[0] - target_pos[0]
        dy = current_pos[1] - target_pos[1]
        dz = current_pos[2] - target_pos[2]
        dist = (dx**2 + dy**2 + dz**2)**0.5
        
        if dist <= eps:
            elapsed = time.time() - start_time
            logger.debug(f"  ✓ 位置到位（目标: {target_pos}，当前: {current_pos}，距离: {dist:.3f}m，耗时: {elapsed:.2f}s）")
            return True
        
        time.sleep(dt)
    
    # 超时
    elapsed = time.time() - start_time
    logger.warning(f"  ⚠️ 位置到位超时（目标: {target_pos}，超时: {timeout:.1f}s，耗时: {elapsed:.2f}s）")
    return False


def wait_velocity_stable(api, max_velocity: float = 0.1, stable_ticks: int = 5, timeout: float = 2.0, dt: float = 0.1) -> bool:
    """
    🔥 P0修复：等待速度稳定（轮询状态，不join future）
    
    用于替代hoverAsync(...).join()，避免IOLoop死锁
    
    Args:
        api: AirSimAPI实例
        max_velocity: 最大速度阈值（m/s）
        stable_ticks: 连续稳定帧数
        timeout: 超时时间（秒）
        dt: 轮询间隔（秒）
    
    Returns:
        True表示速度已稳定，False表示超时
    """
    start_time = time.time()
    stable_count = 0
    
    while time.time() - start_time < timeout:
        # 获取当前速度（优先使用缓存）
        vel = api.get_velocity()
        if vel is None:
            time.sleep(dt)
            continue
        
        vx, vy, vz = vel
        speed = (vx**2 + vy**2 + vz**2)**0.5
        
        if speed <= max_velocity:
            stable_count += 1
            if stable_count >= stable_ticks:
                elapsed = time.time() - start_time
                logger.debug(f"  ✓ 速度稳定（速度: {speed:.3f}m/s，耗时: {elapsed:.2f}s）")
                return True
        else:
            stable_count = 0  # 重置稳定计数
        
        time.sleep(dt)
    
    # 超时
    elapsed = time.time() - start_time
    logger.warning(f"  ⚠️ 速度稳定超时（超时: {timeout:.1f}s，耗时: {elapsed:.2f}s）")
    return False
