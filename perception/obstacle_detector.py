"""
障碍物检测器
检测点云中的障碍物，返回障碍物信息（不改变飞行方向）
"""
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class ObstacleInfo:
    """障碍物信息"""
    has_obstacle: bool  # 是否有障碍物
    obstacle_points: np.ndarray  # 障碍物点云（世界坐标）
    min_distance: float  # 最近障碍物距离
    forward_blocked: bool  # 前方是否被阻挡
    forward_points_count: int  # 前方障碍物点数


class ObstacleDetector:
    """
    障碍物检测器
    
    职责：
    - 检测障碍物（点云→障碍物信息）
    - 判断前方是否被阻挡
    - 不改变飞行方向（只检测）
    """
    
    def __init__(self, config: dict):
        """
        初始化障碍物检测器
        
        Args:
            config: 配置字典
        """
        avoidance_cfg = config.get('avoidance', {})
        
        # 前方检测参数
        self.min_distance = avoidance_cfg.get('immediate_check_min_distance', 1.9)
        self.max_distance = avoidance_cfg.get('immediate_check_max_distance', 3.0)
        self.horizontal_threshold = avoidance_cfg.get('immediate_check_horizontal_threshold', 1.5)
        self.min_points = avoidance_cfg.get('immediate_check_min_points', 5)
        
        # 安全距离
        self.safety_radius = avoidance_cfg.get('safety_radius', 0.6)
    
    def detect(self, 
               lidar_points: np.ndarray,
               current_pos: np.ndarray,
               orientation: Tuple[float, float, float, float],
               goal_pos: Optional[np.ndarray] = None) -> ObstacleInfo:
        """
        检测障碍物
        
        Args:
            lidar_points: Nx3 点云数组（世界坐标）
            current_pos: 当前位置 (x, y, z)
            orientation: 无人机姿态四元数 (w, x, y, z)
            goal_pos: 目标位置（可选，用于判断前方方向）
        
        Returns:
            ObstacleInfo: 障碍物信息
        """
        current_pos = np.array(current_pos, dtype=float)
        
        # 处理空点云
        if len(lidar_points) == 0:
            return ObstacleInfo(
                has_obstacle=False,
                obstacle_points=np.empty((0, 3)),
                min_distance=float('inf'),
                forward_blocked=False,
                forward_points_count=0
            )
        
        # 计算最近距离
        distances = np.linalg.norm(lidar_points - current_pos, axis=1)
        min_distance = float(np.min(distances)) if len(distances) > 0 else float('inf')
        
        # 判断是否有障碍物（距离小于安全距离）
        has_obstacle = min_distance < (self.safety_radius + 0.5)  # 安全距离+缓冲
        
        # 判断前方是否被阻挡
        forward_blocked = False
        forward_points_count = 0
        
        if goal_pos is not None:
            forward_blocked, forward_points_count = self._check_forward_blocked(
                lidar_points, current_pos, goal_pos
            )
        
        return ObstacleInfo(
            has_obstacle=has_obstacle,
            obstacle_points=lidar_points,
            min_distance=min_distance,
            forward_blocked=forward_blocked,
            forward_points_count=forward_points_count
        )
    
    def _check_forward_blocked(self,
                               lidar_points: np.ndarray,
                               current_pos: np.ndarray,
                               goal_pos: np.ndarray) -> Tuple[bool, int]:
        """
        检查前方是否被阻挡
        
        Args:
            lidar_points: 点云（世界坐标）
            current_pos: 当前位置
            goal_pos: 目标位置
        
        Returns:
            (forward_blocked, forward_points_count)
        """
        # 计算目标方向（水平面）
        to_goal = goal_pos - current_pos
        to_goal_2d = np.array([to_goal[0], to_goal[1]])
        goal_dir_norm = np.linalg.norm(to_goal_2d)
        
        if goal_dir_norm < 0.1:
            return False, 0
        
        goal_dir_2d = to_goal_2d / goal_dir_norm
        
        # 检查前方扇区内的点
        forward_points = 0
        for p in lidar_points:
            p_relative = np.array(p, dtype=float) - current_pos
            p_relative_2d = np.array([p_relative[0], p_relative[1]])
            dist_2d = np.linalg.norm(p_relative_2d)
            
            # 检查距离范围
            if dist_2d < self.min_distance or dist_2d > self.max_distance:
                continue
            
            # 过滤地面点
            if p_relative[2] > 0.3:  # 点在下方0.3米以上
                if dist_2d < 3.0:
                    continue
                if p_relative[2] > 1.0 and dist_2d < 5.0:
                    continue
            
            # 检查是否在前方扇区
            if dist_2d > 0.1:
                p_dir_2d = p_relative_2d / dist_2d
                dot_product = np.dot(goal_dir_2d, p_dir_2d)
                if dot_product > -0.5:  # 前方120度扇区
                    if -1.0 < p_relative[2] < 2.0:  # 水平障碍物
                        forward_points += 1
        
        forward_blocked = forward_points >= self.min_points
        return forward_blocked, forward_points

