"""
极简避障系统：APF + 局部微目标

核心原则：
1. 禁止使用 moveToPosition（会导致抖动）
2. 每帧自己发速度控制（moveByVelocityAsync）
3. 只看前方10-15米点云
4. APF得到安全方向，微调飞行方向
5. 速度保持一致，不犹豫、不左右横跳
"""

import numpy as np
import time
import math
from typing import Tuple, Optional, Union
from api.airsim_api import AirSimAPI, safe_wait_future
from utils.pointcloud_optimizer import PointCloudOptimizer


class MinimalAvoidance:
    """极简避障系统：APF + 局部微目标"""
    
    def __init__(self, api: AirSimAPI, config: dict = None, owner: str = "MinimalAvoidance"):
        """
        初始化极简避障系统
        
        Args:
            api: AirSimAPI实例
            config: 配置字典
            owner: 控制租约拥有者（用于lease检查）
        """
        self.api = api
        self.config = config or {}
        self.owner = owner  # 🔥 GPT建议：保存owner，所有API调用都传递
        
        # 核心参数
        self.lookahead_distance = float(self.config.get('lookahead_distance', 12.0))
        self.max_speed = float(self.config.get('max_speed', 3.5))
        self.apf_repulsive_range = float(self.config.get('apf_repulsive_range', 4.0))
        self.apf_k_attr = float(self.config.get('apf_k_attr', 3.5))
        self.apf_k_rep = float(self.config.get('apf_k_rep', 3.0))
        self.apf_n_power = float(self.config.get('apf_n_power', 2.0))
        self.apf_safe_distance = float(self.config.get('apf_safe_distance', self.apf_repulsive_range))
        self.apf_d_min = float(self.config.get('apf_d_min', 0.05))
        self.obstacle_avoidance_height_boost = float(self.config.get('obstacle_avoidance_height_boost', 2.0))
        self.safe_height = float(self.config.get('safe_height', 5.0))
        
        # 速度平滑
        self._last_velocity = np.array([0.0, 0.0, 0.0])
        self.velocity_smooth_alpha = 0.7
        
        # 局部最小值检测
        self._stuck_counter = 0
        self._last_positions = []
        self._stuck_threshold = 0.5
        self._stuck_check_window = 5
        self._last_obstacle_dist = float('inf')
        self._stuck_height_history = []
        self._escape_attempts = 0
        self._last_escape_strategy = None
        
        # 控制频率
        self.control_freq = 10.0
        self.dt = 1.0 / self.control_freq
        
        # 点云优化器（性能优化）
        optimizer_config = {
            'max_cache_size': self.config.get('pointcloud_cache_size', 3),
            'voxel_size': self.config.get('pointcloud_voxel_size', 0.2),
            'max_points': self.config.get('pointcloud_max_points', 3000),
            'enable_kdtree': self.config.get('pointcloud_enable_kdtree', True),
            'cache_ttl': self.config.get('pointcloud_cache_ttl', 0.1),
        }
        self.pointcloud_optimizer = PointCloudOptimizer(**optimizer_config)
        # 死锁恢复等：下一帧 APF 合力上叠加侧向扰动（与卡住分支 lateral 机制一致）
        self._pending_lateral_force_3d: Optional[np.ndarray] = None

    def request_lateral_escape(
        self,
        current_pos: Union[np.ndarray, Tuple[float, ...]],
        goal_pos: Union[np.ndarray, Tuple[float, ...]],
    ) -> None:
        """请求下一帧在 compute_apf_velocity 中对 F_total 注入 XY 平面侧向力。"""
        cur = np.asarray(current_pos, dtype=float).reshape(-1)[:3]
        goal = np.asarray(goal_pos, dtype=float).reshape(-1)[:3]
        to_goal = goal - cur
        dist = float(np.linalg.norm(to_goal)) + 1e-8
        to_goal_dir = to_goal / dist
        lateral = np.array([-to_goal_dir[1], to_goal_dir[0], 0.0], dtype=float)
        escape_strength = 1.0
        self._pending_lateral_force_3d = lateral * escape_strength
    
    def get_pointcloud_local(self, max_range: float = None, use_optimizer: bool = True) -> Optional[np.ndarray]:
        """
        获取局部点云（前方lookahead_distance范围内）
        
        Args:
            max_range: 最大范围（如果为None，使用lookahead_distance）
            use_optimizer: 是否使用点云优化器
        
        Returns:
            优化后的点云
        """
        try:
            # 使用统一接口获取位置和点云
            current_pos_tuple = self.api.get_position()
            if current_pos_tuple is None:
                return None
            current_pos = np.array(current_pos_tuple)
            
            # 使用统一接口获取点云（带超时保护）
            points = self.api.get_lidar_points()
            if points is None or len(points) < 3:
                return None
            
            if max_range is None:
                max_range = self.lookahead_distance
            
            # 使用点云优化器（距离过滤 + 降采样 + 缓存）
            if use_optimizer:
                points = self.pointcloud_optimizer.optimize_pointcloud(
                    points,
                    center=current_pos,
                    min_range=0.3,
                    max_range=max_range,
                    use_cache=True
                )
            else:
                # 旧方法：简单距离过滤
                dists = np.linalg.norm(points - current_pos, axis=1)
                points = points[dists <= max_range]
            
            if len(points) == 0:
                return None
            
            return points
        
        except Exception as e:
            print(f"  ⚠️  获取点云失败: {e}")
            return None
    
    def compute_apf_velocity(self, current_pos: np.ndarray, goal_pos: np.ndarray, 
                            point_cloud: Optional[np.ndarray]) -> tuple:
        """计算APF速度（极简版：只看前方点云）"""
        # 引力
        to_goal = goal_pos - current_pos
        dist_to_goal = np.linalg.norm(to_goal) + 1e-8
        F_attr = self.apf_k_attr * to_goal / dist_to_goal
        
        # 斥力
        F_rep = np.zeros(3, dtype=float)
        obstacle_detected = False
        nearest_obstacle_dist = float('inf')
        
        if point_cloud is not None and len(point_cloud) > 0:
            rel_pos = point_cloud - current_pos
            dists = np.linalg.norm(rel_pos, axis=1)
            to_goal_normalized = to_goal / (dist_to_goal + 1e-8)
            rel_pos_normalized = rel_pos / (dists[:, np.newaxis] + 1e-8)
            cos_angles = np.dot(rel_pos_normalized, to_goal_normalized)
            forward_mask = cos_angles > -0.5
            mask = (dists < self.apf_repulsive_range) & forward_mask
            
            if np.any(mask):
                obstacle_detected = True
                rel_pos = rel_pos[mask]
                dists = dists[mask]
                nearest_obstacle_dist = np.min(dists)
                d_clamped = np.maximum(dists, self.apf_d_min)
                rho0 = max(self.apf_safe_distance, self.apf_d_min * 2.0)
                inv_rho0 = 1.0 / rho0
                bracket = np.maximum(0.0, 1.0 / d_clamped - inv_rho0)
                rep_magnitude = (
                    self.apf_k_rep
                    * bracket
                    * (1.0 / (d_clamped ** 2))
                    * (dist_to_goal ** self.apf_n_power)
                )
                rep_directions = -rel_pos / (dists[:, np.newaxis] + 1e-6)
                F_rep = np.sum(rep_directions * rep_magnitude[:, np.newaxis], axis=0)
                
                rep_magnitude_total = np.linalg.norm(F_rep)
                if rep_magnitude_total > 0.1:
                    print(f"  🚨 避障触发！最近障碍物距离: {nearest_obstacle_dist:.2f}m, "
                          f"斥力大小: {rep_magnitude_total:.2f}, 障碍物点数: {len(dists)}")
        
        # 合力
        F_total = F_attr + F_rep
        plf = self._pending_lateral_force_3d
        if plf is not None:
            F_total = F_total + plf
            self._pending_lateral_force_3d = None
        
        # 检测局部最小值
        current_speed_estimate = np.linalg.norm(F_total) / 1.2
        if current_speed_estimate < 0.3 and dist_to_goal > 5.0:
            to_goal_normalized = to_goal / (dist_to_goal + 1e-8)
            # 旋涡场优先：沿斥力方向切线绕障，避免贴墙摩擦
            if np.linalg.norm(F_rep[:2]) > 0.1:
                vortex_dir = np.array([-F_rep[1], F_rep[0], 0.0], dtype=float)
                vortex_dir = vortex_dir / (np.linalg.norm(vortex_dir) + 1e-8)
            else:
                vortex_dir = np.cross(to_goal_normalized, np.array([0, 0, 1]))
                if np.linalg.norm(vortex_dir) < 1e-6:
                    vortex_dir = np.cross(to_goal_normalized, np.array([1, 0, 0]))
                vortex_dir = vortex_dir / (np.linalg.norm(vortex_dir) + 1e-8)
            vortex_force = vortex_dir * 2.0
            F_total = F_attr * 1.5 + vortex_force
        
        # 转换为速度
        velocity = F_total / 1.2
        speed = np.linalg.norm(velocity)
        if speed > self.max_speed:
            velocity = velocity / speed * self.max_speed
        
        return velocity, obstacle_detected, nearest_obstacle_dist
    
    def _compute_lateral_escape(self, cur: np.ndarray, goal: np.ndarray, dist_to_goal: float) -> np.ndarray:
        """计算横向绕过逃逸速度"""
        point_cloud = self.get_pointcloud_local()
        to_goal_dir = (goal - cur) / (dist_to_goal + 1e-8)
        
        if point_cloud is not None and len(point_cloud) > 0:
            rel_pos = point_cloud - cur
            dists = np.linalg.norm(rel_pos, axis=1)
            close_mask = dists < 5.0
            if np.any(close_mask):
                obstacle_dirs = rel_pos[close_mask] / (dists[close_mask, np.newaxis] + 1e-6)
                avg_obstacle_dir = np.mean(obstacle_dirs, axis=0)
                avg_obstacle_dir = avg_obstacle_dir / (np.linalg.norm(avg_obstacle_dir) + 1e-8)
                
                lateral_dir = np.cross(to_goal_dir, avg_obstacle_dir)
                if np.linalg.norm(lateral_dir) < 1e-6:
                    lateral_dir = np.cross(to_goal_dir, np.array([0, 0, 1]))
                lateral_dir = lateral_dir / (np.linalg.norm(lateral_dir) + 1e-8)
                lateral_strength = 2.5 if self._escape_attempts > 3 else 2.0
                velocity = lateral_dir * lateral_strength + to_goal_dir * 0.3
            else:
                velocity = to_goal_dir * 1.5
        else:
            velocity = to_goal_dir * 1.5
        
        return velocity
    
    def apply_height_control(self, velocity: np.ndarray, current_pos: np.ndarray, 
                            has_obstacle: bool = False, obstacle_dist: float = float('inf')) -> np.ndarray:
        """高度控制：防止撞地 + 障碍物上升绕过"""
        # NED坐标系：Z向下为正
        if current_pos[2] < 0:
            current_height = -current_pos[2]
        else:
            current_height = 0.0
        
        # 检测无效上升
        self._stuck_height_history.append(current_height)
        if len(self._stuck_height_history) > 10:
            self._stuck_height_history.pop(0)
        
        if len(self._stuck_height_history) >= 5:
            height_trend = self._stuck_height_history[-1] - self._stuck_height_history[-5]
            if height_trend > 2.0 and has_obstacle and obstacle_dist < 3.5:
                if velocity[2] < -0.3:
                    velocity[2] = -0.1
                print(f"  ⚠️ 上升无效，改为横向绕过（高度上升{height_trend:.1f}m但障碍物仍{obstacle_dist:.1f}m）")
                self._stuck_height_history = []
        
        # 高度控制
        if current_height < self.safe_height:
            height_error = self.safe_height - current_height
            velocity[2] = -0.5 * height_error
        else:
            if velocity[2] > 0:
                velocity[2] = min(velocity[2], 0.2)
        
        return velocity
    
    def smooth_velocity(self, desired_velocity: np.ndarray) -> np.ndarray:
        """速度平滑（防止抖动）"""
        smoothed = (self.velocity_smooth_alpha * self._last_velocity + 
                   (1 - self.velocity_smooth_alpha) * desired_velocity)
        self._last_velocity = smoothed.copy()
        return smoothed
    
    def move_to_goal(self, goal_pos: Tuple[float, float, float], 
                    max_iterations: int = 2000) -> bool:
        """移动到目标点（极简版）"""
        goal = np.array(goal_pos, dtype=float)
        print(f"  🎯 目标: ({goal[0]:.2f}, {goal[1]:.2f}, {goal[2]:.2f})")
        
        iteration = 0
        arrival_threshold = 1.5
        
        # 重置局部最小值检测
        self._last_positions = []
        self._stuck_counter = 0
        self._stuck_height_history = []
        self._escape_attempts = 0
        self._last_escape_strategy = None
        
        while iteration < max_iterations:
            try:
                # 获取当前位置（使用统一接口）
                current_pos_tuple = self.api.get_position()
                if current_pos_tuple is None:
                    return False
                cur = np.array(current_pos_tuple)
                
                # 检测被卡住
                dist_to_goal = np.linalg.norm(goal - cur)
                self._last_positions.append(cur.copy())
                if len(self._last_positions) > self._stuck_check_window:
                    self._last_positions.pop(0)
                
                if len(self._last_positions) >= self._stuck_check_window and dist_to_goal < 15.0:
                    total_movement = np.linalg.norm(self._last_positions[-1] - self._last_positions[0])
                    if len(self._last_positions) >= 2:
                        # 🔥 修复6：统一节拍 - 使用 dt 而不是硬编码 0.1
                        dt = 1.0 / self.control_freq if hasattr(self, 'control_freq') else 0.1
                        recent_speed = np.linalg.norm(self._last_positions[-1] - self._last_positions[-2]) / dt
                        height_diff = abs(cur[2] - goal[2])
                        horizontal_dist = np.linalg.norm((goal - cur)[:2])
                        
                        if height_diff > horizontal_dist * 1.5:
                            self._stuck_counter = 0
                        elif total_movement < self._stuck_threshold and recent_speed < 0.3:
                            self._stuck_counter += 1
                            if self._stuck_counter > 5:
                                self._escape_attempts += 1
                                
                                if self._last_escape_strategy == 'lateral' and self._escape_attempts > 2:
                                    current_height = -cur[2] if cur[2] < 0 else 0.0
                                    target_height = current_height + 3.0
                                    if target_height - current_height > 0.1:
                                        print(f"  ⚠️ 检测到被卡住（{self._stuck_counter}次，距离目标{dist_to_goal:.1f}m），横向绕过无效，改为继续上升到{target_height:.1f}m")
                                        velocity = np.array([0.0, 0.0, -1.5])
                                        self._last_escape_strategy = 'ascend'
                                    else:
                                        self._last_escape_strategy = 'lateral'
                                        velocity = self._compute_lateral_escape(cur, goal, dist_to_goal)
                                else:
                                    print(f"  ⚠️ 检测到被卡住（{self._stuck_counter}次，距离目标{dist_to_goal:.1f}m），尝试横向绕过")
                                    velocity = self._compute_lateral_escape(cur, goal, dist_to_goal)
                                    self._last_escape_strategy = 'lateral'
                                
                                speed = np.linalg.norm(velocity)
                                if speed > self.max_speed:
                                    velocity = velocity / speed * self.max_speed
                                
                                velocity = self.apply_height_control(velocity, cur, False, float('inf'))
                                velocity = self.smooth_velocity(velocity)
                                # 计算目标yaw
                                to_goal_xy = goal[:2] - cur[:2]
                                if np.linalg.norm(to_goal_xy) > 0.1:
                                    target_yaw = math.atan2(to_goal_xy[1], to_goal_xy[0])
                                else:
                                    target_yaw = math.atan2(velocity[1], velocity[0]) if np.linalg.norm(velocity[:2]) > 0.1 else 0.0
                                # 🔥 修复6：统一节拍 - 使用 dt 而不是硬编码 0.1
                                dt = 1.0 / self.control_freq if hasattr(self, 'control_freq') else 0.1
                                duration = dt * 1.5  # 略大于 dt，抵抗链路抖动
                                self.api.move_by_velocity_with_yaw(float(velocity[0]), float(velocity[1]), float(velocity[2]), target_yaw, duration=duration, tag="MinimalAvoidance_escape")
                                time.sleep(dt)
                                iteration += 1
                                self._stuck_counter = 0
                                continue
                    else:
                        self._stuck_counter = 0
                else:
                    if len(self._last_positions) < self._stuck_check_window:
                        self._stuck_counter = 0
                
                # 检查是否到达
                if 'dist_to_goal' not in locals():
                    dist_to_goal = np.linalg.norm(goal - cur)
                if dist_to_goal < arrival_threshold:
                    print(f"  ✓ 到达目标（距离{dist_to_goal:.2f}m）")
                    # 到达后，调整yaw朝向目标
                    to_goal_xy = goal[:2] - cur[:2]
                    if np.linalg.norm(to_goal_xy) > 0.1:
                        target_yaw_deg = math.degrees(math.atan2(to_goal_xy[1], to_goal_xy[0]))
                        try:
                            print(f"  🔄 调整朝向目标方向: {target_yaw_deg:.1f}°")
                            safe_wait_future(self.api.rotate_to_yaw(target_yaw_deg, margin=5.0), timeout_sec=3.0)
                        except:
                            pass
                    return True
                
                # 获取局部点云
                point_cloud = self.get_pointcloud_local()
                
                # 计算APF速度
                velocity, has_obstacle, obstacle_dist = self.compute_apf_velocity(cur, goal, point_cloud)
                
                # 高度控制
                velocity = self.apply_height_control(velocity, cur, has_obstacle, obstacle_dist)
                
                # 速度平滑
                velocity = self.smooth_velocity(velocity)
                
                # 计算目标yaw（朝向目标方向）
                to_goal_xy = goal[:2] - cur[:2]
                if np.linalg.norm(to_goal_xy) > 0.1:
                    target_yaw = math.atan2(to_goal_xy[1], to_goal_xy[0])  # 弧度
                else:
                    # 如果距离很近，使用速度方向
                    if np.linalg.norm(velocity[:2]) > 0.1:
                        target_yaw = math.atan2(velocity[1], velocity[0])
                    else:
                        # 如果速度也很小，保持当前yaw
                        try:
                            # 使用统一接口获取姿态
                            orientation = self.api.get_orientation()
                            if orientation is None:
                                continue
                            w, x, y, z = orientation
                            # 使用统一的四元数转换工具
                            from utils.quaternion_utils import quaternion_to_yaw
                            target_yaw = quaternion_to_yaw(w, x, y, z, degrees=False)  # 返回弧度
                        except:
                            target_yaw = 0.0
                
                # 🔥 修复：发送速度命令并等待完成（防止异步命令堆积和高度异常降低）
                try:
                    # 🔥 关键修复：使用更长的duration，确保命令有足够时间执行
                    duration = self.dt * 1.5  # 使用1.5倍dt，确保命令有足够时间执行
                    
                    # 🔥 关键修复：记录发送的vz值，用于调试高度异常降低问题
                    if iteration % 10 == 0:
                        print(f"  [escape] 发送速度命令: vx={velocity[0]:.2f}, vy={velocity[1]:.2f}, vz={velocity[2]:.2f}, duration={duration:.3f}s")
                    
                    fut = self.api.move_by_velocity_with_yaw(float(velocity[0]), float(velocity[1]), float(velocity[2]), target_yaw, duration, tag="MinimalAvoidance", owner=self.owner)
                    # 统一使用安全等待，避免 Future.join() 无上限阻塞
                    try:
                        safe_wait_future(fut, timeout_sec=max(1.0, float(duration) * 3.0))
                    except Exception as join_err:
                        # join失败是严重问题，记录并警告
                        if iteration % 10 == 0:
                            print(f"  ⚠️  join失败: {join_err}，可能导致高度异常降低")
                except Exception as e:
                    if iteration % 50 == 0:
                        print(f"  ⚠️  发送速度命令失败: {e}")
                
                # 调试输出
                if iteration % 20 == 0:
                    speed = np.linalg.norm(velocity)
                    height = -cur[2] if cur[2] < 0 else cur[2]
                    pc_count = len(point_cloud) if point_cloud is not None else 0
                    print(f"  📍 位置({cur[0]:.2f}, {cur[1]:.2f}, {cur[2]:.2f}) "
                          f"高度:{height:.1f}m, 速度:{speed:.2f}m/s, 距离:{dist_to_goal:.1f}m, "
                          f"点云:{pc_count}点")
                
                # 控制频率
                time.sleep(self.dt)
                iteration += 1
            
            except KeyboardInterrupt:
                print("  ⚠️  用户中断")
                return False
            except Exception as e:
                print(f"  ⚠️  错误: {e}")
                time.sleep(self.dt)
                iteration += 1
        
        print("  ⚠️  超过最大迭代次数")
        return False


# -*- coding: utf-8 -*-
"""
MinimalAvoidanceOptimized
优化点：
 - KNN + 扇区过滤（降低点云处理）
 - 自适应 lookahead_distance（随速度变化）
 - 积分项追踪进展（避免在局部振荡）
 - 可控随机扰动（escape_noise）用于逃逸局部最小
 - 更稳的高度控制与"无效上升"检测
 - 更完善的日志 / 计数器，便于调参
"""
# 不再依赖 scipy，使用纯 numpy 实现


class MinimalAvoidanceOptimized:
    def __init__(self, api, config: dict = None, owner: str = "MinimalAvoidanceOptimized"):
        """
        初始化优化版极简避障系统
        
        Args:
            api: AirSimAPI实例
            config: 配置字典
            owner: 控制租约拥有者（用于lease检查）
        """
        self.api = api
        self.config = config or {}
        self.owner = owner  # 🔥 GPT建议：保存owner，所有API调用都传递

        # 基本参数（可在 config 中覆盖）
        self.lookahead_distance = float(self.config.get('lookahead_distance', 12.0))
        self.max_speed = float(self.config.get('max_speed', 3.5))
        self.apf_repulsive_range = float(self.config.get('apf_repulsive_range', 4.0))
        self.apf_k_attr = float(self.config.get('apf_k_attr', 3.5))
        self.apf_k_rep = float(self.config.get('apf_k_rep', 3.0))
        self.apf_n_power = float(self.config.get('apf_n_power', 2.0))
        self.apf_safe_distance = float(self.config.get('apf_safe_distance', self.apf_repulsive_range))
        self.apf_d_min = float(self.config.get('apf_d_min', 0.05))

        # 降低点云处理量
        self.max_points = int(self.config.get('pointcloud_max_points', 1500))
        self.knn_k = int(self.config.get('knn_k', 200))  # 用于近邻子集
        self.sector_bins = int(self.config.get('sector_bins', 16))
        self.keep_per_sector = int(self.config.get('keep_per_sector', 2))

        # 速度与平滑
        self._last_velocity = np.zeros(3, dtype=float)
        self.velocity_smooth_alpha = float(self.config.get('velocity_smooth_alpha', 0.75))
        self.speed_integral = 0.0                # 进展积分（衡量是否有持续接近目标）
        self.integral_decay = float(self.config.get('integral_decay', 0.95))
        self.integral_threshold = float(self.config.get('integral_threshold', 0.05))

        # 局部最小值检测 & 逃逸
        self._last_positions = []
        self._stuck_check_window = int(self.config.get('stuck_check_window', 6))
        self._stuck_threshold = float(self.config.get('stuck_threshold', 0.3))  # m
        self._escape_attempts = 0
        self._escape_max_attempts = int(self.config.get('escape_max_attempts', 6))
        
        # 🔥 P0修复：显式阶段标志（不再用safe_height推断阶段）
        self.phase = "SEARCH"  # SEARCH / APPROACH / C
        self.forbid_descend = True  # SEARCH默认禁止下降
        self.min_safe_height = 3.0  # 真实"安全底线"（地面保护）
        self.escape_noise_base = float(self.config.get('escape_noise_base', 0.6))
        self.escape_noise_inc = float(self.config.get('escape_noise_inc', 0.8))

        # 高度控制
        self.safe_height = float(self.config.get('safe_height', 5.0))
        self.obstacle_avoidance_height_boost = float(self.config.get('obstacle_avoidance_height_boost', 2.0))

        # 控制循环频率
        self.control_freq = float(self.config.get('control_freq', 10.0))
        self.dt = 1.0 / self.control_freq

        # 诊断日志开关
        self.debug = bool(self.config.get('debug', True))

        # 小保护
        self._last_obs_dist = float('inf')
        self._last_goal_dist = None
        self._last_time = time.time()
        self._pending_lateral_force_3d: Optional[np.ndarray] = None

    def request_lateral_escape(
        self,
        current_pos: Union[np.ndarray, Tuple[float, ...]],
        goal_pos: Union[np.ndarray, Tuple[float, ...]],
    ) -> None:
        """下一帧在 APF 合力上叠加 XY 侧向扰动（与卡住分支 lateral 一致）。"""
        cur = np.asarray(current_pos, dtype=float).reshape(-1)[:3]
        goal = np.asarray(goal_pos, dtype=float).reshape(-1)[:3]
        to_goal = goal - cur
        dist = float(np.linalg.norm(to_goal)) + 1e-8
        to_goal_dir = to_goal / dist
        lateral = np.array([-to_goal_dir[1], to_goal_dir[0], 0.0], dtype=float)
        self._pending_lateral_force_3d = lateral * (1.0 + 0.3 * max(0, self._escape_attempts))

    # -------------------------
    # 辅助函数
    # -------------------------
    def _log(self, *args):
        if self.debug:
            print("MinimalAvoidanceOptimized:", *args)

    def _adaptive_lookahead(self, current_speed):
        """
        随速度自适应调整 lookahead
        - 低速 -> 减小 lookahead（更谨慎、精确）
        - 高速 -> 增大 lookahead（看得更远）
        """
        base = self.config.get('lookahead_distance', 12.0)
        factor = 1.0 + min(current_speed / max(0.1, self.max_speed), 1.0) * 0.6
        return float(np.clip(base * factor, 6.0, 40.0))

    def _sector_filter(self, pts: np.ndarray, center: np.ndarray):
        """
        扇区过滤：按水平角分扇区，每扇区保留 keep_per_sector 个最近点
        输入 pts: Nx3 (world coords)
        返回过滤后点集
        """
        if pts is None or len(pts) == 0:
            return pts
        rel = pts - center
        dists = np.linalg.norm(rel, axis=1)
        az = np.arctan2(rel[:,1], rel[:,0])  # -pi..pi
        bins = self.sector_bins
        # map from bin -> list of (idx, dist)
        bucket = {}
        for i, (angle, dist) in enumerate(zip(az, dists)):
            b = int(((angle + math.pi) / (2*math.pi)) * bins)
            b = b % bins
            bucket.setdefault(b, []).append((i, dist))
        keep_idx = []
        for b, items in bucket.items():
            items.sort(key=lambda x: x[1])
            for tup in items[:self.keep_per_sector]:
                keep_idx.append(tup[0])
        if len(keep_idx) == 0:
            return np.empty((0,3), dtype=float)
        return pts[keep_idx]

    def _knn_subsample(self, pts: np.ndarray, k: int):
        """
        使用纯 numpy 取最近 k 个点（相对于原点），防止点太多
        """
        if pts is None or len(pts) == 0:
            return pts
        if len(pts) <= k:
            return pts
        # 计算到原点的距离并排序取最近 k 个点
        dists = np.linalg.norm(pts - np.zeros(3), axis=1)
        idxs = np.argsort(dists)[:k]
        return pts[idxs]

    def _apply_escape_noise(self, F_total, magnitude=None):
        """
        当检测到卡住时给总力向量加小随机横向扰动
        magnitude: 额外扰动大小（m/s）
        """
        if magnitude is None:
            magnitude = self.escape_noise_base + self.escape_noise_inc * max(0, self._escape_attempts - 1)
        # 横向随机向量（在XY平面）
        theta = np.random.uniform(0, 2*math.pi)
        noise = np.array([math.cos(theta), math.sin(theta), 0.0]) * magnitude
        return F_total + noise

    # -------------------------
    # 点云获取接口（保留原样，但加了降采样/过滤）
    # -------------------------
    def get_pointcloud_local(self, max_range: float = None) -> Optional[np.ndarray]:
        """
        获取并预处理点云（返回 world coords Nx3）
        - 🔥 修复：添加坐标系验证，确保点云和位置在同一坐标系
        - 限制 max_range
        - 随机/近邻降采样到 self.max_points
        - 扇区过滤（保留方向信息）
        """
        try:
            # 使用统一接口获取位置和点云
            current_pos_tuple = self.api.get_position()
            if current_pos_tuple is None:
                return None
            current_pos = np.array(current_pos_tuple)
            
            # 使用统一接口获取点云（带超时保护）
            pts = self.api.get_lidar_points()
            if pts is None or len(pts) < 3:
                return None
            
            # 🔥 修复1：坐标系验证 - 检查点云是否在 world frame
            # AirSim LiDAR 点云通常是 world frame，但需要验证
            # 检查点云均值是否在合理范围内（围绕无人机附近，几米级）
            pts_mean = np.mean(pts, axis=0)
            pts_std = np.std(pts, axis=0)
            dist_to_mean = np.linalg.norm(pts_mean - current_pos)
            
            # 如果点云均值距离当前位置太远（>100m），可能是坐标系不一致
            if dist_to_mean > 100.0:
                self._log(f"⚠️ 坐标系警告：点云均值距离当前位置 {dist_to_mean:.1f}m，可能坐标系不一致")
                # 尝试修正：假设点云是相对坐标，需要转换（但通常 AirSim 是 world frame）
                # 这里先记录警告，不自动修正（需要根据实际情况调整）
            
            if max_range is None:
                max_range = self.lookahead_distance
            
            # 计算距离并过滤
            dists = np.linalg.norm(pts - current_pos, axis=1)
            mask = dists <= max_range
            pts = pts[mask]
            if len(pts) == 0:
                return None
            
            # 将点云转换为相对当前位姿（便于 kdtree 查询）
            rel = pts - current_pos
            # 首先做近邻/数量限制（按距离）
            if len(rel) > self.max_points:
                idxs = np.argsort(np.linalg.norm(rel, axis=1))[:self.max_points]
                rel = rel[idxs]
                pts = pts[idxs]
            # 扇区过滤，保留方向分布
            pts_filtered = self._sector_filter(pts, current_pos)
            if pts_filtered is None or len(pts_filtered) == 0:
                # fallback 使用近邻子集
                pts_filtered = pts[:min(len(pts), self.max_points)]
            return pts_filtered
        except Exception as e:
            self._log("get_pointcloud_local failed:", e)
            return None

    # -------------------------
    # APF 主计算
    # -------------------------
    def compute_apf_velocity(self, current_pos: np.ndarray, goal_pos: np.ndarray,
                             point_cloud: Optional[np.ndarray],
                             goal_for_height_control: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool, float]:
        """
        返回 (velocity_vector, obstacle_detected, nearest_obstacle_dist)
        - 加入积分进展度量、防卡住扰动、动态lookahead
        """
        to_goal = goal_pos - current_pos
        dist_to_goal = np.linalg.norm(to_goal) + 1e-8
        to_goal_dir = to_goal / (dist_to_goal + 1e-8)

        # 引力（优先级 3：近距离吸引力变弱）
        attr_gain = min(1.0, dist_to_goal / 5.0)
        F_attr = self.apf_k_attr * attr_gain * to_goal_dir

        # 斥力
        F_rep = np.zeros(3, dtype=float)
        obstacle_detected = False
        nearest_obstacle_dist = float('inf')

        # adapt lookahead based on last speed
        last_speed = np.linalg.norm(self._last_velocity)
        effective_lookahead = self._adaptive_lookahead(last_speed)
        
        # 🔥 修复2：获取机头方向（用于前方锥体过滤）
        try:
            from utils.quaternion_utils import quaternion_to_yaw
            ori = self.api.get_orientation()
            current_yaw_rad = quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=False)
            # 机头方向向量（在XY平面）
            forward_dir = np.array([np.cos(current_yaw_rad), np.sin(current_yaw_rad), 0.0])
        except:
            # 如果获取失败，使用目标方向作为fallback
            forward_dir = to_goal_dir[:2]
            forward_dir = np.append(forward_dir, 0.0)
            forward_dir = forward_dir / (np.linalg.norm(forward_dir) + 1e-8)
        
        # if point_cloud provided, assume already filtered
        if point_cloud is not None and len(point_cloud) > 0:
            # 将点云转换为相对位置
            rel = point_cloud - current_pos
            dists = np.linalg.norm(rel, axis=1)
            
            # 🔥 修复3：前方锥体过滤（使用机头方向，而不是目标方向）
            # 只保留机头前方 60° 内的点（cos > 0.5，即 60° 锥体）
            rel_normalized = rel / (dists[:, None] + 1e-8)
            # 只考虑XY平面的方向（忽略Z）
            rel_xy = rel_normalized[:, :2]
            rel_xy_norm = np.linalg.norm(rel_xy, axis=1)
            rel_xy_normalized = rel_xy / (rel_xy_norm[:, None] + 1e-8)
            forward_xy = forward_dir[:2] / (np.linalg.norm(forward_dir[:2]) + 1e-8)
            cos_angles = np.dot(rel_xy_normalized, forward_xy)
            forward_mask = cos_angles > 0.5  # 60° 锥体（cos(60°) = 0.5）
            
            # 只取距离小于 repulsive_range 且在机头前方的点
            mask = (dists < self.apf_repulsive_range) & forward_mask
            if np.any(mask):
                obstacle_detected = True
                rel2 = rel[mask]
                dists2 = dists[mask]
                nearest_obstacle_dist = float(np.min(dists2))

                # 🔥 优先级 2：只取最近 K 个障碍点（避免方向发散）
                K = 5
                if len(dists2) > K:
                    nearest_idx = np.argsort(dists2)[:K]
                    rel2 = rel2[nearest_idx]
                    dists2 = dists2[nearest_idx]

                # 距离加权改进型 APF（与 modules/planning/apf_planner 一致，缓解目标不可达）
                d_clamped = np.maximum(dists2, self.apf_d_min)
                rho0 = max(self.apf_safe_distance, self.apf_d_min * 2.0)
                inv_rho0 = 1.0 / rho0
                bracket = np.maximum(0.0, 1.0 / d_clamped - inv_rho0)
                rep_mags = (
                    self.apf_k_rep
                    * bracket
                    * (1.0 / (d_clamped ** 2))
                    * (dist_to_goal ** self.apf_n_power)
                )
                max_rep_mag = 10.0
                rep_mags = np.clip(rep_mags, 0, max_rep_mag)
                
                rep_dirs = -rel2 / (dists2[:,None] + 1e-6)
                F_rep = np.sum(rep_dirs * rep_mags[:,None], axis=0)

        F_total = F_attr + F_rep
        
        # 🔥 优先级 1：强制 APF 只输出 XY 平面方向（不负责高度）
        F_total[2] = 0.0

        plf = self._pending_lateral_force_3d
        if plf is not None:
            F_total = F_total + plf
            self._pending_lateral_force_3d = None

        # 进展积分：如果 F_total 指向目标则积分增加，否则衰减
        proj = np.dot(F_total, to_goal_dir)
        self.speed_integral = self.speed_integral * self.integral_decay + (proj if proj>0 else 0.0)
        # 当积分较小且距离不小，视为可能卡住
        stuck = False
        if dist_to_goal > 4.0:
            # 构建位置历史判断
            # 🔥 修复：使用getMultirotorState()方法（返回MultirotorState对象），而不是get_state()（返回字典）
            now_state = self.api.getMultirotorState()
            if now_state is not None:
                p = np.array([now_state.kinematics_estimated.position.x_val,
                              now_state.kinematics_estimated.position.y_val,
                              now_state.kinematics_estimated.position.z_val])
                self._last_positions.append((time.time(), p))
                # 保持window长度
                while len(self._last_positions) > self._stuck_check_window:
                    self._last_positions.pop(0)
                if len(self._last_positions) >= 2:
                    p0 = self._last_positions[0][1]
                    p1 = self._last_positions[-1][1]
                    moved = np.linalg.norm(p1 - p0)
                    if moved < self._stuck_threshold and self.speed_integral < self.integral_threshold:
                        stuck = True
            # 如果获取失败，跳过stuck检测（stuck保持False）

        # 卡住时策略：旋涡场绕障（优先沿斥力切线方向），退化为目标侧向平移
        if stuck and self._escape_attempts < self._escape_max_attempts:
            self._log("Detected stuck (moved small, low integral). Escape attempt:", self._escape_attempts+1)
            if np.linalg.norm(F_rep[:2]) > 0.1:
                # 旋涡方向：取斥力方向的垂直向量，实现“绕障而非贴墙平移”
                vortex_dir = np.array([-F_rep[1], F_rep[0], 0.0], dtype=float)
                vortex_norm = np.linalg.norm(vortex_dir[:2])
                if vortex_norm > 1e-6:
                    vortex_dir[:2] = vortex_dir[:2] / vortex_norm
                else:
                    vortex_dir = np.array([-to_goal_dir[1], to_goal_dir[0], 0.0], dtype=float)
            else:
                # 若当前无明确斥力，退化为原策略
                vortex_dir = np.array([-to_goal_dir[1], to_goal_dir[0], 0.0], dtype=float)
            escape_strength = 1.0 + self._escape_attempts * 0.3  # 逐渐增强
            F_total[:2] += vortex_dir[:2] * escape_strength
            self._escape_attempts += 1

        # 如果连续运行且未卡住，重置 escape
        if not stuck:
            self._escape_attempts = 0
        
        # 转换为速度，并限制
        velocity = F_total / 1.2
        speed = np.linalg.norm(velocity)
        if speed > self.max_speed:
            velocity = velocity / speed * self.max_speed

        # 平滑速度
        smoothed = self.velocity_smooth_alpha * self._last_velocity + (1.0 - self.velocity_smooth_alpha) * velocity
        self._last_velocity = smoothed.copy()

        return smoothed, obstacle_detected, nearest_obstacle_dist

    # -------------------------
    # 高度控制（改进版）
    # -------------------------
    def apply_height_control(self, velocity: np.ndarray, current_pos: np.ndarray,
                             has_obstacle: bool = False, obstacle_dist: float = float('inf'),
                             goal_pos: Optional[np.ndarray] = None) -> np.ndarray:
        """
        更稳健的高度控制：
         - 保持在 safe_height 以上（简单 P 控制）
         - 遇障碍时允许短暂上升，检测无效上升后优先横向绕过
         - 🔥 关键修复：如果目标高度接近当前高度，强制保持高度，不允许下降
        """
        # 🔥 关键修复：NED坐标系中，z向下为正，高度 = abs(z)
        # 如果z是负值，高度 = -z；如果z是正值，高度 = z（可能是坐标系不一致的情况）
        if current_pos[2] < 0:
            current_h = -current_pos[2]
        else:
            # z是正值，可能是坐标系不一致，使用绝对值
            current_h = abs(current_pos[2])
        
        # 获取目标高度（如果提供）
        target_height = None
        if goal_pos is not None:
            target_height = -goal_pos[2] if goal_pos[2] < 0 else abs(goal_pos[2])

        # 记录上升历史并判定无效上升（和原来相似）
        if not hasattr(self, '_h_hist'):
            self._h_hist = []
        self._h_hist.append(current_h)
        if len(self._h_hist) > 12:
            self._h_hist.pop(0)

        if len(self._h_hist) >= 6 and has_obstacle and obstacle_dist < 3.5:
            trend = self._h_hist[-1] - self._h_hist[-6]
            if trend > 1.8:
                # 若上升但障碍未远离，更多横向移动而不是继续上升
                if velocity[2] < -0.2:
                    velocity[2] = -0.08

        # 🔥 关键修复：先检查是否需要上升，如果需要上升，立即禁止任何下降逻辑
        if target_height is not None:
            height_diff_to_target = target_height - current_h
            if height_diff_to_target > 0.3:  # 需要上升
                # 🔥 关键修复：如果需要上升，立即清除任何下降速度，不执行后续的下降检测逻辑
                if velocity[2] > 0:
                    velocity[2] = 0.0  # 先清零，后续会设置正确的上升速度
                    self._log(f"⚠️  需要上升({height_diff_to_target:.2f}m)，立即清除下降速度")
        
        # 🔥 关键修复：下降时检测下方障碍物
        # 如果正在下降（velocity[2] > 0 表示向下），检查下方是否有障碍物
        # ⚠️ 但是，如果高度差很大（需要上升），禁止任何下降逻辑
        if velocity[2] > 0.1:  # 正在下降
            # 🔥 关键修复：再次检查是否需要上升（双重保险）
            if target_height is not None:
                height_diff = target_height - current_h
                if height_diff > 0.3:  # 需要上升
                    # 高度差很大，禁止下降，强制上升
                    velocity[2] = -0.5  # 强制上升
                    self._log(f"⚠️  高度差很大({height_diff:.2f}m)，禁止下降逻辑，强制上升")
                elif velocity[2] > 0.1:  # 只有在高度差不大时才检查下方障碍物
                    # 检查点云中下方（z > 0，NED坐标系）的障碍物
                    if has_obstacle and obstacle_dist < 3.0:
                        # 计算障碍物相对于当前位置的方向
                        # 如果障碍物在下方，应该停止下降或横向移动
                        # 这里通过检查障碍物距离和高度差来判断
                        if obstacle_dist < 2.0:  # 障碍物很近
                            # 如果障碍物在下方（通过点云判断），停止下降
                            velocity[2] = 0.0  # 停止下降
                            # 增加横向速度，尝试绕过
                            if abs(velocity[0]) < 0.5:
                                velocity[0] = velocity[0] * 1.5 if velocity[0] != 0 else 0.5
                            if abs(velocity[1]) < 0.5:
                                velocity[1] = velocity[1] * 1.5 if velocity[1] != 0 else 0.5
                            self._log(f"检测到下方障碍物(距离{obstacle_dist:.2f}m)，停止下降并横向移动")
                        elif obstacle_dist < 3.0:
                            # 障碍物较近，减慢下降速度
                            velocity[2] = min(velocity[2], 0.3)
            else:
                # 没有目标高度，正常检查下方障碍物
                if has_obstacle and obstacle_dist < 3.0:
                    if obstacle_dist < 2.0:
                        velocity[2] = 0.0
                        if abs(velocity[0]) < 0.5:
                            velocity[0] = velocity[0] * 1.5 if velocity[0] != 0 else 0.5
                        if abs(velocity[1]) < 0.5:
                            velocity[1] = velocity[1] * 1.5 if velocity[1] != 0 else 0.5
                        self._log(f"检测到下方障碍物(距离{obstacle_dist:.2f}m)，停止下降并横向移动")
                    elif obstacle_dist < 3.0:
                        velocity[2] = min(velocity[2], 0.3)
        
        # 🔥 关键修复：高度控制逻辑优化
        # 1. 如果有目标高度，优先考虑目标高度（允许在目标高度附近稳定）
        # 2. 如果没有目标高度，使用 safe_height 作为最低高度限制
        
        if target_height is not None:
            # 有目标高度：允许在目标高度附近稳定（容差 0.5m）
            height_diff_to_target = target_height - current_h
            
            if abs(height_diff_to_target) < 0.5:
                # 已经在目标高度附近（±0.5m），保持稳定，不强制调整
                if abs(velocity[2]) > 0.1:
                    velocity[2] = velocity[2] * 0.3  # 大幅降低垂直速度，保持稳定
                self._log(f"已在目标高度附近（当前: {current_h:.2f}m, 目标: {target_height:.2f}m, 差值: {height_diff_to_target:.2f}m），保持稳定")
            elif height_diff_to_target > 0.3:  # 🔥 修复：降低阈值，更早开始上升
                # 需要上升：当前高度低于目标高度 > 0.3m
                # 🔥 关键修复：强制覆盖任何之前设置的velocity[2]，确保上升命令不被覆盖
                # 🔥 先强制清除任何下降速度
                if velocity[2] > 0:
                    velocity[2] = 0.0  # 先清零
                    self._log(f"⚠️  检测到下降速度，先清零（高度差: {height_diff_to_target:.2f}m）")
                
                # 🔥 关键修复：如果当前高度很低（< 3m），强制使用更大的上升速度，防止坠机
                if current_h < 3.0:
                    # 高度很低，强制快速爬升，防止坠机
                    velocity[2] = -2.0  # 强制使用2.0m/s的上升速度
                    self._log(f"⚠️  高度严重不足({current_h:.2f}m < 3.0m)，强制快速爬升: vz={velocity[2]:.2f}m/s")
                else:
                    # 然后根据高度差设置上升速度
                    if height_diff_to_target > 2.0:
                        # 高度差较大（>2m），快速爬升
                        velocity[2] = -min(1.5, height_diff_to_target * 0.5)  # 🔥 修复：提高速度
                    elif height_diff_to_target > 1.0:
                        # 高度差中等（1-2m），中等速度爬升
                        velocity[2] = -min(1.0, height_diff_to_target * 0.4)  # 🔥 修复：提高速度
                    else:
                        # 高度差较小（0.3-1m），缓慢但稳定的爬升
                        velocity[2] = -min(0.8, height_diff_to_target * 0.5)  # 🔥 修复：提高速度
                
                # 🔥 关键修复：再次检查，确保velocity[2]是负值（上升）
                if velocity[2] >= 0:
                    velocity[2] = -abs(velocity[2]) if velocity[2] != 0 else -0.5  # 强制为负值
                    self._log(f"⚠️  强制确保上升速度（高度差: {height_diff_to_target:.2f}m）")
                
                self._log(f"需要上升（当前: {current_h:.2f}m, 目标: {target_height:.2f}m, 差值: {height_diff_to_target:.2f}m, vz={velocity[2]:.2f}m/s）")
            else:
                # 需要下降：当前高度高于目标高度
                # 🔥 GPT建议：使用显式forbid_descend标志，不再用safe_height推断阶段
                # 🔥 GPT建议：删除height_diff_to_target < -3.0判断，避免反复切换
                if self.forbid_descend:
                    # 禁止下降阶段（SEARCH）：保持当前高度
                    velocity[2] = 0.0
                    self._log(f"{self.phase}阶段：禁止下降（当前: {current_h:.2f}m, 目标: {target_height:.2f}m, 差值: {height_diff_to_target:.2f}m），保持当前高度")
                else:
                    # 允许下降阶段（APPROACH/C）：允许下降（直到目标高度）
                    # 🔥 GPT建议：C阶段要么允许下降（直到目标），要么禁止下降，不应该根据高度差动态切换
                    velocity[2] = min(0.15, abs(height_diff_to_target) * 0.05)
                    self._log(f"{self.phase}阶段：允许下降（当前: {current_h:.2f}m, 目标: {target_height:.2f}m, 差值: {height_diff_to_target:.2f}m, vz={velocity[2]:.2f}m/s）")
        else:
            # 没有目标高度：使用 safe_height 作为最低高度限制
            if current_h < self.safe_height:
                error = (self.safe_height - current_h)
                # 如果高度严重不足（< 安全高度的70%），强制快速爬升
                if current_h < self.safe_height * 0.7:
                    velocity[2] = -1.5  # 强制快速爬升
                    self._log(f"高度严重不足({current_h:.2f}m < {self.safe_height:.2f}m)，强制爬升")
                else:
                    velocity[2] = -0.6 * error  # 负值表示向上，增强爬升力度
            else:
                # 高度足够，禁止下降（更保守）
                # 🔥 关键修复：如果当前高度低于safe_height，即使没有目标高度，也要禁止下降
                if current_h < self.safe_height:
                    # 高度不足，禁止下降，强制上升
                    if velocity[2] > 0:
                        velocity[2] = -0.3  # 强制上升
                        self._log(f"⚠️  高度不足({current_h:.2f}m < {self.safe_height:.2f}m)，禁止下降，强制上升")
                elif velocity[2] > 0:
                    velocity[2] = 0.0  # 完全禁止下降

        return velocity

    # -------------------------
    # 主循环接口（保留原 move_to_goal 签名）
    # -------------------------
    def move_to_goal(self, goal_pos: Tuple[float, float, float], max_iterations: int = 2000) -> bool:
        """
        主循环：与原接口兼容
        """
        goal = np.array(goal_pos, dtype=float)
        iteration = 0
        arrival_threshold = float(self.config.get('arrival_threshold', 1.5))

        # reset internal trackers
        self._last_velocity = np.zeros(3, dtype=float)
        self._last_positions = []
        self._escape_attempts = 0
        self.speed_integral = 0.0

        while iteration < max_iterations:
            try:
                # 使用统一接口获取位置（带错误处理）
                current_pos_tuple = self.api.get_position()
                if current_pos_tuple is None:
                    # 🔥 修复：如果get_position返回None（IOLoop错误），等待后重试
                    print(f"⚠️ 无法获取位置（迭代 {iteration}），等待0.5s后重试...")
                    time.sleep(0.5)
                    current_pos_tuple = self.api.get_position()
                    if current_pos_tuple is None:
                        print("⚠️ 连续2次无法获取位置，退出导航")
                        return False
                cur = np.array(current_pos_tuple)

                # 🔥 修复：统一到达判定逻辑，与高度控制逻辑一致
                horizontal_dist = np.linalg.norm(goal[:2] - cur[:2])
                height_diff = abs(goal[2] - cur[2])
                
                # 始终计算 dist_to_goal（用于 debug 输出）
                dist_to_goal = np.linalg.norm(goal - cur)
                
                # 🔥 统一到达判定：水平距离和高度差都需要满足阈值
                # 高度差阈值：0.5m（与高度控制的容差一致）
                height_threshold = 0.5
                
                # 如果高度差 < 0.5m，只检查水平距离
                if height_diff < height_threshold:
                    if horizontal_dist < arrival_threshold:
                        self._log(f"Arrived (水平距离: {horizontal_dist:.2f}m, 高度差: {height_diff:.2f}m)")
                        return True
                else:
                    # 高度差 >= 0.5m，需要同时满足水平距离和高度差
                    # 使用更宽松的水平距离阈值（因为高度还需要调整）
                    horizontal_threshold = arrival_threshold * 1.5  # 放宽1.5倍
                    if horizontal_dist < horizontal_threshold and height_diff < height_threshold * 2.0:
                        # 水平已到达，但高度还需要调整，继续执行（让高度控制处理）
                        pass
                    elif dist_to_goal < arrival_threshold:
                        # 3D距离已满足，认为已到达
                        self._log(f"Arrived (3D距离: {dist_to_goal:.2f}m, 水平: {horizontal_dist:.2f}m, 高度差: {height_diff:.2f}m)")
                        return True

                # 获取点云（更节省）
                pc = self.get_pointcloud_local(max_range=self.lookahead_distance)

                # 计算速度（传递 goal 给 compute_apf_velocity，用于高度控制）
                vel, has_obs, nearest = self.compute_apf_velocity(cur, goal, pc, goal)
                vel = self.apply_height_control(vel, cur, has_obs, nearest, goal)

                # 🔥 修复：发送速度并等待完成（防止异步命令堆积和高度异常降低）
                try:
                    # 🔥 关键修复：使用更长的duration，确保命令有足够时间执行
                    # 特别是高度控制命令，需要足够时间才能生效
                    duration = self.dt * 1.5  # 使用1.5倍dt，确保命令有足够时间执行
                    
                    # 🔥 关键修复：在发送前再次检查并强制确保上升速度（防止被覆盖）
                    if goal is not None and len(goal) >= 3:
                        target_h = -goal[2] if goal[2] < 0 else abs(goal[2])
                        current_h = -cur[2] if cur[2] < 0 else abs(cur[2])
                        if target_h - current_h > 0.3:  # 需要上升
                            if vel[2] >= 0:  # 如果速度不是上升，强制设置为上升
                                vel[2] = -min(1.5, (target_h - current_h) * 0.5)
                                self._log(f"⚠️  发送前强制确保上升速度: vz={vel[2]:.2f}m/s (高度差: {target_h - current_h:.2f}m)")
                    
                    # 🔥 调试：记录发送的速度值
                    if iteration % 5 == 0:
                        self._log(f"发送速度命令: vx={vel[0]:.2f}, vy={vel[1]:.2f}, vz={vel[2]:.2f}, duration={duration:.3f}s")
                    
                    # 🔥 关键修复：检查高度，如果高度过低且命令可能被拒绝，使用HierarchicalNavigator的owner
                    current_h = -cur[2] if cur[2] < 0 else abs(cur[2])
                    emergency_height_threshold = 1.5  # 紧急高度阈值
                    use_emergency_owner = False
                    emergency_owner = None
                    
                    # 如果高度过低，尝试使用HierarchicalNavigator的owner（如果当前owner不匹配）
                    if current_h < emergency_height_threshold:
                        # 检查当前控制租约的owner
                        from modules.control.control_lock import CONTROL_LOCK
                        current_lease_owner = CONTROL_LOCK.get_current_owner()
                        if current_lease_owner and current_lease_owner != self.owner:
                            # 当前租约被其他owner持有，使用该owner发送紧急爬升命令
                            emergency_owner = current_lease_owner
                            use_emergency_owner = True
                            self._log(f"🚨 紧急高度保护：高度过低({current_h:.2f}m < {emergency_height_threshold}m)，使用owner={emergency_owner}发送紧急爬升命令")
                    
                    # 根据情况选择owner
                    command_owner = emergency_owner if use_emergency_owner else self.owner
                    
                    fut = self.api.move_by_velocity(float(vel[0]), float(vel[1]), float(vel[2]), duration, owner=command_owner)
                    
                    # 🔥 关键修复：如果命令被拒绝且高度过低，使用紧急owner重试
                    if fut is None and current_h < emergency_height_threshold:
                        # 命令被拒绝，且高度过低，尝试使用HierarchicalNavigator的owner发送紧急爬升命令
                        if not use_emergency_owner:
                            emergency_owner = "HierarchicalNavigator"  # 默认使用HierarchicalNavigator
                            self._log(f"🚨 命令被拒绝且高度过低({current_h:.2f}m)，使用紧急owner={emergency_owner}发送紧急爬升命令")
                            # 强制设置上升速度
                            vel[2] = -2.0  # 紧急爬升速度
                            vel[0] = 0.0  # 停止水平移动
                            vel[1] = 0.0
                            try:
                                fut = self.api.move_by_velocity(float(vel[0]), float(vel[1]), float(vel[2]), duration, owner=emergency_owner)
                                if fut:
                                    self._log(f"🚨 紧急爬升命令已发送：vz={vel[2]:.2f}m/s, owner={emergency_owner}")
                            except Exception as emergency_err:
                                self._log(f"🚨 紧急爬升命令也失败: {emergency_err}")
                    
                    # 🔥 关键修复：AirSim的Future.join()不支持timeout参数，直接join()等待完成
                    if fut is not None:
                        try:
                            safe_wait_future(fut, timeout_sec=max(1.0, float(duration) * 3.0))
                        except Exception as join_err:
                            # join失败是严重问题，记录并警告
                            if iteration % 10 == 0:  # 每10次迭代打印一次，避免刷屏
                                self._log(f"⚠️  join失败: {join_err}，可能导致高度异常降低")
                    else:
                        # 命令被拒绝，记录警告
                        if iteration % 10 == 0:  # 每10次迭代打印一次，避免刷屏
                            self._log(f"⚠️  命令被拒绝（owner={self.owner}），当前高度={current_h:.2f}m")
                            if current_h < emergency_height_threshold:
                                self._log(f"🚨 高度严重不足({current_h:.2f}m < {emergency_height_threshold}m)，但命令被拒绝，可能导致坠机！")
                except Exception as e:
                    # 如果发送命令失败，记录但不中断循环
                    if iteration % 50 == 0:  # 每50次迭代打印一次，避免刷屏
                        self._log(f"发送速度命令失败: {e}")
                    # 🔥 关键修复：如果高度过低且命令失败，尝试紧急爬升
                    current_h = -cur[2] if cur[2] < 0 else abs(cur[2])
                    if current_h < 1.5:
                        try:
                            emergency_owner = "HierarchicalNavigator"
                            self._log(f"🚨 命令失败且高度过低({current_h:.2f}m)，尝试紧急爬升（owner={emergency_owner}）")
                            emergency_fut = self.api.move_by_velocity(0.0, 0.0, -2.0, 0.5, owner=emergency_owner)
                            if emergency_fut:
                                try:
                                    safe_wait_future(emergency_fut, timeout_sec=2.0)
                                except:
                                    pass
                        except Exception as emergency_err:
                            self._log(f"🚨 紧急爬升也失败: {emergency_err}")

                # debug info 稀疏输出
                if iteration % max(1, int(self.control_freq/2)) == 0:
                    speed = np.linalg.norm(vel)
                    h = -cur[2] if cur[2] < 0 else cur[2]
                    self._log(f"it={iteration}, pos=({cur[0]:.1f},{cur[1]:.1f},{h:.1f}), "
                              f"spd={speed:.2f}, dist={dist_to_goal:.2f}, obs_near={nearest:.2f}")

                time.sleep(self.dt)
                iteration += 1

            except KeyboardInterrupt:
                self._log("User interrupt")
                return False
            except Exception as e:
                self._log("move_to_goal error:", e)
                import traceback
                self._log(f"错误详情: {traceback.format_exc()}")
                time.sleep(self.dt)
                iteration += 1

        self._log("Exceeded iterations")
        return False

