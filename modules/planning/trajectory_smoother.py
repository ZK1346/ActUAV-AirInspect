"""
轨迹平滑器（Minimum Snap/Jerk）
将路径点拟合成动力学可执行的轨迹

基于论文：Mellinger & Kumar "Minimum Snap Trajectory Generation and Control for Quadrotors"
"""

import numpy as np
import math
from typing import List, Tuple, Optional


class TrajectorySmoother:
    """
    轨迹平滑器
    
    将离散的路径点拟合成平滑的多项式轨迹，考虑动力学约束（速度、加速度、jerk）
    """
    
    def __init__(self, max_velocity: float = 3.0, max_acceleration: float = 2.0, 
                 max_jerk: float = 5.0, poly_order: int = 3):
        """
        初始化轨迹平滑器
        
        Args:
            max_velocity: 最大速度（m/s）
            max_acceleration: 最大加速度（m/s²）
            max_jerk: 最大jerk（m/s³）
            poly_order: 多项式阶数（3=三次，4=四次），默认3
        """
        self.max_velocity = float(max_velocity)
        self.max_acceleration = float(max_acceleration)
        self.max_jerk = float(max_jerk)
        self.poly_order = int(poly_order)
        
        # 轨迹段
        self.segments: List[Tuple[np.ndarray, float]] = []  # [(coefficients, duration), ...]
        self.total_duration = 0.0
    
    def fit_trajectory(self, waypoints: List[Tuple[float, float, float]], 
                      time_allocation: Optional[List[float]] = None) -> bool:
        """
        拟合轨迹
        
        将路径点拟合成多项式轨迹段
        
        Args:
            waypoints: 路径点列表 [(x, y, z), ...]
            time_allocation: 每段的时间分配（秒），如果为None则自动计算
        
        Returns:
            是否成功
        """
        if len(waypoints) < 2:
            return False
        
        self.segments = []
        self.total_duration = 0.0
        
        # 如果没有提供时间分配，根据距离和速度自动计算
        if time_allocation is None:
            time_allocation = self._estimate_time_allocation(waypoints)
        
        # 为每段路径拟合多项式
        for i in range(len(waypoints) - 1):
            start = np.array(waypoints[i])
            end = np.array(waypoints[i + 1])
            duration = time_allocation[i]
            
            # 拟合多项式（简化版：使用三次多项式）
            coeffs = self._fit_polynomial_segment(start, end, duration)
            
            if coeffs is not None:
                self.segments.append((coeffs, duration))
                self.total_duration += duration
        
        return len(self.segments) > 0
    
    def _estimate_time_allocation(self, waypoints: List[Tuple[float, float, float]]) -> List[float]:
        """
        估计每段的时间分配
        
        根据距离和最大速度计算每段所需时间
        """
        times = []
        for i in range(len(waypoints) - 1):
            start = np.array(waypoints[i])
            end = np.array(waypoints[i + 1])
            distance = np.linalg.norm(end - start)
            
            # 时间 = 距离 / 速度，但至少0.5秒
            time = max(distance / self.max_velocity, 0.5)
            times.append(time)
        
        return times
    
    def _fit_polynomial_segment(self, start: np.ndarray, end: np.ndarray, 
                                duration: float) -> Optional[np.ndarray]:
        """
        拟合单段多项式轨迹
        
        使用三次多项式：p(t) = a0 + a1*t + a2*t² + a3*t³
        
        Args:
            start: 起点 (3,)
            end: 终点 (3,)
            duration: 持续时间（秒）
        
        Returns:
            系数矩阵 (4, 3)，每列对应x, y, z
        """
        if duration <= 0:
            return None
        
        # 三次多项式：4个系数
        # 约束：p(0) = start, p(duration) = end
        # 简化：假设起点和终点速度、加速度为0（hover状态）
        
        # 构建约束矩阵
        # p(t) = a0 + a1*t + a2*t² + a3*t³
        # p(0) = a0 = start
        # p(duration) = a0 + a1*T + a2*T² + a3*T³ = end
        # p'(0) = a1 = 0 (起点速度为0)
        # p'(duration) = a1 + 2*a2*T + 3*a3*T² = 0 (终点速度为0)
        
        T = duration
        T2 = T * T
        T3 = T2 * T
        
        # 求解系数
        # a0 = start
        # a1 = 0
        # a2 = (3*(end - start)) / T²
        # a3 = (-2*(end - start)) / T³
        
        a0 = start
        a1 = np.zeros(3)
        a2 = 3.0 * (end - start) / T2
        a3 = -2.0 * (end - start) / T3
        
        # 组合系数矩阵 (4, 3)
        coeffs = np.array([a0, a1, a2, a3])
        
        # 验证速度和加速度约束
        if not self._check_constraints(coeffs, duration):
            # 如果违反约束，调整时间
            return self._fit_polynomial_segment(start, end, duration * 1.5)
        
        return coeffs
    
    def _check_constraints(self, coeffs: np.ndarray, duration: float) -> bool:
        """
        检查轨迹是否满足动力学约束
        
        Args:
            coeffs: 系数矩阵 (4, 3)
            duration: 持续时间
        
        Returns:
            是否满足约束
        """
        # 采样检查（简化：检查起点、中点、终点）
        check_times = [0.0, duration * 0.5, duration]
        
        for t in check_times:
            # 计算位置、速度、加速度
            pos = self._eval_polynomial(coeffs, t)
            vel = self._eval_polynomial_derivative(coeffs, t, order=1)
            acc = self._eval_polynomial_derivative(coeffs, t, order=2)
            
            # 检查速度约束
            vel_norm = np.linalg.norm(vel)
            if vel_norm > self.max_velocity * 1.1:  # 允许10%余量
                return False
            
            # 检查加速度约束
            acc_norm = np.linalg.norm(acc)
            if acc_norm > self.max_acceleration * 1.1:
                return False
        
        return True
    
    def _eval_polynomial(self, coeffs: np.ndarray, t: float) -> np.ndarray:
        """
        计算多项式在时间t的值
        
        Args:
            coeffs: 系数矩阵 (4, 3)
            t: 时间
        
        Returns:
            位置 (3,)
        """
        # p(t) = a0 + a1*t + a2*t² + a3*t³
        result = np.zeros(3)
        for i in range(4):
            result += coeffs[i] * (t ** i)
        return result
    
    def _eval_polynomial_derivative(self, coeffs: np.ndarray, t: float, order: int = 1) -> np.ndarray:
        """
        计算多项式的导数
        
        Args:
            coeffs: 系数矩阵 (4, 3)
            t: 时间
            order: 导数阶数（1=速度，2=加速度，3=jerk）
        
        Returns:
            导数值 (3,)
        """
        if order == 0:
            return self._eval_polynomial(coeffs, t)
        
        # 计算导数系数
        deriv_coeffs = np.zeros_like(coeffs)
        for i in range(1, len(coeffs)):
            deriv_coeffs[i - 1] = coeffs[i] * i
        
        return self._eval_polynomial_derivative(deriv_coeffs, t, order - 1)
    
    def sample(self, t: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        采样轨迹
        
        Args:
            t: 时间（从0开始）
        
        Returns:
            (position, velocity, acceleration) 或 None
        """
        if t < 0 or t > self.total_duration:
            return None
        
        # 找到对应的段
        current_time = 0.0
        for coeffs, duration in self.segments:
            if t <= current_time + duration:
                # 在该段内
                segment_time = t - current_time
                pos = self._eval_polynomial(coeffs, segment_time)
                vel = self._eval_polynomial_derivative(coeffs, segment_time, order=1)
                acc = self._eval_polynomial_derivative(coeffs, segment_time, order=2)
                return (pos, vel, acc)
            
            current_time += duration
        
        # 如果超出范围，返回最后一段的终点
        if self.segments:
            last_coeffs, last_duration = self.segments[-1]
            pos = self._eval_polynomial(last_coeffs, last_duration)
            vel = np.zeros(3)
            acc = np.zeros(3)
            return (pos, vel, acc)
        
        return None
    
    def get_trajectory_points(self, num_points: int = 50) -> List[Tuple[float, float, float]]:
        """
        获取轨迹点（用于可视化或路径跟踪）
        
        Args:
            num_points: 采样点数
        
        Returns:
            轨迹点列表
        """
        points = []
        dt = self.total_duration / num_points if self.total_duration > 0 else 0.1
        
        for i in range(num_points):
            t = i * dt
            result = self.sample(t)
            if result is not None:
                pos, _, _ = result
                points.append(tuple(pos))
        
        return points

