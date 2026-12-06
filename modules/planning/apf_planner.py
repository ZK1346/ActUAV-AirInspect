"""
APF（人工势场法）路径规划器

职责：纯算法实现，不依赖API层
- 计算APF势场力（引力+斥力）
- 安全修正（角度惩罚、高度管理）
- 速度平滑（低通滤波）
"""

import numpy as np
from typing import Tuple, Optional
import random


class APFPlanner:
    """
    APF路径规划器
    
    三层结构：
    - B层（目标方向）：计算APF势场，输出"想往哪儿走"
    - A层（安全修正）：防撞矫正/竖直升降
    - S层（速度平滑）：速度一阶低通滤波
    """
    
    def __init__(self, 
                 k_attr: float = 1.5,
                 k_rep: float = 2.0,
                 repulsive_range: float = 4.5,
                 safe_altitude: float = 10.0,
                 max_altitude: float = 20.0,
                 lock_height: bool = True,
                 vertical_avoidance_speed: float = 0.8,
                 filter_alpha: float = 0.7,  # 🔥 默认0.7，与simple版本一致
                 n_power: float = 2.0,
                 apf_safe_distance: Optional[float] = None,
                 apf_d_min: float = 0.05):
        """
        初始化APF规划器
        
        Args:
            k_attr: 引力系数（朝向目标）
            k_rep: 斥力系数（远离障碍物）
            repulsive_range: 斥力作用范围（米）
            safe_altitude: 安全高度（米）
            max_altitude: 最大高度（米）
            lock_height: 是否锁定高度
            vertical_avoidance_speed: 垂直避障速度（m/s）
            filter_alpha: 速度平滑系数（0-1，越大越灵敏）
            n_power: 目标距离加权指数 d_g^n，靠近目标时衰减斥力缓解目标不可达
            apf_safe_distance: 斥力影响半径 rho0（与经典 APF 中 1/d-1/rho0 一致）；默认等于 repulsive_range
            apf_d_min: 与障碍物距离下限，避免奇点
        """
        self.k_attr = k_attr
        self.k_rep = k_rep
        self.repulsive_range = repulsive_range
        self.n_power = float(n_power)
        self.safe_distance = float(apf_safe_distance) if apf_safe_distance is not None else float(repulsive_range)
        self.apf_d_min = float(apf_d_min)
        self.safe_altitude = safe_altitude
        self.max_altitude = max_altitude
        self.lock_height = lock_height
        self.vertical_avoidance_speed = vertical_avoidance_speed
        self.filter_alpha = filter_alpha
        
        # 速度平滑状态
        self._prev_velocity = np.array([0.0, 0.0, 0.0], dtype=float)
        # 转弯检测状态
        self._prev_apf_direction = None
    
    def compute_apf(self, 
                    lidar_points: np.ndarray, 
                    current_pos: np.ndarray, 
                    goal_pos: np.ndarray, 
                    max_speed: float) -> np.ndarray:
        """
        B层：计算APF方向（目标方向）
        
        作用：由APF输出，"想往哪儿走"
        
        Args:
            lidar_points: LiDAR点云（世界坐标，N×3）
            current_pos: 当前位置（世界坐标，3D）
            goal_pos: 目标位置（世界坐标，3D）
            max_speed: 最大速度（m/s）
        
        Returns:
            3D速度向量（APF原始输出，未经过安全修正）
        """
        current_pos = np.array(current_pos, dtype=float)
        goal_pos = np.array(goal_pos, dtype=float)
        
        # ========== 性能优化：限制点云数量，避免转弯时过载 ==========
        MAX_POINTS = 500  # 最多处理500个点，避免循环过载
        if len(lidar_points) > MAX_POINTS:
            # 选择最近的N个点（优先处理最近的障碍物）
            lidar_array = np.array(lidar_points, dtype=float)
            if lidar_array.ndim == 1 and lidar_array.size == 3:
                lidar_array = lidar_array.reshape(1, 3)
            dists = np.linalg.norm(lidar_array - current_pos, axis=1)
            nearest_indices = np.argsort(dists)[:MAX_POINTS]
            lidar_points = lidar_array[nearest_indices]
        else:
            lidar_points = np.array(lidar_points, dtype=float)
            if lidar_points.ndim == 1 and lidar_points.size == 3:
                lidar_points = lidar_points.reshape(1, 3)
        
        # ========== ① 计算引力（朝向目标） ==========
        to_goal = goal_pos - current_pos
        dist_to_goal = np.linalg.norm(to_goal) + 1e-6
        F_attr = self.k_attr * to_goal / dist_to_goal  # 引力方向：朝向目标
        
        # ========== ② 计算3D斥力（远离障碍物） ==========
        F_rep = np.zeros(3, dtype=float)
        safe_range = self.repulsive_range
        rho0 = max(self.safe_distance, self.apf_d_min * 2.0)
        inv_rho0 = 1.0 / rho0
        d_g = float(dist_to_goal)
        goal_weight = d_g ** self.n_power
        safe_floor_margin = 1.5  # 地面安全边距（米），下方障碍物在此范围内才减弱斥力
        
        # ⚠️ 修复：限制斥力累积，避免斥力过大导致方向错误
        max_repulsive_force = 5.0  # 单个障碍物的最大斥力贡献（限制过大的斥力）
        repulsive_count = 0  # 统计有效障碍物数量
        min_distance = float('inf')  # 用于调试：记录最近障碍物距离
        points_in_range = 0  # 用于调试：统计在范围内的点数
        
        if len(lidar_points) > 0:
            for obstacle_point in lidar_points:
                obstacle_point = np.array(obstacle_point, dtype=float)
                diff = current_pos - obstacle_point  # 从障碍物指向无人机（3D向量）
                d_raw = float(np.linalg.norm(diff))
                d = max(d_raw, self.apf_d_min)
                
                # 调试：记录最近距离
                if d_raw < min_distance:
                    min_distance = d_raw
                
                # 只处理影响范围内的障碍物（与 repulsive_range 一致的可视范围）
                if d_raw < safe_range:
                    points_in_range += 1
                    # 🔥 3D挑战②：处理3D探测盲区（减弱来自地面的斥力）
                    height_diff = current_pos[2] - obstacle_point[2]  # 高度差（正数=障碍物在下方）
                    k_rep_z = 1.0  # Z方向斥力系数
                    
                    if height_diff > safe_floor_margin:
                        k_rep_z = 0.1
                    elif height_diff < -2.0:
                        k_rep_z = 1.0
                    
                    # 距离加权改进型 APF 斥力标量（论文：靠近目标时 d_g^n 衰减斥力，缓解目标不可达）
                    bracket = max(0.0, (1.0 / d) - inv_rho0)
                    magnitude = (
                        self.k_rep
                        * bracket
                        * (1.0 / (d ** 2))
                        * goal_weight
                    )
                    direction = diff / (d + 1e-9)
                    repulsive_force_3d = magnitude * direction
                    
                    force_magnitude = float(np.linalg.norm(repulsive_force_3d))
                    if force_magnitude > max_repulsive_force:
                        repulsive_force_3d = repulsive_force_3d / force_magnitude * max_repulsive_force
                    
                    repulsive_force_3d[2] *= k_rep_z
                    
                    F_rep += repulsive_force_3d
                    repulsive_count += 1
        
        # ⚠️ 修复：限制总斥力大小，确保引力始终占主导
        # 如果总斥力超过引力的3倍，进行归一化限制
        F_attr_magnitude = np.linalg.norm(F_attr)
        F_rep_magnitude = np.linalg.norm(F_rep)
        
        # ⚠️ 修复：如果斥力过大，限制为引力的2.0倍（允许更强的避障反应）
        # 当遇到障碍物时，斥力应该能够主导方向，避免犹豫
        if F_rep_magnitude > F_attr_magnitude * 2.5 and F_rep_magnitude > 1e-6:
            # 限制总斥力不超过引力的2.0倍（允许更强的避障反应）
            max_total_rep = F_attr_magnitude * 2.0
            F_rep = F_rep / F_rep_magnitude * max_total_rep
            if not hasattr(self, '_rep_limited_count'):
                self._rep_limited_count = 0
            self._rep_limited_count += 1
        
        # ========== ③ 高度势场（保持目标高度） ==========
        # 如果高度锁定，不计算高度势场（由安全过滤器处理）
        if self.lock_height:
            height_force = np.array([0.0, 0.0, 0.0])
        else:
            # AirSim NED坐标系：Z向下为正
            # 计算实际高度差
            if goal_pos[2] >= 0:
                goal_height = goal_pos[2]  # 在地面或地面以下
            else:
                goal_height = -goal_pos[2]  # 在地面以上
            if current_pos[2] >= 0:
                current_height = current_pos[2]  # 在地面或地面以下
            else:
                current_height = -current_pos[2]  # 在地面以上
            
            # 高度误差（实际高度差）
            height_error_actual = goal_height - current_height
            # 转换为AirSim Z坐标差（NED坐标系）
            # 如果目标高度更高，需要Z更负（向上），所以height_force[2]应该是负值
            height_error_z = -height_error_actual  # NED坐标系转换
            
            k_height = 0.35  # 高度势场系数
            height_force = np.array([0.0, 0.0, k_height * height_error_z])
        
        # ========== ④ 合成总力并归一化 ==========
        F_total = F_attr + F_rep + height_force
        F_norm = np.linalg.norm(F_total)
        if F_norm > 1e-6:
            F_dir = F_total / F_norm
        else:
            # 如果总力为0，使用目标方向
            F_dir = to_goal / dist_to_goal
        
        # ⚠️ 调试：检查力的计算（每50次打印一次，更频繁）
        if not hasattr(self, '_debug_counter'):
            self._debug_counter = 0
            self._rep_limited_count = 0
        self._debug_counter += 1
        if self._debug_counter % 50 == 0:  # 改为每50次打印一次
            F_attr_mag = np.linalg.norm(F_attr)
            F_rep_mag = np.linalg.norm(F_rep)
            F_total_mag = np.linalg.norm(F_total)
            print(f"  🔍 [APF调试] 引力F_attr: {F_attr[:2]} (大小:{F_attr_mag:.2f}), 斥力F_rep: {F_rep[:2]} (大小:{F_rep_mag:.2f}), 总力F_total: {F_total[:2]} (大小:{F_total_mag:.2f})")
            print(f"        方向F_dir: {F_dir[:2]}, 目标方向to_goal: {to_goal[:2]}, 距离: {dist_to_goal:.2f}m")
            print(f"        点云: {len(lidar_points)}个, 范围内: {points_in_range}个, 最近障碍: {min_distance:.2f}m, 斥力范围: {safe_range:.1f}m, 斥力限制次数: {getattr(self, '_rep_limited_count', 0)}")
            # 如果最近障碍物距离异常，打印前5个最近点的坐标
            if min_distance > safe_range and len(lidar_points) > 0:
                lidar_array = np.array(lidar_points, dtype=float)
                if lidar_array.ndim == 2:
                    dists = np.linalg.norm(lidar_array - current_pos, axis=1)
                    nearest_indices = np.argsort(dists)[:5]
                    print(f"        ⚠️  最近5个点距离: {dists[nearest_indices]}")
                    print(f"        ⚠️  当前位置: {current_pos}, 最近点坐标: {lidar_array[nearest_indices[0]] if len(nearest_indices) > 0 else 'N/A'}")
        
        # ========== ⑤ 计算速度大小（简化版，类似simple_avoidance） ==========
        # 🔥 简化速度计算：直接使用max_speed，让速度平滑层处理细节
        # 这样更稳定，不会因为复杂的速度计算导致抖动
        base_speed = max_speed
        
        # ========== ⑥ 计算初始速度（简化版） ==========
        # 🔥 简化：直接使用方向+速度，类似simple_avoidance
        v = F_dir * base_speed
        
        # ========== ⑦ 局部极值处理（避免卡死） ==========
        # 🔥 3D挑战③：3D局部极值更严重，添加小扰动避免卡死
        # ⚠️ 测试：临时关闭随机扰动，看是否是方向抖动的原因
        # epsilon = 0.02  # 扰动幅度（m/s），从0.08降到0.02，避免与smooth层冲突
        # # 只在XY平面添加扰动，Z轴由高度锁定控制
        # random_vec = np.array([
        #     random.uniform(-1, 1),
        #     random.uniform(-1, 1),
        #     0.0  # Z轴不添加随机扰动
        # ])
        # random_vec = random_vec / (np.linalg.norm(random_vec) + 1e-6)
        # v += epsilon * random_vec
        # 临时关闭随机扰动，测试方向稳定性
        
        # ========== ⑧ 限制最大速度 ==========
        v_norm = np.linalg.norm(v)
        if v_norm > max_speed:
            v = v / v_norm * max_speed
        
        return v
    
    def apply_safety_filters(self, 
                            v_apf: np.ndarray, 
                            lidar_points: np.ndarray, 
                            current_pos: np.ndarray, 
                            forward_blocked: bool, 
                            max_speed: float) -> np.ndarray:
        """
        A层：安全修正（防撞矫正/竖直升降）
        
        作用：对APF输出进行安全修正
        
        Args:
            v_apf: APF输出的速度向量
            lidar_points: LiDAR点云（用于角度惩罚）
            current_pos: 当前位置
            forward_blocked: 前方是否被阻挡
            max_speed: 最大速度
        
        Returns:
            修正后的速度向量
        """
        v = np.array(v_apf, dtype=float).copy()
        current_pos = np.array(current_pos, dtype=float)
        
        # ========== ① 角度惩罚（避免贴着树擦边） ==========
        if len(lidar_points) > 0 and np.linalg.norm(v) > 0.1:
            min_dist = float('inf')
            nearest_obstacle_dir = None
            safe_range = self.repulsive_range
            
            for obstacle_point in lidar_points:
                obstacle_point = np.array(obstacle_point, dtype=float)
                to_obstacle = current_pos - obstacle_point
                d = np.linalg.norm(to_obstacle)
                
                if d < min_dist and d < safe_range:
                    min_dist = d
                    nearest_obstacle_dir = to_obstacle / (d + 1e-6)
            
            if nearest_obstacle_dir is not None:
                v_dir = v / (np.linalg.norm(v) + 1e-6)
                obstacle_dir = -nearest_obstacle_dir  # 从无人机指向障碍物
                
                # 使用3D向量计算夹角（不只是2D）
                cos_angle = np.clip(np.dot(v_dir, obstacle_dir), -1.0, 1.0)
                angle_penalty = 1.0 - 0.45 * cos_angle
                angle_penalty = np.clip(angle_penalty, 0.3, 1.0)
                
                v = v * angle_penalty
        
        # ========== ② 高度管理和Z轴限制 ==========
        # AirSim NED坐标系：Z向下为正
        # 🔥 关键修复：正确计算高度
        # Z < 0 表示在地面上方，高度 = -Z
        # Z >= 0 表示在地面或地面下方（异常），高度 = Z
        if current_pos[2] < 0:
            current_height = float(-current_pos[2])  # 正常情况：在地面上方
        else:
            current_height = float(current_pos[2])  # 异常情况：已撞地或在地面下方
            # 如果高度<0.5m，说明已经撞地，强制上升
            if current_height < 0.5:
                v[2] = -1.5  # 紧急上升1.5m/s
                return v
        height_below_safe = current_height < (self.safe_altitude - 1.0)
        max_climb_rate = 1.2  # 最大上升速度（m/s）
        max_descend_rate = -0.8  # 最大下降速度（m/s），更保守
        
        if forward_blocked:
            # 前方被阻挡：强制上升避障
            # AirSim中上升需要负Z速度
            if height_below_safe:
                v[2] = -min(self.vertical_avoidance_speed * 1.5, max_climb_rate)
            else:
                v[2] = -min(self.vertical_avoidance_speed, max_climb_rate)
        elif height_below_safe:
            # 强制上升到安全高度
            # AirSim中上升需要负Z速度
            height_error = self.safe_altitude - current_height
            if height_error > 5.0:
                v[2] = -min(self.vertical_avoidance_speed * 1.5, max_climb_rate)
            elif height_error > 2.0:
                v[2] = -min(self.vertical_avoidance_speed * 1.2, max_climb_rate)
            else:
                v[2] = -min(self.vertical_avoidance_speed, max_climb_rate)
        elif self.lock_height:
            # 🔥 高度锁定：保持在20m巡航高度
            # 如果高度过高（>25m），强制下降；如果高度正常，保持
            if current_height > 25.0:
                # 高度过高，强制下降
                height_error = 20.0 - current_height  # 目标20m
                # 下降速度：Kp * error，但限制最大下降速度
                v[2] = max(0.3, min(0.8, height_error * 0.2))  # 下降速度0.3-0.8m/s
            elif current_height < 17.0:
                # 高度过低，强制上升
                height_error = 20.0 - current_height
                v[2] = -min(0.8, abs(height_error) * 0.2)  # 上升速度，负值
            else:
                v[2] = 0.0  # 高度锁定：AirSim中Z=0表示保持高度
        else:
            # 🔥 3D挑战①：限制Z轴速度范围（防止上下乱飞）
            # AirSim中上升需要负Z速度，下降需要正Z速度
            v[2] = np.clip(v[2], max_descend_rate, -max_climb_rate)  # 注意：上升是负值
        
        # ========== ③ 限制最大速度 ==========
        v_norm = np.linalg.norm(v)
        if v_norm > max_speed:
            v = v / v_norm * max_speed
        
        return v
    
    def smooth_velocity(self, desired_vel: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """
        S层：速度平滑（速度一阶低通滤波）
        
        作用：速度一阶滤波，避免抖动与震荡
        
        Args:
            desired_vel: 期望速度向量
            alpha: 滤波系数（默认使用初始化时的filter_alpha）
        
        Returns:
            平滑后的速度向量
        """
        if alpha is None:
            alpha = self.filter_alpha
        
        desired_vel = np.array(desired_vel, dtype=float)
        
        # 一阶低通滤波器：alpha越小越稳，越大越灵敏
        self._prev_velocity = (1 - alpha) * self._prev_velocity + alpha * desired_vel
        
        return self._prev_velocity.copy()
    
    def reset_smooth_state(self):
        """重置速度平滑状态（用于重新开始任务）"""
        self._prev_velocity = np.array([0.0, 0.0, 0.0], dtype=float)

