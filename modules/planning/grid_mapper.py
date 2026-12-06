"""
网格化障碍物地图构建器
将 LiDAR 点云转换为网格坐标，用于 A* 路径规划
🔥 增强版：支持LiDAR外参校准
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
import math
import json
import os

try:
    from scipy.spatial.transform import Rotation as R
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    # Fallback: 使用欧拉角手动构建旋转矩阵


class GridMapper:
    """
    网格化障碍物地图构建器（增强版）
    
    将 LiDAR 点云（相对于无人机）转换为世界坐标系的网格障碍物地图
    
    🔥 新增功能：
    - LiDAR外参校准（从settings.json读取）
    - 外参变换矩阵应用
    """
    
    def __init__(self, grid_resolution: float = 1.0, 
                 settings_json_path: Optional[str] = None,
                 lidar_name: str = "LidarSensor"):
        """
        初始化网格映射器
        
        Args:
            grid_resolution: 网格分辨率（米/格），默认 1.0 米
            settings_json_path: settings.json路径，如果为None则自动查找
            lidar_name: LiDAR传感器名称，默认 "LidarSensor"
        """
        self.grid_resolution = grid_resolution
        self.lidar_name = lidar_name
        
        # 🔥 加载LiDAR外参
        self.lidar_extrinsics = self._load_lidar_extrinsics(settings_json_path)
        
        # 构建外参变换矩阵
        if self.lidar_extrinsics:
            self._build_extrinsic_transform()
        else:
            self.T_body_lidar = np.eye(4)  # 单位矩阵（无外参）
    
    def _load_lidar_extrinsics(self, settings_json_path: Optional[str]) -> Optional[Dict]:
        """
        🔥 从settings.json加载LiDAR外参
        
        Args:
            settings_json_path: settings.json路径
            
        Returns:
            外参字典：{"X": float, "Y": float, "Z": float, "Roll": float, "Pitch": float, "Yaw": float}
        """
        if settings_json_path is None:
            # 自动查找settings.json
            possible_paths = [
                "settings.json",
                "../settings.json",
                "../../settings.json"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    settings_json_path = path
                    break
        
        if settings_json_path is None or not os.path.exists(settings_json_path):
            print(f"  ⚠️  未找到settings.json，使用默认外参（无偏移）")
            return None
        
        try:
            with open(settings_json_path, 'r', encoding='utf-8') as f:
                settings = json.load(f)
            
            # 查找LiDAR传感器配置
            # 路径：Vehicles -> Drone1 -> Sensors -> LidarSensor
            vehicles = settings.get("Vehicles", {})
            for vehicle_name, vehicle_config in vehicles.items():
                sensors = vehicle_config.get("Sensors", {})
                if self.lidar_name in sensors:
                    lidar_config = sensors[self.lidar_name]
                    
                    # 提取外参
                    extrinsics = {
                        "X": float(lidar_config.get("X", 0.0)),
                        "Y": float(lidar_config.get("Y", 0.0)),
                        "Z": float(lidar_config.get("Z", 0.0)),
                        "Roll": float(lidar_config.get("Roll", 0.0)),
                        "Pitch": float(lidar_config.get("Pitch", 0.0)),
                        "Yaw": float(lidar_config.get("Yaw", 0.0))
                    }
                    
                    print(f"  ✓ 加载LiDAR外参 ({self.lidar_name}): X={extrinsics['X']:.3f}, Y={extrinsics['Y']:.3f}, Z={extrinsics['Z']:.3f}, "
                          f"Roll={extrinsics['Roll']:.1f}°, Pitch={extrinsics['Pitch']:.1f}°, Yaw={extrinsics['Yaw']:.1f}°")
                    return extrinsics
            
            print(f"  ⚠️  在settings.json中未找到LiDAR传感器 '{self.lidar_name}'，使用默认外参")
            return None
            
        except Exception as e:
            print(f"  ⚠️  加载settings.json失败: {e}，使用默认外参")
            return None
    
    def _build_extrinsic_transform(self):
        """
        🔥 构建LiDAR外参变换矩阵
        
        外参矩阵：T_body_lidar
        - 从LiDAR坐标系到机体坐标系
        - 包含旋转（Roll, Pitch, Yaw）和平移（X, Y, Z）
        """
        if self.lidar_extrinsics is None:
            self.T_body_lidar = np.eye(4)
            return
        
        # 提取外参
        x = self.lidar_extrinsics["X"]
        y = self.lidar_extrinsics["Y"]
        z = self.lidar_extrinsics["Z"]
        roll = math.radians(self.lidar_extrinsics["Roll"])
        pitch = math.radians(self.lidar_extrinsics["Pitch"])
        yaw = math.radians(self.lidar_extrinsics["Yaw"])
        
        # 构建旋转矩阵（ZYX顺序，AirSim标准）
        if HAS_SCIPY:
            rotation = R.from_euler('ZYX', [yaw, pitch, roll], degrees=False)
            R_matrix = rotation.as_matrix()
        else:
            # Fallback: 手动构建旋转矩阵（ZYX顺序）
            # R = R_z(yaw) * R_y(pitch) * R_x(roll)
            cy, sy = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cr, sr = math.cos(roll), math.sin(roll)
            
            R_matrix = np.array([
                [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                [-sp, cp*sr, cp*cr]
            ])
        
        # 构建平移向量
        t = np.array([x, y, z])
        
        # 构建4x4齐次变换矩阵
        self.T_body_lidar = np.eye(4)
        self.T_body_lidar[:3, :3] = R_matrix
        self.T_body_lidar[:3, 3] = t
    
    def lidar_to_world(self, lidar_points: np.ndarray,
                      drone_position: Tuple[float, float, float],
                      drone_orientation: Tuple[float, float, float, float]) -> np.ndarray:
        """
        将 LiDAR 点云（相对于无人机）转换为世界坐标
        
        🔥 增强版：支持LiDAR外参校准
        
        Args:
            lidar_points: Nx3 数组，LiDAR 点云（AirSim NED坐标系：x前y右z下）
            drone_position: 无人机位置 (x, y, z) 世界坐标
            drone_orientation: 无人机姿态四元数 (w, x, y, z)
            
        Returns:
            Nx3 数组，世界坐标点云
        """
        if len(lidar_points) == 0:
            return np.empty((0, 3))
        
        # 🔧 修复1：AirSim LiDAR坐标系是 x前 y右 z下（NED）
        # 需要翻转Y和Z轴以匹配标准坐标系
        lidar_corrected = lidar_points.copy()
        lidar_corrected[:, 1] = -lidar_corrected[:, 1]  # y右 → y左（翻转）
        lidar_corrected[:, 2] = -lidar_corrected[:, 2]  # z下 → z上（翻转）
        
        # 🔥 步骤1：应用LiDAR外参（从LiDAR坐标系到机体坐标系）
        # T_body_lidar: 将点从LiDAR坐标系转换到机体坐标系
        if self.lidar_extrinsics is not None:
            # 转换为齐次坐标
            lidar_homogeneous = np.column_stack([lidar_corrected, np.ones(len(lidar_corrected))])
            # 应用外参变换
            body_points_homogeneous = (self.T_body_lidar @ lidar_homogeneous.T).T
            body_points = body_points_homogeneous[:, :3]
        else:
            body_points = lidar_corrected
        
        # 🔥 步骤2：从机体坐标系转换到世界坐标系
        # 提取四元数
        qw, qx, qy, qz = drone_orientation
        
        # 构建旋转矩阵（从四元数）
        # 四元数转旋转矩阵
        R_world_body = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
        ])
        
        # 旋转点云（从机体坐标系到世界坐标系）
        world_points = body_points @ R_world_body.T
        
        # 平移到世界坐标
        world_points = world_points + np.array(drone_position)
        
        return world_points
    
    def world_to_grid(self, world_points: np.ndarray,
                     origin: Tuple[float, float, float] = (0, 0, 0)) -> np.ndarray:
        """
        将世界坐标点云转换为网格坐标
        
        Args:
            world_points: Nx3 数组，世界坐标点云
            origin: 网格原点世界坐标 (x, y, z)
            
        Returns:
            Nx3 数组，网格坐标（整数）
        """
        if len(world_points) == 0:
            return np.empty((0, 3), dtype=int)
        
        origin_array = np.array(origin)
        grid_points = (world_points - origin_array) / self.grid_resolution
        grid_points = np.round(grid_points).astype(int)
        
        return grid_points
    
    def lidar_to_grid(self, lidar_points: np.ndarray,
                     drone_position: Tuple[float, float, float],
                     drone_orientation: Tuple[float, float, float, float],
                     origin: Tuple[float, float, float] = (0, 0, 0),
                     max_range: float = 10.0,
                     min_range: float = 0.5,
                     filter_ground: bool = True,
                     ground_threshold: float = -0.5) -> np.ndarray:
        """
        直接将 LiDAR 点云转换为网格坐标（一步完成）
        
        Args:
            lidar_points: Nx3 数组，LiDAR 点云（AirSim NED坐标系：x前y右z下）
            drone_position: 无人机位置 (x, y, z) 世界坐标
            drone_orientation: 无人机姿态四元数 (w, x, y, z)
            origin: 网格原点世界坐标 (x, y, z)
            max_range: 最大检测距离（米），过滤太远的点
            min_range: 最小检测距离（米），过滤太近的点
            filter_ground: 是否过滤地面点
            ground_threshold: 地面阈值（相对于无人机，z < threshold 认为是地面）
            
        Returns:
            Nx3 数组，网格坐标（整数），去重后的障碍物位置
        """
        if len(lidar_points) == 0:
            return np.empty((0, 3), dtype=int)
        
        # 过滤太远和太近的点
        distances = np.linalg.norm(lidar_points, axis=1)
        valid_mask = (distances >= min_range) & (distances < max_range)
        lidar_points = lidar_points[valid_mask]
        
        if len(lidar_points) == 0:
            return np.empty((0, 3), dtype=int)
        
        # 过滤地面点（z < ground_threshold，相对于无人机向下）
        if filter_ground:
            # AirSim LiDAR坐标系：z向下为正（NED），所以z < ground_threshold 表示地面以下
            ground_mask = lidar_points[:, 2] >= ground_threshold
            lidar_points = lidar_points[ground_mask]
        
        if len(lidar_points) == 0:
            return np.empty((0, 3), dtype=int)
        
        # 只关注前方的障碍物（x > 0，相对于无人机前方）
        # 改进：放宽前方检测范围，包括侧前方，确保细长障碍物（如路灯）能被检测到
        # 不仅检测正前方，也检测侧前方（±45度范围内）
        forward_mask = lidar_points[:, 0] > 0.2  # 前方0.2米以上（降低阈值）
        # 同时检查水平角度（y方向），允许±2米的侧前方检测
        horizontal_distances = np.abs(lidar_points[:, 1])  # y方向距离
        side_mask = horizontal_distances < 3.0  # 侧前方±3米
        forward_mask = forward_mask & side_mask
        lidar_points = lidar_points[forward_mask]
        
        if len(lidar_points) == 0:
            return np.empty((0, 3), dtype=int)
        
        # 转换为世界坐标
        world_points = self.lidar_to_world(lidar_points, drone_position, drone_orientation)
        
        # 转换为网格坐标
        grid_points = self.world_to_grid(world_points, origin)
        
        # 改进：对于细长障碍物（如路灯），不要过度去重
        # 如果网格分辨率是1米，路灯可能只有0.2-0.3米宽，需要保留更多点
        # 使用更精细的去重：保留每个网格位置，但标记密度
        # 对于细长物体，即使只有1-2个点也要标记为障碍物
        
        # 统计每个网格位置的点的数量
        if len(grid_points) > 0:
            # 使用字典统计每个网格位置的点数
            grid_dict = {}
            for gp in grid_points:
                gp_tuple = tuple(gp)
                grid_dict[gp_tuple] = grid_dict.get(gp_tuple, 0) + 1
            
            # 对于细长障碍物，即使只有1个点也要保留（路灯等）
            # 但为了减少计算量，仍然去重，但保留所有有点的网格位置
            grid_points = np.array(list(grid_dict.keys()), dtype=int)
        
        return grid_points
    
    def filter_nearby_obstacles(self, grid_points: np.ndarray,
                                drone_grid_pos: Tuple[int, int, int],
                                min_distance: int = 1) -> np.ndarray:
        """
        过滤掉距离无人机太近的障碍物（避免误检）
        
        Args:
            grid_points: Nx3 数组，网格坐标
            drone_grid_pos: 无人机网格位置 (x, y, z)
            min_distance: 最小距离（网格单位）
            
        Returns:
            过滤后的网格坐标
        """
        if len(grid_points) == 0:
            return grid_points
        
        drone_pos = np.array(drone_grid_pos)
        distances = np.linalg.norm(grid_points - drone_pos, axis=1)
        valid_mask = distances >= min_distance
        
        return grid_points[valid_mask]

