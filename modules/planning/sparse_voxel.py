"""
稀疏体素地图（Hash Map实现）
用于局部避障，支持增量更新，避免每帧重建
"""

import math
import time
import numpy as np
from typing import Tuple, Dict, Iterable, List, Optional


class SparseVoxelMap:
    """
    稀疏体素（Hash map）局部地图（增强版）。
    
    🔥 新增功能：
    - 全局锚点（global anchor）：解决局部/全局坐标系不一致
    - 占用概率更新：解决动态障碍物和漂移
    
    - local_radius: 半径（m），表示以中心为圆心的局部立方体半边长度
    - resolution: 体素边长（m）
    - voxel_map: dict[(ix,iy,iz)] -> (timestamp, occupancy_probability)
    """
    
    def __init__(self, local_radius: float = 5.0, resolution: float = 0.25, 
                 time_decay: float = 30.0, use_global_anchor: bool = True,
                 occupancy_alpha: float = 0.7):
        self.local_radius = float(local_radius)
        self.resolution = float(resolution)
        self.time_decay = float(time_decay)
        self.use_global_anchor = use_global_anchor
        self.occupancy_alpha = float(occupancy_alpha)  # 占用概率更新系数
        
        # 🔥 全局锚点（解决坐标系不一致）
        if self.use_global_anchor:
            self.map_origin_world = np.array([0.0, 0.0, 0.0])  # 全局地图原点（世界坐标）
            self._origin_initialized = False
        else:
            self.map_origin_world = None
        
        # 🔥 占用概率：voxel_map存储 (timestamp, occupancy_prob)
        # 格式：dict[(ix,iy,iz)] -> (timestamp, prob)
        self.voxel_map: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
        self.center = None  # world coords (x, y, z)
        
        # precompute range in index
        self._half_counts = (
            int(math.ceil((2 * self.local_radius) / self.resolution / 2.0)),  # for symmetric bounds when needed
            int(math.ceil((2 * self.local_radius) / self.resolution / 2.0)),
            int(math.ceil((self.local_radius * 2) / self.resolution / 2.0))
        )
    
    def _world_to_voxel_key(self, pt: Iterable[float]) -> Tuple[int, int, int]:
        """
        将世界坐标转换为体素键
        
        🔥 增强版：支持全局锚点
        """
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        
        if self.use_global_anchor and self.map_origin_world is not None:
            # 使用全局锚点：相对于map_origin_world计算体素索引
            rel_x = x - self.map_origin_world[0]
            rel_y = y - self.map_origin_world[1]
            rel_z = z - self.map_origin_world[2]
            ix = int(math.floor(rel_x / self.resolution))
            iy = int(math.floor(rel_y / self.resolution))
            iz = int(math.floor(rel_z / self.resolution))
        else:
            # 旧方法：直接使用世界坐标
            ix = int(math.floor(x / self.resolution))
            iy = int(math.floor(y / self.resolution))
            iz = int(math.floor(z / self.resolution))
        
        return (ix, iy, iz)
    
    def _voxel_key_to_world_center(self, key: Tuple[int, int, int]) -> Tuple[float, float, float]:
        """
        将体素键转换为世界坐标中心
        
        🔥 增强版：支持全局锚点
        """
        ix, iy, iz = key
        
        if self.use_global_anchor and self.map_origin_world is not None:
            # 使用全局锚点
            wx = self.map_origin_world[0] + (ix + 0.5) * self.resolution
            wy = self.map_origin_world[1] + (iy + 0.5) * self.resolution
            wz = self.map_origin_world[2] + (iz + 0.5) * self.resolution
        else:
            # 旧方法
            wx = (ix + 0.5) * self.resolution
            wy = (iy + 0.5) * self.resolution
            wz = (iz + 0.5) * self.resolution
        
        return (wx, wy, wz)
    
    def _in_range_key(self, key: Tuple[int, int, int], center_key: Tuple[int, int, int]) -> bool:
        """检查体素键是否在局部范围内"""
        dx = abs(key[0] - center_key[0])
        dy = abs(key[1] - center_key[1])
        dz = abs(key[2] - center_key[2])
        max_cells = int(math.ceil((2 * self.local_radius) / self.resolution)) // 2 + 1
        return (dx <= max_cells and dy <= max_cells and dz <= max_cells)
    
    def _prune_out_of_range(self, center_key: Tuple[int, int, int]):
        """
        清理超出范围的体素（以及过期的体素）
        
        🔥 增强版：支持占用概率和动态一致性检查
        """
        to_del = []
        now = time.time()
        max_cells = int(math.ceil((2 * self.local_radius) / self.resolution)) // 2 + 1
        
        for k, value in self.voxel_map.items():
            # 处理旧格式（只有timestamp）和新格式（timestamp, prob）
            if isinstance(value, tuple) and len(value) == 2:
                ts, prob = value
            else:
                # 兼容旧格式
                ts = value if isinstance(value, (int, float)) else value[0]
                prob = 1.0
            
            # 检查是否超出范围
            if not self._in_range_key(k, center_key):
                to_del.append(k)
            # 检查是否过期
            elif self.time_decay > 0 and (now - ts) > self.time_decay:
                to_del.append(k)
            # 🔥 动态一致性检查：占用概率过低则清除
            elif prob < 0.1:  # 占用概率低于0.1，认为是自由空间
                to_del.append(k)
        
        for k in to_del:
            del self.voxel_map[k]
    
    def update_incremental(self, points: np.ndarray, center: Tuple[float, float, float]):
        """
        增量更新：只插入/刷新体素 timestamp，不清空旧数据（除 prune）。
        
        🔥 增强版：
        - 支持全局锚点初始化
        - 占用概率更新：P = α * P_old + (1-α) * P_new
        
        Args:
            points: Nx3 numpy array in world coords (meters)
            center: (x, y, z) world coordinate of agent
        """
        # 🔥 初始化全局锚点（第一次调用时）
        if self.use_global_anchor and not self._origin_initialized:
            self.map_origin_world = np.array(center, dtype=float)
            self._origin_initialized = True
            print(f"  ✓ 初始化全局锚点: ({self.map_origin_world[0]:.2f}, {self.map_origin_world[1]:.2f}, {self.map_origin_world[2]:.2f})")
        
        # 🔥 体素边界平滑：origin平滑移动（避免跳变）
        if self.use_global_anchor and self._origin_initialized:
            self._smooth_origin_update(center)
        
        if points is None or len(points) == 0:
            # still prune based on center movement
            center_key = self._world_to_voxel_key(center)
            self._prune_out_of_range(center_key)
            self.center = center
            return
        
        center_key = self._world_to_voxel_key(center)
        
        # prune out-of-range and aged voxels
        self._prune_out_of_range(center_key)
        
        now = time.time()
        
        # 🔥 占用概率更新：P = α * P_old + (1-α) * P_new
        # 新观测到的点：P_new = 1.0（占据）
        # 未观测到的点：P_new = 0.0（自由，但这里不处理，由prune处理）
        
        # Insert/update voxels
        # vectorized mapping: compute keys quickly
        if self.use_global_anchor and self.map_origin_world is not None:
            # 使用全局锚点
            rel_points = points - self.map_origin_world
            rel_keys = np.floor(rel_points / self.resolution).astype(int)
        else:
            rel_keys = np.floor(points / self.resolution).astype(int)
        
        for row in rel_keys:
            ix, iy, iz = int(row[0]), int(row[1]), int(row[2])
            k = (ix, iy, iz)
            if self._in_range_key(k, center_key):
                # 🔥 占用概率更新
                if k in self.voxel_map:
                    # 已存在的体素：概率衰减更新
                    old_ts, old_prob = self.voxel_map[k]
                    # 新观测：P_new = 1.0
                    new_prob = self.occupancy_alpha * old_prob + (1.0 - self.occupancy_alpha) * 1.0
                    self.voxel_map[k] = (now, new_prob)
                else:
                    # 新体素：初始概率为1.0
                    self.voxel_map[k] = (now, 1.0)
        
        self.center = center
    
    def is_occupied(self, world_point: Tuple[float, float, float], 
                    occupancy_threshold: float = 0.5) -> bool:
        """
        检查世界坐标点是否被占据
        
        🔥 增强版：支持占用概率阈值
        
        Args:
            world_point: 世界坐标点
            occupancy_threshold: 占用概率阈值，默认0.5
        """
        k = self._world_to_voxel_key(world_point)
        if k not in self.voxel_map:
            return False
        
        # 处理旧格式和新格式
        value = self.voxel_map[k]
        if isinstance(value, tuple) and len(value) == 2:
            _, prob = value
            return prob >= occupancy_threshold
        else:
            # 旧格式：只有timestamp，认为是被占据的
            return True
    
    def find_nearest_free_space(self, world_point: Tuple[float, float, float],
                                max_search_radius: float = 2.0,
                                occupancy_threshold: float = 0.5) -> Optional[Tuple[float, float, float]]:
        """
        🔥 查找最近的自由空间点
        
        如果给定点在障碍物内，搜索周围最近的自由空间点
        
        Args:
            world_point: 世界坐标点
            max_search_radius: 最大搜索半径（米），默认2.0m
            occupancy_threshold: 占用概率阈值，默认0.5
        
        Returns:
            最近的自由空间点，如果找不到则返回None
        """
        pt = np.array(world_point, dtype=float)
        
        # 如果点本身是自由的，直接返回
        if not self.is_occupied(world_point, occupancy_threshold):
            return world_point
        
        # 搜索最近的自由空间
        search_step = self.resolution * 0.5  # 搜索步长为体素分辨率的一半
        max_steps = int(math.ceil(max_search_radius / search_step))
        
        # 螺旋搜索：从内到外
        for radius_steps in range(1, max_steps + 1):
            radius = radius_steps * search_step
            
            # 在球面上采样点（简化：在立方体表面采样）
            for dx in range(-radius_steps, radius_steps + 1):
                for dy in range(-radius_steps, radius_steps + 1):
                    for dz in range(-radius_steps, radius_steps + 1):
                        # 只检查表面点（减少计算量）
                        if abs(dx) != radius_steps and abs(dy) != radius_steps and abs(dz) != radius_steps:
                            continue
                        
                        offset = np.array([dx, dy, dz], dtype=float) * search_step
                        candidate = pt + offset
                        
                        # 检查候选点是否自由
                        if not self.is_occupied(tuple(candidate), occupancy_threshold):
                            return tuple(candidate)
        
        # 如果找不到，返回None
        return None
    
    def _smooth_origin_update(self, new_center: np.ndarray):
        """
        🔥 平滑origin更新
        
        避免origin突然跳变，导致体素抖动
        
        Args:
            new_center: 新的中心位置
        """
        if self.map_origin_world is None:
            return
        
        # 计算origin需要移动的距离
        center_diff = np.array(new_center) - self.map_origin_world
        
        # 如果移动距离超过阈值（例如2倍体素分辨率），平滑移动origin
        move_threshold = self.resolution * 2.0
        if np.linalg.norm(center_diff) > move_threshold:
            # 平滑移动：每次移动不超过阈值
            max_move = move_threshold
            move_direction = center_diff / (np.linalg.norm(center_diff) + 1e-8)
            actual_move = move_direction * min(np.linalg.norm(center_diff), max_move)
            
            # 更新origin
            self.map_origin_world = self.map_origin_world + actual_move
            
            # 重新映射体素（将超出范围的体素删除，由prune处理）
            # 这里不需要手动处理，prune会自动清理超出范围的体素
    
    def get_occupied_keys(self) -> List[Tuple[int, int, int]]:
        """获取所有占据体素的键"""
        return list(self.voxel_map.keys())
    
    def to_dense_local_grid(self, center: Tuple[float, float, float], size: Tuple[float, float, float]) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """
        将稀疏体素转为以 center 为中心、size=(sx,sy,sz) 的dense grid (bool[iz,iy,ix])。
        
        仅用于局部 A* 或可视化，size 应该是小的（比如 10m×10m×6m）
        
        Args:
            center: 世界坐标中心 (x, y, z)
            size: 局部网格大小 (sx, sy, sz)
        
        Returns:
            grid: bool数组 (nz, ny, nx)，True表示占据
            origin: 网格原点世界坐标 (xmin, ymin, zmin)
        """
        sx, sy, sz = size
        half_x = sx / 2.0
        half_y = sy / 2.0
        half_z = sz / 2.0
        
        xmin = center[0] - half_x
        ymin = center[1] - half_y
        zmin = center[2] - half_z
        
        nx = int(math.ceil(sx / self.resolution))
        ny = int(math.ceil(sy / self.resolution))
        nz = int(math.ceil(sz / self.resolution))
        
        grid = np.zeros((nz, ny, nx), dtype=bool)
        
        # compute index offset
        for k in self.voxel_map.keys():
            # world center of voxel
            wx = (k[0] + 0.5) * self.resolution
            wy = (k[1] + 0.5) * self.resolution
            wz = (k[2] + 0.5) * self.resolution
            
            if (wx >= xmin and wx <= xmin + sx and
                wy >= ymin and wy <= ymin + sy and
                wz >= zmin and wz <= zmin + sz):
                
                ix = int(math.floor((wx - xmin) / self.resolution))
                iy = int(math.floor((wy - ymin) / self.resolution))
                iz = int(math.floor((wz - zmin) / self.resolution))
                
                if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                    grid[iz, iy, ix] = True
        
        return grid, (xmin, ymin, zmin)

