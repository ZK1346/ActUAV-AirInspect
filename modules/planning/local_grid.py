"""
局部栅格构建模块
将 LiDAR 点云转换为局部占据栅格（围绕无人机，半径 lookahead_distance）
"""

import time
import numpy as np
from typing import Tuple, Optional

from utils.logger import get_logger
from scipy.ndimage import binary_dilation, distance_transform_edt, binary_closing
from sklearn.linear_model import RANSACRegressor


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.25) -> np.ndarray:
    """
    改进体素下采样：针对每个体素选取代表点（取z最大或z平均）
    - 保留垂直结构（例如杆状物）优先选择最大 z（保留凸出物）
    - 对稀疏点云更稳定，避免随机保留第一个点造成结构断裂
    """
    if len(points) == 0:
        return points
    
    # 计算体素索引（XY平面体素化，但记录 z 聚合）
    coords = np.floor(points[:, :2] / voxel_size).astype(np.int64)
    # 用 dict 聚合：key -> list of indices
    vox = {}
    for i, c in enumerate(coords):
        key = (int(c[0]), int(c[1]))
        if key in vox:
            vox[key].append(i)
        else:
            vox[key] = [i]
    
    # 为每个体素选代表点：优先选 max z（保留杆/凸起），若需要可改为 np.mean
    reps = []
    for key, idxs in vox.items():
        if len(idxs) == 1:
            reps.append(points[idxs[0]])
        else:
            block = points[idxs]
            # 选 z 最大的点（代表上部结构），有利于检测树干/杆
            max_idx = np.argmax(block[:, 2])
            reps.append(block[max_idx])
    return np.vstack(reps)


def remove_ground_plane_ransac(points: np.ndarray, threshold: float = 0.1,
                                min_samples: int = 3, residual_threshold: float = 0.05,
                                use_fraction_for_sample: float = 0.3,
                                drone_z: Optional[float] = None) -> np.ndarray:
    """
    更稳健的RANSAC地面滤除：
    - 先选取近地带的点（按高度百分位或相对无人机高度），避免选到树冠
    - 修正平面距离计算（避免符号/归一化错误）
    
    Args:
        points: Nx3 numpy数组，点云（x, y, z）
        threshold: 地面平面容忍距离（米），默认0.1m
        min_samples: 最小样本点数（一般3）
        residual_threshold: RANSAC 内部 residual 阈值（米），默认0.05m
        use_fraction_for_sample: 选取最低 height 百分比作为拟合候选（默认30%）
        drone_z: 无人机高度（用于做相对判定，若提供则更稳健）
    
    Returns:
        去地面后的点云
    """
    if len(points) < 3:
        return points
    
    # 先粗筛：取低于某百分位或低于无人机高度一定差值的点用于拟合
    try:
        if drone_z is not None:
            # 取位于无人机下方或接近地面的点
            mask_candidate = points[:, 2] < (drone_z - 0.1)  # 比无人机低 0.1m
            candidate_points = points[mask_candidate]
            # 若候选点太少，退回到按百分位策略
            if len(candidate_points) < 10:
                z_percentile = np.percentile(points[:, 2], int(use_fraction_for_sample * 100))
                candidate_points = points[points[:, 2] < z_percentile]
        else:
            z_percentile = np.percentile(points[:, 2], int(use_fraction_for_sample * 100))
            candidate_points = points[points[:, 2] < z_percentile]
        
        if len(candidate_points) < 3:
            # fallback 使用全体点的低位段
            z_median = np.median(points[:, 2])
            z_threshold = z_median - 0.2
            return points[points[:, 2] > z_threshold]
        
        # RANSAC 拟合 z = a*x + b*y + c
        X = candidate_points[:, :2]
        y = candidate_points[:, 2]
        
        ransac = RANSACRegressor(
            max_trials=100,
            residual_threshold=residual_threshold,
            min_samples=min_samples,
            random_state=42
        )
        ransac.fit(X, y)
        
        # 获取系数
        a, b = ransac.estimator_.coef_
        c = ransac.estimator_.intercept_
        
        # 平面未归一的形式：A x + B y + C z + D = 0
        A, B, C = a, b, -1.0
        D = c
        
        denom = np.sqrt(A*A + B*B + C*C) + 1e-12
        # 计算所有点到该平面的距离（正确公式）
        distances = np.abs(points[:,0]*A + points[:,1]*B + points[:,2]*C + D) / denom
        
        non_ground_mask = distances > threshold
        return points[non_ground_mask]
        
    except Exception as e:
        # 保险回退：基于相对高度的简单阈值
        z_median = np.median(points[:, 2])
        z_threshold = z_median - 0.2
        mask = points[:, 2] > z_threshold
        return points[mask]


class LocalGrid:
    """
    局部栅格构建器
    
    围绕无人机构建局部占据栅格，用于局部避障和路径检查
    """
    
    def __init__(self, grid_resolution: float = 0.25, lookahead_distance: float = 10.0):
        """
        初始化局部栅格
        
        Args:
            grid_resolution: 网格分辨率（米/格），默认 0.25 米（标准值，10m视野=80×80栅格）
            lookahead_distance: 局部栅格半径（米），默认 10.0 米（业界标准值，必须覆盖DWA预测距离）
        """
        self.grid_resolution = grid_resolution
        self.lookahead_distance = lookahead_distance
        
        # 栅格缓存状态（用于优化：避免每次重建）
        self._last_grid = None
        self._last_grid_origin = None
        self._last_drone_pos = None
        self._last_yaw = None
        # 改进：降低重建阈值，减少栅格滚动误差（高速移动或旋转较快时）
        self._grid_rebuild_distance = 0.2  # 重建阈值：0.2m（从0.5m降低）
        self._grid_rebuild_yaw = np.radians(4.0)  # 重建阈值：4度（从8度降低）

    def pointcloud_to_local_grid(
        self,
        points: np.ndarray,
        drone_pos: Tuple[float, float, float],
        filter_ground: bool = True,
        ground_threshold: float = -0.8,
        min_range: float = 0.3,
        max_range: float = 10.0,
        ground_clearance: float = 0.3,
        drone_yaw: Optional[float] = None,
    ) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
        """入口/出口 perf 打点；超 100ms 视为超出 10Hz 预算。"""
        _logger = get_logger()
        t0 = time.perf_counter()
        try:
            return self._pointcloud_to_local_grid_impl(
                points,
                drone_pos,
                filter_ground,
                ground_threshold,
                min_range,
                max_range,
                ground_clearance,
                drone_yaw,
            )
        finally:
            if time.perf_counter() - t0 > 0.1:
                _logger.warning("[Perf] PointCloud Processing Timeout!")

    def _pointcloud_to_local_grid_impl(self, points: np.ndarray, 
                                 drone_pos: Tuple[float, float, float],
                                 filter_ground: bool = True,
                                 ground_threshold: float = -0.8,
                                 min_range: float = 0.3,
                                 max_range: float = 10.0,
                                 ground_clearance: float = 0.3,
                                 drone_yaw: Optional[float] = None) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
        """
        将点云转换为局部占据栅格
        
        Args:
            points: Nx3 numpy 数组，世界坐标点云
            drone_pos: 无人机位置 (x, y, z)
            filter_ground: 是否过滤地面点
            ground_threshold: 地面阈值（相对于无人机高度）
            min_range: 最小检测距离（米）
            max_range: 最大检测距离（米）
            
        Returns:
            occupancy_grid: 占据栅格（bool，True=障碍物）
            origin_world: 栅格原点世界坐标 (xmin, ymin)
            shape: 栅格尺寸 (height, width)
        """
        # ========== A. 单位统一（最关键：检测并转换UE(cm) → m） ==========
        points = np.array(points, dtype=np.float32)
        if len(points) > 0:
            # 检测单位不一致：如果点云坐标量级比drone_pos大100倍，可能是cm单位
            points_scale = np.max(np.abs(points)) if len(points) > 0 else 0
            drone_scale = np.max(np.abs(drone_pos)) if len(drone_pos) > 0 else 0
            if drone_scale > 0 and points_scale > 0:
                scale_ratio = points_scale / drone_scale
                if scale_ratio > 50:  # 粗略阈值：如果点云比无人机位置大50倍以上，可能是cm
                    points = points / 100.0
                    print(f"  ⚠️ [单位检测] 检测到点云可能为cm单位（比例{scale_ratio:.1f}），已转换为米")
        
        # 调试输出：检查单位和坐标范围
        if len(points) > 0:
            print(f"  🔍 [单位检查] points范围: [{points.min(axis=0)}, {points.max(axis=0)}]")
            print(f"  🔍 [单位检查] drone_pos: {drone_pos}")
            print(f"  🔍 [单位检查] grid_resolution: {self.grid_resolution}, lookahead: {self.lookahead_distance}")
        
        # ========== 栅格缓存检查（优化：避免每次重建） ==========
        should_rebuild = True
        if self._last_grid is not None and self._last_drone_pos is not None:
            # 计算位移（XY平面）
            pos_diff = np.array([drone_pos[0] - self._last_drone_pos[0], 
                                drone_pos[1] - self._last_drone_pos[1]])
            distance_moved = np.linalg.norm(pos_diff)
            
            # 计算旋转角度差
            yaw_diff = 0.0
            if drone_yaw is not None and self._last_yaw is not None:
                yaw_diff = abs(drone_yaw - self._last_yaw)
                # 处理角度环绕（-π到π）
                if yaw_diff > np.pi:
                    yaw_diff = 2 * np.pi - yaw_diff
            
            # 如果位移和旋转都在阈值内，可以复用栅格（但需要滚动）
            if distance_moved < self._grid_rebuild_distance and yaw_diff < self._grid_rebuild_yaw:
                should_rebuild = False
                # 使用缓存的栅格，但需要滚动（位移补偿）
                if distance_moved > 0.01:  # 只有明显位移时才滚动
                    # B. 滚动缓存逻辑修复（使用round避免精度舍入偏差）
                    dx_cells = int(round(pos_diff[0] / self.grid_resolution))
                    dy_cells = int(round(pos_diff[1] / self.grid_resolution))
                    
                    if abs(dx_cells) > 0 or abs(dy_cells) > 0:
                        # axis 0 -> rows (y), axis 1 -> cols (x)
                        rolled_grid = np.roll(self._last_grid, shift=(-dy_cells, -dx_cells), axis=(0, 1))
                        
                        # 清零新暴露的边缘：用切片（处理正负两种情况）
                        if dy_cells > 0:
                            rolled_grid[:dy_cells, :] = False
                        elif dy_cells < 0:
                            rolled_grid[dy_cells:, :] = False  # 当dy_cells<0，e.g. -3, rolled[-3:, :]为最后3行
                        
                        if dx_cells > 0:
                            rolled_grid[:, :dx_cells] = False
                        elif dx_cells < 0:
                            rolled_grid[:, dx_cells:] = False
                        
                        # 更新原点：如果飞机向+x移动（dx_cells>0），窗口的xmin也应该+dx*res
                        new_origin = (self._last_grid_origin[0] + dx_cells * self.grid_resolution,
                                     self._last_grid_origin[1] + dy_cells * self.grid_resolution)
                        
                        self._last_grid = rolled_grid
                        self._last_grid_origin = new_origin
                        self._last_drone_pos = drone_pos
                        if drone_yaw is not None:
                            self._last_yaw = drone_yaw
                        
                        return rolled_grid, new_origin, rolled_grid.shape
        
        if len(points) == 0:
            # 返回空栅格
            half = self.lookahead_distance
            xmin = drone_pos[0] - half
            ymin = drone_pos[1] - half
            w = int(np.ceil(2 * half / self.grid_resolution))
            h = int(np.ceil(2 * half / self.grid_resolution))
            empty_grid = np.zeros((h, w), dtype=bool)
            # 更新缓存
            self._last_grid = empty_grid
            self._last_grid_origin = (xmin, ymin)
            self._last_drone_pos = drone_pos
            if drone_yaw is not None:
                self._last_yaw = drone_yaw
            return empty_grid, (xmin, ymin), (h, w)
        
        # 过滤点云（按优先级顺序）
        # 0. 体素下采样（减少点云数量，提升性能，减少噪声）
        # D. 点云下采样阈值优化
        if self.grid_resolution <= 0.2:
            voxel_size = self.grid_resolution * 0.8
        else:
            voxel_size = min(0.35, self.grid_resolution * 0.8)
        if len(points) > 3000:  # 降低阈值，更早进行下采样
            points = voxel_downsample(points, voxel_size=voxel_size)
        
        # 1. 清除无人机自身点（最重要：避免环状虚假障碍物）
        # D. 自点清除：作为可配置参数，并打印过滤比例
        distances = np.linalg.norm(points - np.array(drone_pos), axis=1)
        self_point_clearance = getattr(self, 'self_point_clearance', max(0.6, min_range))
        mask = (distances >= self_point_clearance) & (distances <= max_range)
        filtered_frac = 1.0 - float(np.sum(mask)) / len(mask) if len(mask) > 0 else 0.0
        if filtered_frac > 0.1:  # 如果过滤掉超过10%的点，打印警告
            print(f"  ⚠️ [自点过滤] 过滤比例: {filtered_frac:.2f}, 清除距离: {self_point_clearance:.2f}m")
        points = points[mask]
        
        if len(points) == 0:
            # 返回空栅格
            half = self.lookahead_distance
            xmin = drone_pos[0] - half
            ymin = drone_pos[1] - half
            w = int(np.ceil(2 * half / self.grid_resolution))
            h = int(np.ceil(2 * half / self.grid_resolution))
            return np.zeros((h, w), dtype=bool), (xmin, ymin), (h, w)
        
        # 2. 地面过滤（如果启用）- 使用RANSAC地面平面滤除
        # C. 地面过滤逻辑修正（更清晰的语义）
        points_before_ground = len(points)
        if filter_ground:
            # 使用RANSAC地面平面滤除（处理不平地面：上坡、台阶、斜坡）
            # 传入drone_z避免RANSAC选到树冠
            try:
                points = remove_ground_plane_ransac(points, threshold=0.1, drone_z=drone_pos[2])
            except Exception as e:
                # RANSAC失败，使用简单高度阈值作为fallback
                # effective_ground_threshold是相对于无人机的高度差（例如-0.8意味着低于无人机0.8m可判为地面）
                effective_ground_threshold = ground_threshold + ground_clearance  # 例如-0.8 + 0.3 = -0.5
                rel_z = points[:, 2] - drone_pos[2]
                # 保留"明显高于地面的点"：rel_z > effective_ground_threshold
                mask = rel_z > effective_ground_threshold
                ground_filtered_frac = 1.0 - float(np.sum(mask)) / len(mask) if len(mask) > 0 else 0.0
                if ground_filtered_frac > 0.3:  # 如果过滤掉超过30%的点，打印警告
                    print(f"  ⚠️ [地面过滤] 过滤比例: {ground_filtered_frac:.2f}, 阈值: {effective_ground_threshold:.2f}m, 剩余点数: {np.sum(mask)}/{points_before_ground}")
                points = points[mask]
        
        points_after_ground = len(points)
        if points_after_ground == 0:
            print(f"  ❌ [严重] 地面过滤后点云为空！过滤前: {points_before_ground}个点")
            # 返回空栅格
            half = self.lookahead_distance
            xmin = drone_pos[0] - half
            ymin = drone_pos[1] - half
            w = int(np.ceil(2 * half / self.grid_resolution))
            h = int(np.ceil(2 * half / self.grid_resolution))
            empty_grid = np.zeros((h, w), dtype=bool)
            # 更新缓存
            self._last_grid = empty_grid
            self._last_grid_origin = (xmin, ymin)
            self._last_drone_pos = drone_pos
            if drone_yaw is not None:
                self._last_yaw = drone_yaw
            return empty_grid, (xmin, ymin), (h, w)
        
        if len(points) == 0:
            # 返回空栅格
            half = self.lookahead_distance
            xmin = drone_pos[0] - half
            ymin = drone_pos[1] - half
            w = int(np.ceil(2 * half / self.grid_resolution))
            h = int(np.ceil(2 * half / self.grid_resolution))
            empty_grid = np.zeros((h, w), dtype=bool)
            # 更新缓存
            self._last_grid = empty_grid
            self._last_grid_origin = (xmin, ymin)
            self._last_drone_pos = drone_pos
            if drone_yaw is not None:
                self._last_yaw = drone_yaw
            return empty_grid, (xmin, ymin), (h, w)
        
        # 3. 构建局部栅格（XY平面投影）
        half = self.lookahead_distance
        xmin = drone_pos[0] - half
        ymin = drone_pos[1] - half
        xmax = drone_pos[0] + half
        ymax = drone_pos[1] + half
        
        # 计算栅格尺寸
        w = int(np.ceil((xmax - xmin) / self.grid_resolution))
        h = int(np.ceil((ymax - ymin) / self.grid_resolution))
        
        # 初始化栅格
        grid = np.zeros((h, w), dtype=np.uint8)
        
        # 投影点到栅格（XY平面）
        px = points[:, 0]
        py = points[:, 1]
        
        # 过滤边界内的点
        mask = (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)
        points_in_boundary = np.sum(mask)
        if points_in_boundary == 0:
            print(f"  ❌ [严重] 没有点在栅格边界内！栅格范围: x[{xmin:.2f}, {xmax:.2f}], y[{ymin:.2f}, {ymax:.2f}]")
            print(f"  ❌ [严重] 点云范围: x[{px.min():.2f}, {px.max():.2f}], y[{py.min():.2f}, {py.max():.2f}]")
            # 返回空栅格
            empty_grid = np.zeros((h, w), dtype=bool)
            self._last_grid = empty_grid
            self._last_grid_origin = (xmin, ymin)
            self._last_drone_pos = drone_pos
            if drone_yaw is not None:
                self._last_yaw = drone_yaw
            return empty_grid, (xmin, ymin), (h, w)
        
        px = px[mask]
        py = py[mask]
        
        if len(px) > 0:
            # 🔧 修复2：修复栅格索引顺序（最关键）
            # grid.shape = (height=Y方向, width=X方向)
            # row 对应 y 坐标，col 对应 x 坐标
            row = ((py - ymin) / self.grid_resolution).astype(int)  # y → row
            col = ((px - xmin) / self.grid_resolution).astype(int)  # x → col
            
            # 确保索引在范围内
            row = np.clip(row, 0, h - 1)
            col = np.clip(col, 0, w - 1)
            
            # 标记占据（改进：不过度去重，保留所有点，确保细长障碍物能被检测到）
            # 对于细长障碍物（如路灯杆），点云稀疏，需要保留所有点
            grid[row, col] = 1
            
            # 调试：检查是否有索引越界
            invalid_rows = np.sum((row < 0) | (row >= h))
            invalid_cols = np.sum((col < 0) | (col >= w))
            if invalid_rows > 0 or invalid_cols > 0:
                print(f"  ⚠️ [索引检查] 无效行索引: {invalid_rows}, 无效列索引: {invalid_cols}, 栅格形状: ({h}, {w})")
        
        # 更新缓存
        grid_bool = grid.astype(bool)
        self._last_grid = grid_bool
        self._last_grid_origin = (xmin, ymin)
        self._last_drone_pos = drone_pos
        if drone_yaw is not None:
            self._last_yaw = drone_yaw
        
        # 三、1) 使用距离变换（distance transform）代替邻域暴力搜索
        # 计算欧式距离变换：空白区域到最近障碍物的距离（单位：米）
        distance_map = distance_transform_edt(~grid_bool) * self.grid_resolution  # ~grid: 空白为True
        self._last_distance_map = distance_map
        
        # 调试输出：验证坐标索引和障碍物统计
        obstacle_count_before_inflate = np.sum(grid_bool)
        print(f"  🔍 [栅格统计] 投影到栅格的点数: {len(px)}, 栅格障碍物数: {obstacle_count_before_inflate}/{grid_bool.size} ({obstacle_count_before_inflate/grid_bool.size*100:.1f}%)")
        if len(px) > 0 and obstacle_count_before_inflate == 0:
            print(f"  ❌ [严重] 点云投影后栅格为空！栅格范围: x[{xmin:.2f}, {xmax:.2f}], y[{ymin:.2f}, {ymax:.2f}]")
            print(f"  ❌ [严重] 点云XY范围: x[{px.min():.2f}, {px.max():.2f}], y[{py.min():.2f}, {py.max():.2f}]")
            # 显示几个样本点的索引
            sample_indices = np.random.choice(len(px), min(5, len(px)), replace=False)
            for idx in sample_indices:
                px_val, py_val = px[idx], py[idx]
                row = int((py_val - ymin) / self.grid_resolution)
                col = int((px_val - xmin) / self.grid_resolution)
                print(f"  🔍 [样本] 点({px_val:.2f}, {py_val:.2f}) -> 索引(row={row}, col={col}), 栅格形状: {grid_bool.shape}")
        
        return grid_bool, (xmin, ymin), (h, w)
    
    def clear_safety_zone(self, grid: np.ndarray,
                         grid_origin: Tuple[float, float],
                         drone_pos: Tuple[float, float, float],
                         safety_radius: float = 0.6) -> np.ndarray:
        """
        清除无人机位置周围的安全区域（防止无人机自身被标记为障碍物）
        
        Args:
            grid: 占据栅格（bool）
            grid_origin: 栅格原点 (xmin, ymin)
            drone_pos: 无人机位置 (x, y, z)
            safety_radius: 安全区域半径（米），默认0.6米
            
        Returns:
            清除安全区域后的栅格（bool）
        """
        if safety_radius <= 0:
            return grid
        
        # 计算安全区域半径（栅格单位）
        radius_cells = int(np.ceil(safety_radius / self.grid_resolution))
        
        if radius_cells <= 0:
            return grid
        
        # 将无人机位置转换为栅格坐标
        drone_x, drone_y = drone_pos[0], drone_pos[1]
        xmin, ymin = grid_origin
        drone_col = int((drone_x - xmin) / self.grid_resolution)
        drone_row = int((drone_y - ymin) / self.grid_resolution)
        
        # 创建清除后的栅格副本
        cleared_grid = grid.copy()
        
        # 计算安全区域边界（避免越界）
        row_min = max(0, drone_row - radius_cells)
        row_max = min(grid.shape[0], drone_row + radius_cells + 1)
        col_min = max(0, drone_col - radius_cells)
        col_max = min(grid.shape[1], drone_col + radius_cells + 1)
        
        # 清除安全区域内的障碍物标记（使用向量化操作提高效率）
        for r in range(row_min, row_max):
            for c in range(col_min, col_max):
                # 计算到无人机位置的距离（栅格单位）
                dr = r - drone_row
                dc = c - drone_col
                dist_sq = dr**2 + dc**2
                # 如果在安全区域内（圆形区域），清除障碍物标记
                if dist_sq <= radius_cells**2:
                    cleared_grid[r, c] = False
        
        return cleared_grid
    
    def inflate_grid(self, grid: np.ndarray, inflation_radius: float) -> np.ndarray:
        """
        改进膨胀：生成圆形结构元素（近似圆）而不是方形
        - 保持性能同时更接近真实膨胀半径
        """
        if inflation_radius <= 0:
            return grid
        
        radius_cells = int(np.ceil(inflation_radius / self.grid_resolution))
        if radius_cells <= 0:
            return grid
        
        # 生成圆形结构元素
        y, x = np.ogrid[-radius_cells: radius_cells+1, -radius_cells: radius_cells+1]
        mask = x**2 + y**2 <= radius_cells**2
        struct = mask.astype(bool)
        
        inflated = binary_dilation(grid.astype(bool), structure=struct)
        
        # 五、形态学运算：在膨胀后做binary_closing（小孔填补，减少孤岛噪声）
        small_struct = np.ones((3, 3), dtype=bool)  # 3x3结构元素
        inflated = binary_closing(inflated, structure=small_struct)
        
        return inflated.astype(bool)
    
    def world_to_grid(self, world_pos: Tuple[float, float], 
                      grid_origin: Tuple[float, float]) -> Tuple[int, int]:
        """
        将世界坐标转换为栅格坐标
        
        Args:
            world_pos: 世界坐标 (x, y)
            grid_origin: 栅格原点 (xmin, ymin)
            
        Returns:
            栅格坐标 (row, col)
        """
        x, y = world_pos
        xmin, ymin = grid_origin
        
        col = int((x - xmin) / self.grid_resolution)
        row = int((y - ymin) / self.grid_resolution)
        
        return (row, col)
    
    def grid_to_world(self, grid_pos: Tuple[int, int],
                     grid_origin: Tuple[float, float]) -> Tuple[float, float]:
        """
        将栅格坐标转换为世界坐标
        
        Args:
            grid_pos: 栅格坐标 (row, col)
            grid_origin: 栅格原点 (xmin, ymin)
            
        Returns:
            世界坐标 (x, y)
        """
        row, col = grid_pos
        xmin, ymin = grid_origin
        
        x = xmin + col * self.grid_resolution
        y = ymin + row * self.grid_resolution
        
        return (x, y)
    
    def check_path_blocked(self, grid: np.ndarray,
                          path_points: list,
                          grid_origin: Tuple[float, float],
                          blocked_ratio_threshold: float = 0.2,
                          sample_interval: float = 0.15,
                          check_margin: float = 0.6) -> bool:
        """
        改进路径阻塞判断：加密采样点，检查邻域
        
        - 采样路径时加密点（每0.15m采样），避免路径点稀疏导致误判
        - 在每个采样点检查半径margin的邻域栅格
        - 调整blocked_ratio_threshold到0.15-0.25（更敏感），避免通过靠边的窄缝误判成功
        
        Args:
            grid: 占据栅格（bool）
            path_points: 路径点列表 [(x, y, z), ...]
            grid_origin: 栅格原点 (xmin, ymin)
            blocked_ratio_threshold: 阻塞比例阈值（0-1），默认0.2（20%，更敏感）
            sample_interval: 采样间隔（米），默认0.15m
            check_margin: 检查边距（米），默认0.6m（统一安全区参数）
            
        Returns:
            是否被阻塞
        """
        if len(path_points) == 0:
            return False
        
        # 加密采样路径点（插值每sample_interval米采样）
        sampled_points = []
        for i in range(len(path_points) - 1):
            p1 = np.array(path_points[i][:2])  # (x, y)
            p2 = np.array(path_points[i+1][:2])
            dist = np.linalg.norm(p2 - p1)
            if dist > 0:
                num_samples = max(1, int(np.ceil(dist / sample_interval)))
                for j in range(num_samples + 1):
                    t = j / num_samples if num_samples > 0 else 0
                    sampled_points.append(p1 + t * (p2 - p1))
            else:
                sampled_points.append(p1)
        # 添加最后一个点
        if len(path_points) > 0:
            sampled_points.append(np.array(path_points[-1][:2]))
        
        blocked_count = 0
        total_checked = 0
        margin_cells = int(np.ceil(check_margin / self.grid_resolution))
        
        for point_xy in sampled_points:
            x, y = point_xy
            row, col = self.world_to_grid((x, y), grid_origin)
            
            # 检查是否在栅格范围内
            if row < 0 or row >= grid.shape[0] or col < 0 or col >= grid.shape[1]:
                continue
            
            total_checked += 1
            
            # 检查邻域（半径margin_cells）是否有障碍物
            row_min = max(0, row - margin_cells)
            row_max = min(grid.shape[0], row + margin_cells + 1)
            col_min = max(0, col - margin_cells)
            col_max = min(grid.shape[1], col + margin_cells + 1)
            
            has_obstacle = False
            for r in range(row_min, row_max):
                for c in range(col_min, col_max):
                    # 计算到中心点的距离（栅格单位）
                    dr = r - row
                    dc = c - col
                    dist_sq = dr**2 + dc**2
                    if dist_sq <= margin_cells**2 and grid[r, c]:
                        has_obstacle = True
                        break
                if has_obstacle:
                    break
            
            if has_obstacle:
                blocked_count += 1
        
        # 如果检查的点太少，认为路径畅通（可能是路径点超出栅格范围）
        if total_checked < len(sampled_points) * 0.8:
            return False
        
        blocked_ratio = blocked_count / total_checked if total_checked > 0 else 0.0
        return blocked_ratio > blocked_ratio_threshold
    
    def is_point_free(self, world_pos: Tuple[float, float],
                     grid: np.ndarray,
                     grid_origin: Tuple[float, float],
                     margin: float = 0.6) -> bool:
        """
        检查世界坐标点是否自由（未被障碍物占据）
        
        Args:
            world_pos: 世界坐标 (x, y)
            grid: 占据栅格（bool）
            grid_origin: 栅格原点 (xmin, ymin)
            margin: 安全边距（米），默认0.6米（统一安全区参数，避免DWA误判）
            
        Returns:
            是否自由（True=自由，False=被占据）
        """
        x, y = world_pos
        row, col = self.world_to_grid((x, y), grid_origin)
        
        # 检查是否在栅格范围内
        if row < 0 or row >= grid.shape[0] or col < 0 or col >= grid.shape[1]:
            return True  # 超出栅格范围，视为自由
        
        # 检查安全边距内的栅格
        margin_cells = int(np.ceil(margin / self.grid_resolution))
        row_min = max(0, row - margin_cells)
        row_max = min(grid.shape[0], row + margin_cells + 1)
        col_min = max(0, col - margin_cells)
        col_max = min(grid.shape[1], col + margin_cells + 1)
        
        # 检查边距内的所有栅格
        for r in range(row_min, row_max):
            for c in range(col_min, col_max):
                if grid[r, c]:  # 发现障碍物
                    return False
        
        return True  # 边距内无障碍物，视为自由

