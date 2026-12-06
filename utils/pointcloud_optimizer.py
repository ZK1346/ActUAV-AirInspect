"""
点云处理优化模块
提供智能降采样、缓存和空间索引功能，提升点云处理性能
"""

import numpy as np
import time
from typing import Optional, Tuple, Dict
from collections import deque
from utils.logger import get_logger

logger = get_logger()

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger.warning("scipy未安装，将使用numpy实现空间索引（性能较低）")

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


class PointCloudOptimizer:
    """点云处理优化器"""
    
    def __init__(self, 
                 max_cache_size: int = 3,
                 voxel_size: float = 0.2,
                 max_points: int = 5000,
                 enable_kdtree: bool = True,
                 cache_ttl: float = 0.1):
        """
        初始化点云优化器
        
        Args:
            max_cache_size: 最大缓存数量（最近N帧）
            voxel_size: 体素下采样大小（米）
            max_points: 最大点数（超过此数量会强制降采样）
            enable_kdtree: 是否启用KD-tree空间索引
            cache_ttl: 缓存生存时间（秒）
        """
        self.max_cache_size = max_cache_size
        self.voxel_size = voxel_size
        self.max_points = max_points
        self.enable_kdtree = enable_kdtree and HAS_SCIPY
        self.cache_ttl = cache_ttl
        
        # 点云缓存（最近N帧）
        self.point_cache: deque = deque(maxlen=max_cache_size)
        self.cache_timestamps: deque = deque(maxlen=max_cache_size)
        
        # KD-tree缓存
        self._kdtree: Optional[cKDTree] = None
        self._kdtree_points: Optional[np.ndarray] = None
        self._kdtree_timestamp: float = 0.0
        
        # 统计信息
        self.stats = {
            'total_processed': 0,
            'total_downsampled': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_processing_time': 0.0,
        }
    
    def voxel_downsample(self, points: np.ndarray, voxel_size: Optional[float] = None) -> np.ndarray:
        """
        体素下采样（使用Open3D或numpy实现）
        
        Args:
            points: 输入点云 (N, 3)
            voxel_size: 体素大小（如果为None，使用默认值）
        
        Returns:
            下采样后的点云
        """
        if len(points) == 0:
            return points
        
        if voxel_size is None:
            voxel_size = self.voxel_size
        
        # 优先使用Open3D（更快）
        if HAS_OPEN3D:
            try:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
                downsampled = pcd.voxel_down_sample(voxel_size)
                if len(downsampled.points) > 0:
                    return np.asarray(downsampled.points, dtype=np.float32)
                else:
                    return np.zeros((0, 3), dtype=np.float32)
            except Exception as e:
                logger.debug(f"Open3D下采样失败，使用numpy实现: {e}")
        
        # Fallback: numpy实现
        discretized = np.floor(points / voxel_size).astype(np.int32)
        uniq, indices = np.unique(discretized, axis=0, return_inverse=True)
        
        if len(uniq) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        
        pts_agg = np.zeros((uniq.shape[0], 3), dtype=np.float32)
        counts = np.zeros((uniq.shape[0],), dtype=np.int32)
        
        for i, idx in enumerate(indices):
            pts_agg[idx] += points[i]
            counts[idx] += 1
        
        # 避免除零
        valid = counts > 0
        pts_agg[valid] /= counts[valid, None]
        
        return pts_agg[valid]
    
    def adaptive_downsample(self, points: np.ndarray, 
                           max_points: Optional[int] = None,
                           distance_based: bool = True) -> np.ndarray:
        """
        自适应降采样
        
        策略：
        1. 如果点数超过max_points，使用体素下采样
        2. 如果启用距离加权，近距离点保留更多
        
        Args:
            points: 输入点云 (N, 3)
            max_points: 最大点数（如果为None，使用默认值）
            distance_based: 是否使用距离加权采样
        
        Returns:
            降采样后的点云
        """
        if len(points) == 0:
            return points
        
        if max_points is None:
            max_points = self.max_points
        
        # 如果点数已经足够少，直接返回
        if len(points) <= max_points:
            return points
        
        self.stats['total_downsampled'] += 1
        
        # 距离加权采样
        if distance_based and len(points) > 0:
            # 计算到原点的距离（假设原点在(0,0,0)）
            distances = np.linalg.norm(points, axis=1)
            
            # 近距离点权重更高
            weights = 1.0 / (distances + 1.0)
            weights = weights / np.sum(weights)
            
            # 使用权重采样
            indices = np.random.choice(
                len(points), 
                size=max_points, 
                replace=False, 
                p=weights
            )
            return points[indices]
        else:
            # 简单随机采样
            indices = np.random.choice(len(points), size=max_points, replace=False)
            return points[indices]
    
    def filter_by_range(self, points: np.ndarray, 
                       center: np.ndarray,
                       min_range: float = 0.3,
                       max_range: float = 10.0) -> np.ndarray:
        """
        按距离过滤点云
        
        Args:
            points: 输入点云 (N, 3)
            center: 中心点位置 (3,)
            min_range: 最小距离（米）
            max_range: 最大距离（米）
        
        Returns:
            过滤后的点云
        """
        if len(points) == 0:
            return points
        
        distances = np.linalg.norm(points - center, axis=1)
        mask = (distances >= min_range) & (distances <= max_range)
        return points[mask]
    
    def optimize_pointcloud(self, 
                           points: np.ndarray,
                           center: Optional[np.ndarray] = None,
                           min_range: float = 0.3,
                           max_range: float = 10.0,
                           use_cache: bool = True) -> np.ndarray:
        """
        优化点云处理流程
        
        完整流程：
        1. 距离过滤
        2. 自适应降采样
        3. 体素下采样（如果需要）
        4. 缓存（可选）
        
        Args:
            points: 输入点云 (N, 3)
            center: 中心点位置（用于距离过滤）
            min_range: 最小距离
            max_range: 最大距离
            use_cache: 是否使用缓存
        
        Returns:
            优化后的点云
        """
        start_time = time.time()
        
        if len(points) == 0:
            return points
        
        # 1. 距离过滤
        if center is not None:
            points = self.filter_by_range(points, center, min_range, max_range)
        
        if len(points) == 0:
            return points
        
        # 2. 自适应降采样（如果点数过多）
        if len(points) > self.max_points:
            points = self.adaptive_downsample(points, max_points=self.max_points)
        
        # 3. 体素下采样（进一步减少点数）
        if len(points) > self.max_points // 2:
            points = self.voxel_downsample(points, voxel_size=self.voxel_size)
        
        # 4. 更新缓存
        if use_cache:
            current_time = time.time()
            self.point_cache.append(points.copy())
            self.cache_timestamps.append(current_time)
        
        # 更新统计
        processing_time = time.time() - start_time
        self.stats['total_processed'] += 1
        self.stats['avg_processing_time'] = (
            (self.stats['avg_processing_time'] * (self.stats['total_processed'] - 1) + processing_time) 
            / self.stats['total_processed']
        )
        
        return points
    
    def get_cached_pointcloud(self, max_age: Optional[float] = None) -> Optional[np.ndarray]:
        """
        获取缓存的点云
        
        Args:
            max_age: 最大缓存年龄（秒），如果为None，使用cache_ttl
        
        Returns:
            缓存的点云，如果不存在或过期则返回None
        """
        if len(self.point_cache) == 0:
            self.stats['cache_misses'] += 1
            return None
        
        if max_age is None:
            max_age = self.cache_ttl
        
        current_time = time.time()
        latest_timestamp = self.cache_timestamps[-1]
        
        if current_time - latest_timestamp > max_age:
            self.stats['cache_misses'] += 1
            return None
        
        self.stats['cache_hits'] += 1
        return self.point_cache[-1].copy()
    
    def build_kdtree(self, points: np.ndarray):
        """
        构建KD-tree空间索引（用于快速最近邻查询）
        
        Args:
            points: 点云 (N, 3)
        """
        if not self.enable_kdtree:
            return
        
        if len(points) == 0:
            self._kdtree = None
            self._kdtree_points = None
            return
        
        try:
            self._kdtree = cKDTree(points)
            self._kdtree_points = points.copy()
            self._kdtree_timestamp = time.time()
        except Exception as e:
            logger.warning(f"构建KD-tree失败: {e}")
            self._kdtree = None
    
    def query_nearest_points(self, 
                            query_points: np.ndarray,
                            k: int = 1,
                            max_distance: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        查询最近邻点（使用KD-tree加速）
        
        Args:
            query_points: 查询点 (M, 3)
            k: 最近邻数量
            max_distance: 最大查询距离
        
        Returns:
            (distances, indices) 距离和索引
        """
        if self._kdtree is None or self._kdtree_points is None:
            # Fallback: 使用numpy计算
            if len(query_points) == 0:
                return np.array([]), np.array([])
            
            distances = np.linalg.norm(
                self._kdtree_points[:, None, :] - query_points[None, :, :],
                axis=2
            )
            indices = np.argmin(distances, axis=0)
            min_distances = distances[indices, np.arange(len(query_points))]
            
            # 过滤最大距离
            mask = min_distances <= max_distance
            return min_distances[mask], indices[mask]
        
        try:
            distances, indices = self._kdtree.query(query_points, k=k, distance_upper_bound=max_distance)
            
            if k == 1:
                # 处理单点查询
                if distances.ndim == 0:
                    distances = np.array([distances])
                    indices = np.array([indices])
                # 过滤无效结果
                valid = distances < np.inf
                return distances[valid], indices[valid]
            else:
                # 多点查询
                valid = distances < np.inf
                return distances[valid], indices[valid]
        except Exception as e:
            logger.warning(f"KD-tree查询失败: {e}")
            return np.array([]), np.array([])
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        cache_hit_rate = 0.0
        if self.stats['cache_hits'] + self.stats['cache_misses'] > 0:
            cache_hit_rate = self.stats['cache_hits'] / (
                self.stats['cache_hits'] + self.stats['cache_misses']
            )
        
        return {
            **self.stats,
            'cache_hit_rate': cache_hit_rate,
            'kdtree_enabled': self.enable_kdtree,
            'cache_size': len(self.point_cache),
        }
    
    def reset(self):
        """重置优化器状态"""
        self.point_cache.clear()
        self.cache_timestamps.clear()
        self._kdtree = None
        self._kdtree_points = None
        self.stats = {
            'total_processed': 0,
            'total_downsampled': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_processing_time': 0.0,
        }

