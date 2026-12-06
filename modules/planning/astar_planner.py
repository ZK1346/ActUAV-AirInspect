"""
A* 3D 路径规划器
基于参考实现 path-planning-airsim-scripts-main 的 A* 算法
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
import math


class AStarNode:
    """A* 节点类"""
    
    def __init__(self, prev_node=None, pos: Tuple[int, int, int] = None):
        self.pos = pos  # (x, y, z) 网格坐标
        self.H = None  # 启发式代价（到目标）
        self.G = None  # 实际代价（从起点）
        self.F = None  # 总代价 F = G + H
        self.prevNode = prev_node
    
    def __eq__(self, other):
        if other is None:
            return False
        return self.pos == other.pos
    
    def __lt__(self, other):
        if self.F is None or other.F is None:
            return False
        return self.F < other.F


class AStarPlanner3D:
    """
    3D A* 路径规划器
    
    基于参考实现，支持：
    - 3D 网格地图
    - 6 方向邻居搜索（前后左右上下）
    - 动态障碍物地图更新
    """
    
    def __init__(self, grid_resolution: float = 1.0):
        """
        初始化 A* 规划器
        
        Args:
            grid_resolution: 网格分辨率（米/格），默认 1.0 米
        """
        self.grid_resolution = grid_resolution
        self.obstacle_map = np.empty((0, 3), dtype=int)  # 障碍物网格坐标列表
        self.map_shape = None  # (width, height, depth) 网格地图尺寸
        
        # 6 方向邻居（前后左右上下）
        self.neighbor_dirs = [
            [1, 0, 0],   # 前
            [-1, 0, 0],  # 后
            [0, 1, 0],   # 右
            [0, -1, 0],  # 左
            [0, 0, 1],   # 上
            [0, 0, -1]   # 下
        ]
    
    def set_map_shape(self, shape: Tuple[int, int, int]):
        """
        设置地图尺寸
        
        Args:
            shape: (width, height, depth) 网格尺寸
        """
        self.map_shape = shape
    
    def add_obstacle(self, grid_pos: Tuple[int, int, int]):
        """
        添加障碍物到地图
        
        Args:
            grid_pos: (x, y, z) 网格坐标
        """
        pos_array = np.array([grid_pos], dtype=int)
        # 检查是否已存在
        if len(self.obstacle_map) == 0:
            self.obstacle_map = pos_array
        else:
            # 检查是否重复
            mask = np.all(self.obstacle_map == pos_array, axis=1)
            if not np.any(mask):
                self.obstacle_map = np.vstack([self.obstacle_map, pos_array])
    
    def add_obstacles(self, grid_positions: np.ndarray):
        """
        批量添加障碍物
        
        Args:
            grid_positions: Nx3 数组，每行是一个 (x, y, z) 网格坐标
        """
        if len(grid_positions) == 0:
            return
        
        # 转换为整数数组
        grid_positions = np.array(grid_positions, dtype=int)
        
        # 检查重复
        if len(self.obstacle_map) > 0:
            # 使用集合快速查找
            existing_set = set(map(tuple, self.obstacle_map))
            new_positions = []
            for pos in grid_positions:
                if tuple(pos) not in existing_set:
                    new_positions.append(pos)
            
            if len(new_positions) > 0:
                new_positions = np.array(new_positions, dtype=int)
                self.obstacle_map = np.vstack([self.obstacle_map, new_positions])
        else:
            self.obstacle_map = grid_positions
    
    def clear_obstacles(self):
        """清空障碍物地图"""
        self.obstacle_map = np.empty((0, 3), dtype=int)
    
    def is_obstacle(self, grid_pos: Tuple[int, int, int], 
                   inflation_radius: int = 1) -> bool:
        """
        检查网格位置是否是障碍物（带膨胀）
        
        Args:
            grid_pos: (x, y, z) 网格坐标
            inflation_radius: 膨胀半径（网格单位），考虑无人机尺寸
            
        Returns:
            是否是障碍物
        """
        if len(self.obstacle_map) == 0:
            return False
        
        # 如果膨胀半径为0，直接检查
        if inflation_radius == 0:
            pos_array = np.array([grid_pos], dtype=int)
            mask = np.all(self.obstacle_map == pos_array, axis=1)
            return np.any(mask)
        
        # 检查该位置及其周围（膨胀）是否有障碍物
        pos = np.array(grid_pos)
        distances = np.linalg.norm(self.obstacle_map - pos, axis=1)
        return np.any(distances <= inflation_radius)
    
    def inflate_obstacles(self, inflation_radius: int = 2):
        """
        膨胀障碍物（考虑无人机尺寸和细长障碍物）
        
        Args:
            inflation_radius: 膨胀半径（网格单位），默认2格（2米）
            对于细长障碍物（如路灯），需要更大的膨胀半径
        """
        if len(self.obstacle_map) == 0 or inflation_radius == 0:
            return
        
        # 生成膨胀后的障碍物
        inflated_obstacles = set()
        
        for obstacle in self.obstacle_map:
            # 在障碍物周围生成膨胀点
            # 使用更大的膨胀半径，确保细长障碍物（如路灯）能被完全覆盖
            for dx in range(-inflation_radius, inflation_radius + 1):
                for dy in range(-inflation_radius, inflation_radius + 1):
                    for dz in range(-inflation_radius, inflation_radius + 1):
                        # 只膨胀在半径内的点（使用欧氏距离）
                        dist_sq = dx*dx + dy*dy + dz*dz
                        if dist_sq <= inflation_radius * inflation_radius:
                            inflated_pos = (obstacle[0] + dx, obstacle[1] + dy, obstacle[2] + dz)
                            inflated_obstacles.add(inflated_pos)
        
        # 更新障碍物地图
        self.obstacle_map = np.array(list(inflated_obstacles), dtype=int)
    
    def world_to_grid(self, world_pos: Tuple[float, float, float], 
                      origin: Tuple[float, float, float] = (0, 0, 0)) -> Tuple[int, int, int]:
        """
        世界坐标转网格坐标
        
        Args:
            world_pos: (x, y, z) 世界坐标（米）
            origin: 网格原点世界坐标（米）
            
        Returns:
            (x, y, z) 网格坐标
        """
        x = int((world_pos[0] - origin[0]) / self.grid_resolution)
        y = int((world_pos[1] - origin[1]) / self.grid_resolution)
        z = int((world_pos[2] - origin[2]) / self.grid_resolution)
        return (x, y, z)
    
    def grid_to_world(self, grid_pos: Tuple[int, int, int],
                     origin: Tuple[float, float, float] = (0, 0, 0)) -> Tuple[float, float, float]:
        """
        网格坐标转世界坐标
        
        Args:
            grid_pos: (x, y, z) 网格坐标
            origin: 网格原点世界坐标（米）
            
        Returns:
            (x, y, z) 世界坐标（米）
        """
        x = origin[0] + grid_pos[0] * self.grid_resolution
        y = origin[1] + grid_pos[1] * self.grid_resolution
        z = origin[2] + grid_pos[2] * self.grid_resolution
        return (x, y, z)
    
    def get_neighbors(self, node: AStarNode) -> List[Tuple[int, int, int]]:
        """
        获取节点的邻居（6 方向）
        
        Args:
            node: 当前节点
            
        Returns:
            邻居网格坐标列表
        """
        neighbors = []
        x, y, z = node.pos
        
        for dx, dy, dz in self.neighbor_dirs:
            nx, ny, nz = x + dx, y + dy, z + dz
            
            # 检查边界
            if self.map_shape is not None:
                w, h, d = self.map_shape
                if not (0 <= nx < w and 0 <= ny < h and 0 <= nz < d):
                    continue
            
            # 检查是否是障碍物（考虑膨胀，确保路径安全）
            # 使用膨胀半径1，确保路径不会太靠近障碍物
            if self.is_obstacle((nx, ny, nz), inflation_radius=1):
                continue
            
            neighbors.append((nx, ny, nz))
        
        return neighbors
    
    def compute_cost(self, start_node: AStarNode, end_node: AStarNode, 
                    current_node: AStarNode):
        """
        计算节点代价
        
        Args:
            start_node: 起点节点
            end_node: 终点节点
            current_node: 当前节点
        """
        # G: 从起点到当前节点的实际代价（欧氏距离）
        start_pos = np.array(start_node.pos)
        current_pos = np.array(current_node.pos)
        current_node.G = np.linalg.norm(current_pos - start_pos)
        
        # H: 从当前节点到终点的启发式代价（欧氏距离）
        end_pos = np.array(end_node.pos)
        current_node.H = np.linalg.norm(end_pos - current_pos)
        
        # F: 总代价
        current_node.F = current_node.G + current_node.H
    
    def reconstruct_path(self, end_node: AStarNode) -> List[Tuple[int, int, int]]:
        """
        重构路径（从终点回溯到起点）
        
        Args:
            end_node: 终点节点
            
        Returns:
            路径列表（网格坐标），从起点到终点
        """
        path = []
        current = end_node
        
        while current is not None:
            path.append(current.pos)
            current = current.prevNode
        
        return path[::-1]  # 反转，从起点到终点
    
    def plan(self, start_world: Tuple[float, float, float],
             goal_world: Tuple[float, float, float],
             origin_world: Tuple[float, float, float] = (0, 0, 0),
             map_shape: Optional[Tuple[int, int, int]] = None,
             timeout: Optional[float] = None) -> Optional[List[Tuple[float, float, float]]]:
        """
        规划路径（带超时保护）
        
        Args:
            start_world: 起点世界坐标 (x, y, z)
            goal_world: 终点世界坐标 (x, y, z)
            origin_world: 网格原点世界坐标 (x, y, z)
            map_shape: 地图尺寸 (width, height, depth)，如果为 None 则自动计算
            timeout: 超时时间（秒），如果为 None 则不限制时间
            
        Returns:
            路径列表（世界坐标），如果无法找到路径或超时则返回 None
        """
        # 转换为网格坐标
        start_grid = self.world_to_grid(start_world, origin_world)
        goal_grid = self.world_to_grid(goal_world, origin_world)
        
        # 设置地图尺寸（如果未设置）
        if map_shape is None:
            # 自动计算地图尺寸（基于起点和终点）
            min_x = min(start_grid[0], goal_grid[0]) - 10
            max_x = max(start_grid[0], goal_grid[0]) + 10
            min_y = min(start_grid[1], goal_grid[1]) - 10
            max_y = max(start_grid[1], goal_grid[1]) + 10
            min_z = min(start_grid[2], goal_grid[2]) - 5
            max_z = max(start_grid[2], goal_grid[2]) + 5
            
            width = max_x - min_x + 1
            height = max_y - min_y + 1
            depth = max_z - min_z + 1
            
            # 调整起点和终点（相对于新原点）
            origin_world = self.grid_to_world((min_x, min_y, min_z), origin_world)
            start_grid = (start_grid[0] - min_x, start_grid[1] - min_y, start_grid[2] - min_z)
            goal_grid = (goal_grid[0] - min_x, goal_grid[1] - min_y, goal_grid[2] - min_z)
            
            map_shape = (width, height, depth)
        
        self.set_map_shape(map_shape)
        
        # 检查起点和终点是否是障碍物
        if self.is_obstacle(start_grid):
            print(f"⚠️  起点是障碍物: {start_grid}")
            return None
        
        if self.is_obstacle(goal_grid):
            print(f"⚠️  终点是障碍物: {goal_grid}")
            return None
        
        # A* 算法
        open_list = []
        closed_list = []
        
        start_node = AStarNode(None, start_grid)
        goal_node = AStarNode(None, goal_grid)
        
        self.compute_cost(start_node, goal_node, start_node)
        open_list.append(start_node)
        
        max_iterations = 10000
        iteration = 0
        
        # 超时保护：记录开始时间
        import time
        start_time = time.time() if timeout is not None else None
        
        while len(open_list) > 0 and iteration < max_iterations:
            iteration += 1
            
            # 超时检查（每10次迭代检查一次，避免频繁调用time.time()）
            if timeout is not None and start_time is not None:
                if iteration % 10 == 0:  # 每10次迭代检查一次
                    elapsed = time.time() - start_time
                    if elapsed > timeout:
                        print(f"⚠️  A*规划超时（{elapsed*1000:.0f}ms > {timeout*1000:.0f}ms），返回失败")
                        return None
            
            # 获取 F 值最小的节点（稳定排序：如果F值相同，按位置排序，确保结果一致）
            open_list.sort(key=lambda n: (n.F if n.F is not None else float('inf'), 
                                         n.pos[0] if n.pos else 0, 
                                         n.pos[1] if n.pos else 0, 
                                         n.pos[2] if n.pos else 0))
            current_node = open_list.pop(0)
            closed_list.append(current_node)
            
            # 检查是否到达终点
            if current_node == goal_node:
                # 重构路径
                path_grid = self.reconstruct_path(current_node)
                # 转换为世界坐标
                path_world = [self.grid_to_world(p, origin_world) for p in path_grid]
                return path_world
            
            # 获取邻居
            neighbors = self.get_neighbors(current_node)
            
            for neighbor_pos in neighbors:
                neighbor_node = AStarNode(current_node, neighbor_pos)
                
                # 检查是否在 closed_list 中
                if neighbor_node in closed_list:
                    continue
                
                # 计算代价
                self.compute_cost(start_node, goal_node, neighbor_node)
                
                # 检查是否在 open_list 中
                if neighbor_node not in open_list:
                    open_list.append(neighbor_node)
                else:
                    # 如果已在 open_list 中，检查是否需要更新
                    existing_node = next(n for n in open_list if n == neighbor_node)
                    if neighbor_node.F < existing_node.F:
                        existing_node.G = neighbor_node.G
                        existing_node.H = neighbor_node.H
                        existing_node.F = neighbor_node.F
                        existing_node.prevNode = current_node
        
        # 无法找到路径
        print(f"⚠️  无法找到路径（迭代次数: {iteration}）")
        return None

