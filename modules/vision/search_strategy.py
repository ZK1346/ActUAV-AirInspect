"""
视觉搜索策略
实现不同的搜索模式：旋转扫描、螺旋搜索、前向偏置搜索等
"""

import numpy as np
import math
import random
import time
from typing import List, Tuple, Optional, Dict
from enum import Enum
from utils.logger import get_logger

logger = get_logger()


class SearchMode(Enum):
    """搜索模式"""
    ROTATE_SCAN = "rotate_scan"  # 旋转扫描
    SPIRAL_SEARCH = "spiral_search"  # 螺旋搜索
    FORWARD_BIAS = "forward_bias"  # 前向偏置搜索
    GRID_SEARCH = "grid_search"  # 网格搜索


class VisionSearchStrategy:
    """
    视觉搜索策略
    
    功能：
    1. 生成搜索航点序列
    2. 根据检测结果调整搜索方向
    3. 支持多种搜索模式
    """
    
    def __init__(self, 
                 search_mode: SearchMode = SearchMode.ROTATE_SCAN,
                 scan_height: float = 10.0,  # 🔥 优化：提高到10m（扩大视野，适合20m距离检测）
                 scan_radius: float = 25.0,  # 🔥 优化：扩大到25m（确保20m距离的目标在搜索范围内）
                 rotation_steps: Optional[int] = None,  # 🔥 修复：改为可选，根据scan_radius动态计算
                 direction_hint: Optional[str] = None):
        """
        初始化搜索策略
        
        Args:
            search_mode: 搜索模式
            scan_height: 扫描高度（米）
            scan_radius: 扫描半径（米）
            rotation_steps: 旋转扫描的步数（360度分成多少步）
            direction_hint: 方向提示（如 "north", "east", "ahead", "lake_side"等）
        """
        self.search_mode = search_mode
        self.scan_height = scan_height
        self.scan_radius = scan_radius
        self.direction_hint = direction_hint
        # 🔥 关键修复：根据scan_radius动态计算rotation_steps，而不是固定值
        # 公式：航点数量 = max(8, min(16, int(scan_radius / 2.0)))
        # - 半径10m: 5个航点（太少，最少8个）
        # - 半径25m: 12个航点（适中）
        # - 半径50m: 16个航点（最多，避免太多）
        if rotation_steps is None:
            self.rotation_steps = max(8, min(16, int(scan_radius / 2.0)))
            logger.info(f"根据scan_radius={scan_radius:.1f}m动态计算rotation_steps={self.rotation_steps}")
        else:
            self.rotation_steps = rotation_steps
        self.direction_hint = direction_hint
        
        # 搜索状态
        self.current_step = 0
        self.search_center = None  # 搜索中心点
        self.detection_history = []  # 检测历史（用于调整搜索方向）
    
    def set_search_center(self, center: Tuple[float, float, float]):
        """
        设置搜索中心点
        
        Args:
            center: 中心点坐标 (x, y, z)
        """
        self.search_center = center
        self.current_step = 0
        self.detection_history = []
        logger.info(f"设置搜索中心: {center}")
    
    def generate_search_waypoints(self, 
                                  start_pos: Tuple[float, float, float],
                                  max_waypoints: int = 20) -> List[Tuple[float, float, float]]:
        """
        生成搜索航点序列
        
        Args:
            start_pos: 起始位置
            max_waypoints: 最大航点数
        
        Returns:
            航点列表
        """
        if self.search_center is None:
            self.search_center = start_pos
        
        waypoints = []
        
        if self.search_mode == SearchMode.ROTATE_SCAN:
            waypoints = self._generate_rotate_scan_waypoints(start_pos, max_waypoints)
        elif self.search_mode == SearchMode.SPIRAL_SEARCH:
            waypoints = self._generate_spiral_waypoints(start_pos, max_waypoints)
        elif self.search_mode == SearchMode.FORWARD_BIAS:
            waypoints = self._generate_forward_bias_waypoints(start_pos, max_waypoints)
        elif self.search_mode == SearchMode.GRID_SEARCH:
            waypoints = self._generate_grid_waypoints(start_pos, max_waypoints)
        else:
            logger.warning(f"未知搜索模式: {self.search_mode}，使用旋转扫描")
            waypoints = self._generate_rotate_scan_waypoints(start_pos, max_waypoints)
        
        return waypoints
    
    def _generate_rotate_scan_waypoints(self, 
                                       start_pos: Tuple[float, float, float],
                                       max_waypoints: int) -> List[Tuple[float, float, float]]:
        """
        增强版旋转扫描航点生成器：
        - 起始角随机化，避免总是从正前方开始
        - 若有方向提示，则以方向提示为中心，并加入随机扰动
        - 过滤距离起点过近的航点
        """
        center_x, center_y, center_z = self.search_center
        
        # 🔥 修复：使用时间戳确保每次生成不同的随机角度
        # 使用当前时间的微秒部分作为额外的随机性来源
        import time
        time_seed = int(time.time() * 1000000) % 1000000  # 使用微秒级时间戳
        random.seed(time_seed)
        
        # 1) 基础起始角：随机化（确保每次不同）
        base_angle = random.uniform(0, 2 * math.pi)
        logger.info(f"[rotate scan] 随机起始角: {math.degrees(base_angle):.1f}° (seed={time_seed})")
        
        # 🔥 Step 2回退：方向提示优先，但只接受基本方向（ahead/left/right/back）
        if self.direction_hint:
            try:
                try:
                    hint_angle = self._parse_direction_to_angle(self.direction_hint)
                    logger.info(f"[rotate scan] 方向提示 {self.direction_hint} → {math.degrees(hint_angle):.1f}°")
                    base_angle = hint_angle
                    # 简单扰动（±10°）
                    base_angle += random.uniform(-math.radians(10), math.radians(10))
                    logger.info(f"[rotate scan] 使用方向提示，起始角: {math.degrees(base_angle):.1f}° (方向提示: {math.degrees(hint_angle):.1f}° ± 10°)")
                except (ValueError, KeyError) as e:
                    logger.warning(f"[rotate scan] 方向提示 '{self.direction_hint}' 无效: {e}，忽略，使用随机方向")
                    self.direction_hint = None
            except (ValueError, KeyError) as e:
                logger.warning(f"[rotate scan] 方向提示 '{self.direction_hint}' 无效: {e}，忽略，使用随机方向")
                self.direction_hint = None
        
        # 如果没有方向提示，完全随机选择（0-360°）
        if not self.direction_hint:
            logger.info(f"[rotate scan] 无方向提示，随机选择起始角: {math.degrees(base_angle):.1f}°")
        
        # 2) 生成一圈航点
        waypoints: List[Tuple[float, float, float]] = []
        for i in range(self.rotation_steps):
            angle = base_angle + 2 * math.pi * i / self.rotation_steps
            x = center_x + self.scan_radius * math.cos(angle)
            y = center_y + self.scan_radius * math.sin(angle)
            z = self.scan_height
            waypoints.append((x, y, z))
        
        # 3) 过滤距离起点过近的航点（<2m）
        filtered_waypoints: List[Tuple[float, float, float]] = []
        for wp in waypoints:
            horizontal_dist = math.sqrt((wp[0] - start_pos[0])**2 + (wp[1] - start_pos[1])**2)
            if horizontal_dist >= 2.0:
                filtered_waypoints.append(wp)
            else:
                logger.debug(f"跳过与起始位置太近的航点: {wp} (水平距离: {horizontal_dist:.2f}m)")
        
        # 🔥 修复：如果全部被过滤，随机选择一个航点而不是总是选择第一个
        if not filtered_waypoints:
            if waypoints:
                # 随机选择一个航点，而不是总是选择第一个
                selected_wp = random.choice(waypoints)
                filtered_waypoints = [selected_wp]
                selected_idx = waypoints.index(selected_wp)
                selected_angle = base_angle + 2 * math.pi * selected_idx / self.rotation_steps
                logger.info(f"所有航点都被过滤，随机选择航点 {selected_idx+1}: {selected_wp} (角度: {math.degrees(selected_angle):.1f}°)")
            else:
                # 如果waypoints为空，生成一个默认航点
                filtered_waypoints = [(center_x + self.scan_radius, center_y, self.scan_height)]
                logger.warning("未生成任何航点，使用默认航点")
        
        # 4) 返回前 max_waypoints 个
        result = filtered_waypoints[:max_waypoints]
        
        # 🔥 修复：记录第一个航点的方向，用于调试
        if result:
            first_wp = result[0]
            first_angle = math.atan2(first_wp[1] - center_y, first_wp[0] - center_x)
            logger.info(f"第一个搜索航点: ({first_wp[0]:.2f}, {first_wp[1]:.2f}, {first_wp[2]:.2f}), 方向: {math.degrees(first_angle):.1f}° (从中心点({center_x:.2f}, {center_y:.2f}))")
        
        return result
    
    def _parse_direction_to_angle(self, direction: str) -> float:
        """
        将方向字符串转换为角度（弧度）
        
        🔥 Step 2回退：简化版本，只支持基本方向
        
        支持：
        - ahead/front: 前方（0°）
        - left: 左侧（-90°）
        - right: 右侧（+90°）
        - back/behind: 后方（180°）
        
        Args:
            direction: 方向字符串（如 "ahead", "left", "right", "back"）
        
        Returns:
            角度（弧度），0表示正东（AirSim坐标系）
        """
        direction_lower = direction.lower().strip()
        
        # 🔥 Step 2回退：只支持基本方向，拒绝down/up等视角词
        if direction_lower in ['down', 'downward', 'up', 'upward']:
            logger.warning(f"方向 '{direction}' 是视角词，不是水平方向，拒绝")
            raise ValueError(f"Invalid direction: {direction} (vertical view, not horizontal)")
        
        # 简化的方向映射（AirSim坐标系：X=东，Y=北）
        direction_map = {
            'ahead': 0.0,              # 前方（机头方向，0°）
            'front': 0.0,              # 前方（机头方向，0°）
            'left': -math.pi / 2,      # 左侧（-90°，看机体左侧）
            'right': math.pi / 2,      # 右侧（+90°，看机体右侧）
            'back': math.pi,           # 后方（180°）
            'behind': math.pi,         # 后方（180°）
        }
        
        # 检查是否完全匹配
        if direction_lower in direction_map:
            return direction_map[direction_lower]
        
        # 无法识别，返回None（让调用者处理）
        logger.warning(f"无法识别方向: {direction}，只支持 ahead/front/left/right/back/behind")
        raise ValueError(f"Unrecognized direction: {direction}")
    
    def _generate_spiral_waypoints(self,
                                  start_pos: Tuple[float, float, float],
                                  max_waypoints: int) -> List[Tuple[float, float, float]]:
        """
        生成螺旋搜索航点
        
        策略：从中心向外螺旋扩展
        """
        waypoints = []
        center_x, center_y, center_z = self.search_center
        
        # 确保在扫描高度
        if abs(start_pos[2] - self.scan_height) > 1.0:
            waypoints.append((center_x, center_y, self.scan_height))
        
        # 生成螺旋航点
        num_turns = 3
        points_per_turn = max(4, max_waypoints // num_turns)
        
        for turn in range(num_turns):
            radius = self.scan_radius * (turn + 1) / num_turns
            for i in range(points_per_turn):
                angle = 2 * math.pi * i / points_per_turn + turn * math.pi / 2
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)
                z = self.scan_height
                waypoints.append((x, y, z))
                
                if len(waypoints) >= max_waypoints:
                    break
            
            if len(waypoints) >= max_waypoints:
                break
        
        return waypoints[:max_waypoints]
    
    def _generate_forward_bias_waypoints(self,
                                        start_pos: Tuple[float, float, float],
                                        max_waypoints: int) -> List[Tuple[float, float, float]]:
        """
        生成前向偏置搜索航点
        
        策略：主要向前搜索，同时左右扫描
        """
        waypoints = []
        center_x, center_y, center_z = self.search_center
        
        # 确保在扫描高度
        if abs(start_pos[2] - self.scan_height) > 1.0:
            waypoints.append((center_x, center_y, self.scan_height))
        
        # 前向搜索（主要方向）
        forward_steps = max_waypoints // 2
        for i in range(1, forward_steps + 1):
            x = center_x + self.scan_radius * i / forward_steps
            y = center_y
            z = self.scan_height
            waypoints.append((x, y, z))
        
        # 左右扫描
        side_steps = max_waypoints - len(waypoints)
        for i in range(side_steps):
            side = 1 if i % 2 == 0 else -1
            x = center_x + self.scan_radius
            y = center_y + side * self.scan_radius * (i // 2 + 1) / (side_steps // 2 + 1)
            z = self.scan_height
            waypoints.append((x, y, z))
        
        return waypoints[:max_waypoints]
    
    def _generate_grid_waypoints(self,
                                 start_pos: Tuple[float, float, float],
                                 max_waypoints: int) -> List[Tuple[float, float, float]]:
        """
        生成网格搜索航点
        
        策略：在矩形区域内网格搜索
        """
        waypoints = []
        center_x, center_y, center_z = self.search_center
        
        # 确保在扫描高度
        if abs(start_pos[2] - self.scan_height) > 1.0:
            waypoints.append((center_x, center_y, self.scan_height))
        
        # 计算网格尺寸
        grid_size = int(math.sqrt(max_waypoints))
        step_size = self.scan_radius * 2 / grid_size
        
        for i in range(grid_size):
            for j in range(grid_size):
                x = center_x - self.scan_radius + i * step_size
                y = center_y - self.scan_radius + j * step_size
                z = self.scan_height
                waypoints.append((x, y, z))
                
                if len(waypoints) >= max_waypoints:
                    break
            
            if len(waypoints) >= max_waypoints:
                break
        
        return waypoints[:max_waypoints]
    
    def update_with_detection(self, 
                             detection: Optional[Dict],
                             current_pos: Tuple[float, float, float]):
        """
        根据检测结果更新搜索策略
        
        Args:
            detection: 检测结果（如果找到目标）
            current_pos: 当前位置
        """
        if detection:
            self.detection_history.append({
                'pos': current_pos,
                'detection': detection,
                'timestamp': time.time() if 'time' in dir() else 0
            })
            
            # 如果检测到目标，可以调整搜索中心
            # 例如：向检测方向移动搜索中心
            logger.info(f"检测到目标，更新搜索策略: {detection.get('class_name', 'unknown')}")
    
    def get_best_direction(self) -> Optional[Tuple[float, float]]:
        """
        根据检测历史获取最佳搜索方向
        
        Returns:
            最佳方向 (dx, dy)，归一化向量
        """
        if not self.detection_history:
            return None
        
        # 计算检测点的平均方向
        positions = [d['pos'] for d in self.detection_history]
        if not positions:
            return None
        
        # 计算从搜索中心到检测点的平均方向
        center = np.array(self.search_center[:2])
        avg_pos = np.mean([np.array(p[:2]) for p in positions], axis=0)
        direction = avg_pos - center
        
        # 归一化
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        
        return tuple(direction)

