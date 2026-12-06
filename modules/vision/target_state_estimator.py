"""
目标状态估计器（Target State Estimator）

核心设计理念：
- 目标位置不是"一次算出来就完了"，而是一个被持续更新、被验证、被拒绝的状态
- 从 heuristics 拼凑 → 可置信的状态估计模块
- 实现 belief(state) → update → plan → act → update 的闭环

关键能力：
1. 持续的状态更新机制
2. 状态验证机制（多帧tracking、一致性约束）
3. 状态拒绝机制（置信度驱动回退）
4. ROI深度采样
5. 多帧融合
"""

import numpy as np
import time
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field
from enum import Enum
from utils.logger import get_logger

logger = get_logger()


class EstimationMethod(Enum):
    """距离估计方法"""
    LIDAR_POINTCLOUD = "lidar_pointcloud"
    DEPTH_CENTER = "depth_center"
    DEPTH_CENTER_UNRELIABLE = "depth_center_unreliable"
    BBOX_AREA = "bbox_area"
    UNKNOWN = "unknown"


@dataclass
class TargetState:
    """
    目标状态（持续更新的状态）
    
    这不是一次性的估计结果，而是被持续追踪和更新的状态
    """
    # 位置信息（NED坐标系，地面坐标z=0）
    position: Tuple[float, float, float]  # (x, y, z)
    
    # 距离估计
    distance: float  # 估计距离（米）
    
    # 估计方法
    method: EstimationMethod
    
    # 置信度（0.0-1.0）
    confidence: float = 0.0
    
    # 状态历史（用于多帧tracking和一致性检查）
    history: List[Dict] = field(default_factory=list)
    
    # 时间戳
    timestamp: float = field(default_factory=time.time)
    
    # 状态有效性
    is_valid: bool = True
    
    # 拒绝原因（如果is_valid=False）
    rejection_reason: Optional[str] = None
    
    def update(self, 
               new_position: Tuple[float, float, float],
               new_distance: float,
               new_method: EstimationMethod,
               new_confidence: float,
               current_pos: Tuple[float, float, float]) -> bool:
        """
        更新目标状态
        
        Args:
            new_position: 新的位置估计
            new_distance: 新的距离估计
            new_method: 估计方法
            new_confidence: 置信度
            current_pos: 当前位置（用于一致性检查）
        
        Returns:
            是否接受这次更新
        """
        # 一致性检查：如果新位置与历史位置差异过大，可能拒绝
        if len(self.history) > 0:
            last_pos = self.history[-1]['position']
            pos_diff = np.linalg.norm(np.array(new_position[:2]) - np.array(last_pos[:2]))
            
            # 如果位置差异 > 5m，且置信度不高，拒绝更新
            if pos_diff > 5.0 and new_confidence < 0.5:
                logger.warning(f"位置差异过大（{pos_diff:.2f}m），且置信度低（{new_confidence:.2f}），拒绝更新")
                return False
        
        # 接受更新
        self.position = new_position
        self.distance = new_distance
        self.method = new_method
        self.confidence = new_confidence
        self.timestamp = time.time()
        self.is_valid = True
        self.rejection_reason = None
        
        # 记录历史
        self.history.append({
            'position': new_position,
            'distance': new_distance,
            'method': new_method,
            'confidence': new_confidence,
            'timestamp': self.timestamp,
            'current_pos': current_pos
        })
        
        # 保持历史长度（最多保留10个）
        if len(self.history) > 10:
            self.history.pop(0)
        
        return True
    
    def reject(self, reason: str):
        """拒绝当前状态"""
        self.is_valid = False
        self.rejection_reason = reason
        logger.warning(f"目标状态被拒绝: {reason}")
    
    def get_smoothed_position(self, window_size: int = 3) -> Tuple[float, float, float]:
        """
        获取平滑后的位置（使用历史窗口）
        
        Args:
            window_size: 历史窗口大小
        
        Returns:
            平滑后的位置
        """
        if len(self.history) == 0:
            return self.position
        
        # 使用最近N个位置的中位数
        recent_positions = [h['position'] for h in self.history[-window_size:]]
        recent_positions.append(self.position)
        
        positions_array = np.array(recent_positions)
        smoothed = np.median(positions_array, axis=0)
        
        return tuple(smoothed)
    
    def get_consistency_score(self) -> float:
        """
        计算状态一致性分数（0.0-1.0）
        
        基于历史位置的方差
        """
        if len(self.history) < 2:
            return 1.0
        
        positions = [h['position'] for h in self.history[-5:]]  # 最近5个
        positions.append(self.position)
        
        positions_array = np.array(positions)
        
        # 计算位置方差（只考虑x, y）
        xy_variance = np.var(positions_array[:, :2], axis=0)
        total_variance = np.sum(xy_variance)
        
        # 方差越小，一致性越高
        # 如果方差 < 1.0，一致性分数 = 1.0
        # 如果方差 > 10.0，一致性分数 = 0.0
        consistency = max(0.0, min(1.0, 1.0 - total_variance / 10.0))
        
        return consistency


class TargetStateEstimator:
    """
    目标状态估计器
    
    核心功能：
    1. 持续更新目标状态（不是一次性计算）
    2. 多帧tracking和一致性约束
    3. 置信度驱动回退
    4. ROI深度采样和多帧融合
    """
    
    def __init__(self, api, disable_depth_for_mvp: bool = False):
        """
        初始化目标状态估计器
        
        Args:
            api: AirSim API实例
            disable_depth_for_mvp: 如果为True，完全禁用depth估计，只使用bbox面积估计（P0-3: MVP模式）
        """
        self.api = api
        self.current_state: Optional[TargetState] = None
        self.disable_depth_for_mvp = disable_depth_for_mvp  # 🔥 P0-3: MVP模式禁用depth
        
        # 配置参数
        self.min_confidence = 0.3  # 最小置信度阈值
        self.max_position_variance = 5.0  # 最大位置方差（米）
        self.tracking_window_size = 5  # tracking窗口大小
        
    def estimate(self,
                 detection: Dict,
                 current_pos: Tuple[float, float, float],
                 current_yaw: float) -> Optional[TargetState]:
        """
        估计目标状态（持续更新）
        
        Args:
            detection: 检测结果（包含bbox等）
            current_pos: 当前位置（NED坐标系）
            current_yaw: 当前yaw角度（弧度）
        
        Returns:
            更新后的目标状态，如果失败返回None
        """
        try:
            # 🔥 P1-A: 检查current_pos是否为None
            if current_pos is None:
                logger.error("❌ TargetStateEstimator.estimate: current_pos is None，无法估计目标状态")
                return None
            
            # 🔥 P1-A: 检查current_yaw是否为None，如果是则使用0.0（默认值）
            if current_yaw is None:
                logger.warning("⚠️ TargetStateEstimator.estimate: current_yaw is None，使用默认值0.0")
                current_yaw = 0.0
            
            # 1. 估计距离（使用多种方法）
            logger.debug("TargetStateEstimator: 开始估计距离...")
            distance_result = self._estimate_distance(
                detection, current_pos, current_yaw
            )
            logger.debug(f"TargetStateEstimator: 距离估计完成，结果: {distance_result}")
            
            if distance_result is None:
                logger.error("❌ 所有距离估计方法都失败（LiDAR、深度图、bbox面积），无法估计目标距离")
                if self.current_state:
                    self.current_state.reject("所有距离估计方法都失败")
                return None
            
            estimated_distance, method, confidence = distance_result
            
            # 🔥 P1-A: 检查estimated_distance是否为None
            if estimated_distance is None:
                logger.error("❌ TargetStateEstimator.estimate: estimated_distance is None，无法计算目标位置")
                return None
            
            # 2. 计算目标位置
            # 🔥 关键修复：根据检测视角和bbox中心偏移计算正确的目标方向
            view_name = detection.get('view', detection.get('view_name', 'front'))
            bbox = detection.get('bbox', detection.get('bbox_xyxy', []))
            
            # 计算bbox中心在图像中的位置
            if len(bbox) >= 4:
                bbox_center_x = (bbox[0] + bbox[2]) / 2.0
                image_width = detection.get('image_shape', [640, 480])[0] if isinstance(detection.get('image_shape'), (list, tuple)) else 640
                
                # 计算bbox中心相对于图像中心的偏移（归一化到[-1, 1]）
                offset_x = (bbox_center_x - image_width / 2.0) / (image_width / 2.0)
                
                # 根据视角计算基础角度偏移
                # AirSim坐标系：X=东，Y=北，yaw=0表示正东
                if view_name == 'right':
                    # 右侧相机：相对于机头方向向右90度
                    view_offset = np.radians(90.0)  # 右=南=-90度，但这里是相对于机头的，所以是+90度
                elif view_name == 'left':
                    # 左侧相机：相对于机头方向向左90度
                    view_offset = np.radians(-90.0)  # 左=北=+90度，但这里是相对于机头的，所以是-90度
                elif view_name == 'back' or view_name == 'behind':
                    # 后方相机：相对于机头方向向后180度
                    view_offset = np.radians(180.0)
                else:
                    # front视角或其他：相对于机头方向向前0度
                    view_offset = 0.0
                
                # 计算bbox中心在相机视野内的角度偏移（基于FOV）
                # 假设FOV为90度，则offset_x * 45度 = 角度偏移
                fov_horizontal = np.radians(90.0)  # 默认90度
                bbox_angle_offset = offset_x * (fov_horizontal / 2.0)
                
                # 最终目标方向 = 当前yaw + 视角偏移 + bbox角度偏移
                target_yaw = current_yaw + view_offset + bbox_angle_offset
                
                logger.debug(f"位置估计方向计算: view={view_name}, current_yaw={np.degrees(current_yaw):.1f}°, view_offset={np.degrees(view_offset):.1f}°, bbox_offset={np.degrees(bbox_angle_offset):.1f}°, target_yaw={np.degrees(target_yaw):.1f}°")
            else:
                # 如果没有bbox信息，只使用视角偏移
                if view_name == 'right':
                    target_yaw = current_yaw + np.radians(90.0)
                elif view_name == 'left':
                    target_yaw = current_yaw + np.radians(-90.0)
                elif view_name == 'back' or view_name == 'behind':
                    target_yaw = current_yaw + np.radians(180.0)
                else:
                    target_yaw = current_yaw
                logger.debug(f"位置估计方向计算（无bbox）: view={view_name}, current_yaw={np.degrees(current_yaw):.1f}°, target_yaw={np.degrees(target_yaw):.1f}°")
            
            dx = estimated_distance * np.cos(target_yaw)
            dy = estimated_distance * np.sin(target_yaw)
            target_pos = (
                current_pos[0] + dx,
                current_pos[1] + dy,
                0.0  # 地面高度
            )
            
            # 3. 更新或创建状态
            if self.current_state is None:
                # 首次创建状态
                self.current_state = TargetState(
                    position=target_pos,
                    distance=estimated_distance,
                    method=method,
                    confidence=confidence
                )
                logger.info(f"创建目标状态: 位置={target_pos}, 距离={estimated_distance:.2f}m, 方法={method.value}, 置信度={confidence:.2f}")
            else:
                # 更新现有状态
                success = self.current_state.update(
                    new_position=target_pos,
                    new_distance=estimated_distance,
                    new_method=method,
                    new_confidence=confidence,
                    current_pos=current_pos
                )
                
                if not success:
                    # 更新被拒绝，状态可能无效
                    return None
                
                logger.debug(f"更新目标状态: 位置={target_pos}, 距离={estimated_distance:.2f}m, 置信度={confidence:.2f}")
            
            # 4. 验证状态一致性
            consistency_score = self.current_state.get_consistency_score()
            if consistency_score < 0.5:
                logger.warning(f"状态一致性低（{consistency_score:.2f}），可能不可靠")
                self.current_state.confidence *= consistency_score  # 降低置信度
            
            # 5. 检查置信度阈值
            if self.current_state.confidence < self.min_confidence:
                logger.warning(f"置信度过低（{self.current_state.confidence:.2f} < {self.min_confidence}），拒绝状态")
                self.current_state.reject("置信度过低")
                return None
            
            return self.current_state
            
        except Exception as e:
            logger.error(f"目标状态估计失败: {e}")
            if self.current_state:
                self.current_state.reject(f"估计异常: {e}")
            return None
    
    def _estimate_distance_from_bbox(self, bbox: List[float], image_shape: List[int]) -> float:
        """
        基于 bbox 面积占比的平滑伪距离估计（连续函数）：
        estimated_dist = clip(C / sqrt(area_ratio), 3, 25)
        经验标定：C=1.2 时，area≈0.15 -> ~3.1m，area≈0.01 -> ~12m。
        """
        if not isinstance(image_shape, (list, tuple)) or len(image_shape) < 2:
            image_shape = [640, 480]
        w = float(max(1.0, image_shape[0]))
        h = float(max(1.0, image_shape[1]))
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw = max(1.0, abs(x2 - x1))
        bh = max(1.0, abs(y2 - y1))
        area_ratio = max(1e-6, min(1.0, (bw * bh) / (w * h)))
        c = 1.2
        estimated_dist = c / float(np.sqrt(area_ratio))
        return float(np.clip(estimated_dist, 3.0, 25.0))

    def _estimate_distance(self,
                          detection: Dict,
                          current_pos: Tuple[float, float, float],
                          yaw: float) -> Optional[Tuple[float, EstimationMethod, float]]:
        """
        估计距离（使用多种方法，返回最佳结果）
        
        Returns:
            (距离, 方法, 置信度) 或 None
        """
        bbox = detection['bbox']
        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]
        bbox_area = max(bbox_width * bbox_height, 1)
        
        # 先计算 bbox 平滑伪距离（用于选择深度策略与 fallback）
        image_shape = detection.get('image_shape', [640, 480])
        if not isinstance(image_shape, (list, tuple)) or len(image_shape) < 2:
            image_shape = [640, 480]  # 默认值
        preliminary_distance = self._estimate_distance_from_bbox(bbox, list(image_shape))
        
        # 🔥 P0-3: MVP模式完全禁用depth，立即fallback到bbox
        if self.disable_depth_for_mvp:
            logger.debug("🔥 P0-3: MVP模式，完全禁用depth估计，只使用bbox面积估计")
            depth_result = None
        # 🔥 关键修复：检查IOLoop状态，如果已死锁，完全跳过深度图获取
        elif getattr(self.api, '_ioloop_deadlocked', False):
            logger.warning("⚠️ IOLoop已死锁，跳过深度图获取，只使用bbox面积估计")
            depth_result = None
        else:
            # 🔥 定位不使用点云：点云只用于路径规划和避障，不用于定位
            # 定位只使用：深度图 + bbox面积估计
            # 远距离（>20m）：直接使用bbox面积估计（深度图可能不可靠）
            # 中距离（10-20m）：尝试深度图，失败则用bbox面积
            # 近距离（<10m）：优先使用深度图
            lidar_distance = None  # 🔥 定位不使用点云
            if preliminary_distance > 20.0:
                # 远距离：直接使用bbox面积估计，不尝试深度图（节省计算）
                logger.debug(f"初步距离估计 {preliminary_distance:.1f}m > 20m，远距离，直接使用bbox面积估计（深度图在远距离可能不可靠）")
                depth_result = None
            elif preliminary_distance > 10.0:
                # 中距离：尝试深度图
                logger.debug(f"初步距离估计 {preliminary_distance:.1f}m在10-20m，中距离，尝试深度图")
                try:
                    depth_result = self._estimate_distance_from_depth(bbox)
                    # 🔥 关键修复：如果深度图获取过程中IOLoop死锁，立即标记并返回None
                    if getattr(self.api, '_ioloop_deadlocked', False):
                        logger.warning("⚠️ 深度图获取过程中IOLoop死锁，跳过深度图")
                        depth_result = None
                except ConnectionError as e:
                    if "IOLoop" in str(e) or "死锁" in str(e):
                        logger.warning(f"⚠️ 深度图获取时IOLoop死锁: {e}，跳过深度图")
                        depth_result = None
                    else:
                        raise
            else:
                # 近距离：优先使用深度图
                logger.debug(f"初步距离估计 {preliminary_distance:.1f}m < 10m，近距离，优先使用深度图")
                try:
                    depth_result = self._estimate_distance_from_depth(bbox)
                    # 🔥 关键修复：如果深度图获取过程中IOLoop死锁，立即标记并返回None
                    if getattr(self.api, '_ioloop_deadlocked', False):
                        logger.warning("⚠️ 深度图获取过程中IOLoop死锁，跳过深度图")
                        depth_result = None
                except ConnectionError as e:
                    if "IOLoop" in str(e) or "死锁" in str(e):
                        logger.warning(f"⚠️ 深度图获取时IOLoop死锁: {e}，跳过深度图")
                        depth_result = None
                    else:
                        raise
        
        # 策略3：bbox 平滑伪距离（连续变化，避免阶梯抽搐）
        bbox_distance = preliminary_distance
        logger.debug(
            "bbox平滑距离估计: bbox=[%.0f,%.0f,%.0f,%.0f], area_px=%.0f, dist=%.2fm",
            float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]), float(bbox_area), float(bbox_distance)
        )
        
        # 🔥 定位不使用点云：只使用深度图 + bbox面积估计
        # 如果深度图可用
        if depth_result is not None:
            distance, is_reliable = depth_result
            
            # 🔥 关键修复：如果深度图距离太近（<2m）且与bbox差异过大（>5m），深度图可能是地面或其他物体，拒绝使用
            if distance < 2.0 and abs(distance - bbox_distance) > 5.0:
                logger.warning(f"深度图({distance:.2f}m)太近且与bbox({bbox_distance:.2f}m)差异过大(>{abs(distance - bbox_distance):.2f}m)，可能是地面或其他物体，拒绝使用深度图，只使用bbox估计")
                # 只使用bbox估计
                method = EstimationMethod.BBOX_AREA
                confidence = 0.3
                logger.info(f"使用bbox面积估计: {bbox_distance:.2f}m")
                return (bbox_distance, method, confidence)
            
            # 如果深度图和bbox估计差异过大，进行权重融合
            if abs(distance - bbox_distance) > 2.0:
                logger.warning(f"深度图({distance:.2f}m)和bbox({bbox_distance:.2f}m)差异过大，进行权重融合")
                # 基于bbox面积的权重
                if bbox_area < 500:
                    # 远距离，优先相信bbox
                    weight_bbox = 0.8
                    weight_depth = 0.2
                elif bbox_area < 5000:
                    # 适中，优先相信深度图（但如果深度图太近，降低权重）
                    if distance < 3.0:
                        # 深度图太近，可能不可靠，降低权重
                        weight_bbox = 0.6
                        weight_depth = 0.4
                    else:
                        weight_bbox = 0.3
                        weight_depth = 0.7
                else:
                    # 近距离，优先相信深度图
                    weight_bbox = 0.2
                    weight_depth = 0.8
                
                distance = weight_depth * distance + weight_bbox * bbox_distance
                method = EstimationMethod.DEPTH_CENTER_UNRELIABLE if is_reliable else EstimationMethod.DEPTH_CENTER_UNRELIABLE
                confidence = 0.5  # 融合后降低置信度
                logger.info(f"深度图+bbox融合: 深度图={depth_result[0]:.2f}m, bbox={bbox_distance:.2f}m, 融合={distance:.2f}m")
                return (distance, method, confidence)
            
            method = EstimationMethod.DEPTH_CENTER if is_reliable else EstimationMethod.DEPTH_CENTER_UNRELIABLE
            confidence = 0.7 if is_reliable else 0.4
            return (distance, method, confidence)
        
        # 策略4：回退到bbox面积启发式（作为最后的fallback）
        logger.info(f"所有传感器方法（LiDAR、深度图）都不可用，使用bbox面积估计: {bbox_distance:.2f}m")
        return (bbox_distance, EstimationMethod.BBOX_AREA, 0.3)
    
    def _estimate_distance_from_lidar(self,
                                      bbox: List[float],
                                      current_pos: Tuple[float, float, float],
                                      yaw: float) -> Optional[float]:
        """
        使用LiDAR点云估计距离（从search_executor迁移）
        """
        try:
            lidar_points = self.api.get_lidar_points()
            if lidar_points is None:
                logger.debug("LiDAR点云获取失败：返回None（可能传感器未启用或超时）")
                return None
            if len(lidar_points) == 0:
                logger.debug("LiDAR点云为空：点数为0（可能传感器未启用或视野内无障碍物）")
                return None
            
            # 计算bbox中心在图像中的位置
            bbox_center_x = (bbox[0] + bbox[2]) / 2.0
            bbox_center_y = (bbox[1] + bbox[3]) / 2.0
            
            image_width = 640
            image_height = 480
            
            # 计算bbox中心相对于图像中心的偏移
            offset_x = (bbox_center_x - image_width / 2.0) / (image_width / 2.0)
            
            # 估算目标方向
            fov_horizontal = np.radians(90.0)
            angle_offset_horizontal = offset_x * (fov_horizontal / 2.0)
            target_yaw = yaw + angle_offset_horizontal
            
            # 点云处理
            current_pos_array = np.array(current_pos)
            relative_vectors = lidar_points - current_pos_array
            distances = np.linalg.norm(relative_vectors, axis=1)
            
            # 过滤有效距离
            valid_mask = (distances >= 2.0) & (distances <= 100.0)
            if np.sum(valid_mask) == 0:
                logger.debug(f"LiDAR点云中没有有效距离的点（2-100m范围内），总点数: {len(lidar_points)}")
                return None
            
            relative_vectors = relative_vectors[valid_mask]
            distances = distances[valid_mask]
            
            # 计算水平角度
            horizontal_vectors = relative_vectors[:, :2]
            horizontal_distances = np.linalg.norm(horizontal_vectors, axis=1)
            valid_horizontal = horizontal_distances > 0.1
            if np.sum(valid_horizontal) == 0:
                logger.debug("LiDAR点云中没有有效的水平向量（水平距离 > 0.1m）")
                return None
            
            horizontal_vectors = horizontal_vectors[valid_horizontal]
            distances = distances[valid_horizontal]
            
            # 计算角度差
            point_yaws = np.arctan2(horizontal_vectors[:, 1], horizontal_vectors[:, 0])
            angle_diffs = np.abs(np.arctan2(np.sin(point_yaws - target_yaw), np.cos(point_yaws - target_yaw)))
            
            # 🔥 优先级1优化：收紧角度阈值，避免采样到错误目标
            # 根据bbox大小动态调整角度阈值：bbox小（车远）用更宽角度，bbox大（车近）用更窄角度
            bbox_area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1)
            
            # 🔥 优化：进一步收紧角度阈值，避免采样到房子
            # bbox面积 < 500（车很远），用20度；bbox面积 >= 500（车较近），用12度
            if bbox_area < 500:
                angle_threshold = np.radians(20.0)  # 车很远，用较宽角度（但比之前更窄）
            else:
                angle_threshold = np.radians(12.0)  # 车较近，用更窄角度，避免采样到其他物体
            
            direction_mask = angle_diffs < angle_threshold
            if np.sum(direction_mask) == 0:
                logger.debug(f"LiDAR点云中没有在目标方向上的点（角度差 < {np.degrees(angle_threshold):.1f}°），将尝试其他方法（深度图、bbox面积）")
                logger.debug(f"  总点数: {len(lidar_points)}, 有效距离点数: {np.sum(valid_mask)}, 有效水平向量点数: {np.sum(valid_horizontal)}")
                logger.debug(f"  目标方向: {np.degrees(target_yaw):.1f}°, 角度阈值: {np.degrees(angle_threshold):.1f}°")
                logger.debug(f"  说明：LiDAR在远距离（>20m）时可能不够有效，这是正常的，系统会自动使用其他方法")
                return None
            
            # 🔥 关键修复：添加高度过滤，车子在地面（z接近0），房子更高
            # 过滤掉高度过高的点（可能是房子、树等）
            relative_vectors_filtered = relative_vectors[valid_horizontal][direction_mask]
            z_values = relative_vectors_filtered[:, 2]  # Z轴（NED坐标系，向下为正）
            
            # 🔥 修复：计算绝对高度（世界坐标中的z值）
            # 如果无人机在10m高度（current_pos[2] = -10），车子在地面（z=0），则点云中的z值应该是0
            # 所以绝对高度 = current_pos[2] + relative_z
            # 地面目标应该在-2m到2m之间（允许一定误差）
            absolute_z_values = current_pos[2] + z_values  # 绝对高度（NED坐标系）
            height_mask = (absolute_z_values >= -2.0) & (absolute_z_values <= 2.0)  # 地面目标应该在±2m范围内
            
            if np.sum(height_mask) == 0:
                logger.debug(f"LiDAR点云中没有在地面高度的点（绝对高度范围: -2m到2m），可能采样到了建筑物")
                # 如果没有地面点，放宽高度限制再试（允许-5m到5m）
                height_mask = (absolute_z_values >= -5.0) & (absolute_z_values <= 5.0)
                if np.sum(height_mask) == 0:
                    logger.debug("即使放宽高度限制（-5m到5m），仍没有有效点，可能采样到了建筑物")
                    # 如果还是没有，尝试不进行高度过滤，但优先选择距离更近的点
                    logger.warning("⚠️ 无法找到地面高度的点，将使用所有点但优先选择最近的点（可能包含建筑物）")
                    height_mask = np.ones(len(z_values), dtype=bool)  # 不过滤高度
            
            # 应用高度过滤
            target_distances = distances[direction_mask][height_mask]
            
            if len(target_distances) == 0:
                logger.debug("高度过滤后没有有效点")
                return None
            
            # 🔥 关键修复：优先选择距离更近的点（车子应该比房子近）
            # 如果距离差异很大，可能采样到了房子，优先选择较近的点
            if len(target_distances) > 1:
                distance_std = float(np.std(target_distances))
                distance_mean = float(np.mean(target_distances))
                
                # 🔥 优化：放宽阈值，允许更大的标准差和均值（从8.0/40.0放宽到15.0/80.0）
                # 原因：在较远距离（20-30m）时，点云可能稀疏，标准差会较大
                # 但即使LiDAR不可靠，也应该继续尝试其他方法（深度图、bbox面积），而不是直接返回None
                if distance_std > 15.0 or distance_mean > 80.0:
                    logger.warning(f"LiDAR距离估计标准差过大（{distance_std:.2f}m）或均值过大（{distance_mean:.2f}m），放弃使用LiDAR，将尝试其他方法（深度图、bbox面积）")
                    return None
                
                # 如果标准差较大，说明可能采样到了多个目标（车子和房子）
                # 优先选择距离更近的点（更可能是车子）
                if distance_std > distance_mean * 0.3:
                    logger.warning(f"LiDAR距离估计差异较大（标准差: {distance_std:.2f}m），可能采样到了多个目标，优先选择最近的点（更可能是车子）")
                    estimated_distance = float(np.min(target_distances))
                else:
                    # 标准差合理，使用中位数（抗噪）
                    estimated_distance = float(np.median(target_distances))
            else:
                estimated_distance = float(target_distances[0])
            
            return estimated_distance
            
        except Exception as e:
            logger.debug(f"LiDAR距离估计失败: {e}")
            return None
    
    def _estimate_distance_from_depth(self, bbox: List[float]) -> Optional[Tuple[float, bool]]:
        """
        使用深度图像估计距离（ROI采样 + 多帧融合）
        
        🔥 GPT建议：深度图获取期间使用lease保护 + z-hold守护循环
        
        Returns:
            (距离, 是否可靠) 或 None
        """
        # 🔥 关键修复：如果IOLoop已死锁，立即返回None，不尝试获取深度图
        if getattr(self.api, '_ioloop_deadlocked', False):
            logger.warning("⚠️ IOLoop已死锁，跳过深度图获取")
            return None
        
        # 🔥 GPT建议：深度图获取前获取lease并冻结Z值
        from modules.control.control_lease import acquire_lease, release_lease, freeze_z, renew_lease
        
        lease_acquired = acquire_lease("DepthCapture", ttl=5.0)  # 短TTL：5秒
        if not lease_acquired:
            logger.warning("  ⚠️ 无法获取控制租约，深度图获取可能不安全")
            return None
        
        # 获取当前高度（从cache，不要RPC现读）
        pose = self.api.get_cached_pose(max_age_s=1.0)
        if pose is None:
            logger.warning("  ⚠️ 无法获取当前高度，深度图获取可能不安全")
            release_lease("DepthCapture")
            return None
        
        current_z = pose[2]  # NED坐标系
        current_yaw = pose[3]  # 弧度
        freeze_z("DepthCapture", current_z)  # 冻结Z值
        
        # 🔥 GPT建议：启动z-hold守护循环（10~20Hz），持续发z-hold命令
        import threading
        z_hold_stop = threading.Event()
        z_hold_thread = None
        
        def z_hold_guard():
            """Z-hold守护循环：持续发z-hold命令，防止AirSim漂移"""
            period = 1.0 / 15.0  # 15Hz
            while not z_hold_stop.is_set():
                try:
                    # 续租（每0.2秒续一次，确保lease不过期）
                    renew_lease("DepthCapture", ttl=5.0)
                    
                    # 持续发z-hold命令
                    fut = self.api.move_by_velocity_z_with_yaw(
                        vx=0.0, vy=0.0, z_target=current_z, yaw=current_yaw,
                        duration=0.1, tag="DepthCapture_zhold", owner="DepthCapture"
                    )
                    if fut:
                        # 不等待完成，继续下一次循环
                        pass
                except Exception as e:
                    logger.debug(f"z-hold守护循环异常: {e}")
                
                z_hold_stop.wait(period)
        
        z_hold_thread = threading.Thread(target=z_hold_guard, daemon=True)
        z_hold_thread.start()
        logger.debug("  ✓ Z-hold守护循环已启动（15Hz）")
        
        # 总超时：12秒（防止卡死）
        total_timeout = 12.0
        start_time = time.time()
        
        try:
            depth_estimates = []
            num_frames = 3
        
            for frame_idx in range(num_frames):
                # 🔥 GPT建议：检查总超时
                if time.time() - start_time > total_timeout:
                    logger.warning(f"⚠️ 深度图获取总超时（{total_timeout}s），停止获取")
                    break
                
                try:
                    # 🔥 关键修复：在每次获取深度图前，检查IOLoop状态
                    if getattr(self.api, '_ioloop_deadlocked', False):
                        logger.warning(f"⚠️ IOLoop已死锁，停止深度图获取（第{frame_idx+1}帧）")
                        break
                    
                    # 🔥 GPT建议：每帧前续租一次（确保lease不过期）
                    renew_lease("DepthCapture", ttl=5.0)
                    
                    logger.debug(f"开始获取深度图（第{frame_idx+1}/{num_frames}帧）...")
                    # 🔥 关键修复：添加超时机制，防止get_front_depth卡死
                    depth_img = None
                    depth_error = None
                    
                    def get_depth_with_timeout():
                        nonlocal depth_img, depth_error
                        try:
                            depth_img = self.api.get_front_depth()
                        except ConnectionError as e:
                            # IOLoop死锁错误
                            depth_error = e
                        except Exception as e:
                            depth_error = e
                    
                    depth_thread = threading.Thread(target=get_depth_with_timeout, daemon=True)
                    depth_thread.start()
                    depth_thread.join(timeout=3.0)  # 3秒超时
                    
                    if depth_thread.is_alive():
                        logger.warning(f"⚠️ get_front_depth超时（3秒，第{frame_idx+1}帧），跳过此帧")
                        continue
                    
                    if depth_error:
                        error_str = str(depth_error)
                        if "IOLoop" in error_str or "死锁" in error_str:
                            # IOLoop死锁，标记并停止获取
                            self.api._ioloop_deadlocked = True
                            logger.warning(f"⚠️ 深度图获取时IOLoop死锁（第{frame_idx+1}帧），停止获取: {depth_error}")
                            break
                        else:
                            logger.debug(f"深度图获取异常（第{frame_idx+1}帧）: {depth_error}，跳过此帧")
                            continue
                    
                    logger.debug(f"深度图获取成功，shape: {depth_img.shape if depth_img is not None else None}")
                    if depth_img is None or depth_img.size == 0:
                        continue
                    
                    h, w = depth_img.shape
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    # ROI中心区域（中心30% × 30%）
                    center_x = (x1 + x2) / 2.0
                    center_y = (y1 + y2) / 2.0
                    width = x2 - x1
                    height = y2 - y1
                    
                    center_x1 = int(center_x - width * 0.15)
                    center_y1 = int(center_y - height * 0.15)
                    center_x2 = int(center_x + width * 0.15)
                    center_y2 = int(center_y + height * 0.15)
                    
                    center_x1, center_y1 = max(0, center_x1), max(0, center_y1)
                    center_x2, center_y2 = min(w, center_x2), min(h, center_y2)
                    
                    if center_x2 > center_x1 and center_y2 > center_y1:
                        depth_roi = depth_img[center_y1:center_y2, center_x1:center_x2]
                        valid_depths = depth_roi[(depth_roi > 0.1) & (depth_roi < 50.0)]
                        
                        if len(valid_depths) > 0:
                            # 检查是否所有值相同（无效值）
                            depth_unique = np.unique(valid_depths)
                            if len(depth_unique) == 1 and depth_unique[0] < 2.0:
                                continue
                            
                            frame_distance = float(np.median(valid_depths))
                            depth_estimates.append(frame_distance)
                    
                    if frame_idx < num_frames - 1:
                        time.sleep(0.1)
                        
                except Exception as e:
                    logger.debug(f"深度图像获取失败: {e}")
            
            if len(depth_estimates) == 0:
                return None
            
            # 多帧融合
            estimated_distance = float(np.median(depth_estimates))
            
            # 检查可靠性
            is_reliable = True
            if len(depth_estimates) > 1:
                depth_std = float(np.std(depth_estimates))
                if depth_std > 1.0:
                    is_reliable = False
            
            return (estimated_distance, is_reliable)
        
        finally:
            # 🔥 GPT建议：深度图获取后，停止z-hold守护循环并释放租约
            z_hold_stop.set()  # 停止z-hold守护循环
            if z_hold_thread:
                z_hold_thread.join(timeout=1.0)  # 等待守护循环结束
            
            release_lease("DepthCapture")
            logger.debug("  ✓ 深度图获取完成，租约已释放")
    
    def reset(self):
        """重置状态估计器"""
        self.current_state = None
        logger.debug("目标状态估计器已重置")
    
    def get_current_state(self) -> Optional[TargetState]:
        """获取当前状态"""
        return self.current_state
    
    def is_state_valid(self) -> bool:
        """检查当前状态是否有效"""
        return self.current_state is not None and self.current_state.is_valid

