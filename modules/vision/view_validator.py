"""
视角验证器（View Validator）

Step 3.2: C 阶段引入"视角是否满足任务"的判断

功能：
1. 检查目标是否在视野中心
2. 检查距离是否在合理范围（2-5m）
3. 检查角度是否适合任务
4. 如果不满足，返回微调建议
"""

import math
import numpy as np
from typing import Dict, Optional, Tuple, List
from utils.logger import get_logger

logger = get_logger()


class ViewValidator:
    """
    视角验证器
    
    用于验证当前视角是否适合执行 C 阶段任务（inspect/take_photo/check_occupancy）
    """
    
    def __init__(self,
                 center_tolerance: float = 0.3,  # 目标中心距离图像中心的容忍度（归一化，0-1）
                 min_distance: float = 2.0,      # 最小距离（米）
                 max_distance: float = 5.0,      # 最大距离（米）
                 ideal_distance: float = 3.5,     # 理想距离（米）
                 min_bbox_area_ratio: float = 0.02,  # 最小 bbox 面积比例（占图像面积）
                 max_bbox_area_ratio: float = 0.3):   # 最大 bbox 面积比例
        """
        初始化视角验证器
        
        Args:
            center_tolerance: 目标中心距离图像中心的容忍度（归一化）
            min_distance: 最小距离（米）
            max_distance: 最大距离（米）
            ideal_distance: 理想距离（米）
            min_bbox_area_ratio: 最小 bbox 面积比例
            max_bbox_area_ratio: 最大 bbox 面积比例
        """
        self.center_tolerance = center_tolerance
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.ideal_distance = ideal_distance
        self.min_bbox_area_ratio = min_bbox_area_ratio
        self.max_bbox_area_ratio = max_bbox_area_ratio
    
    def validate_view(self,
                     detection_result: Dict,
                     current_position: Tuple[float, float, float],
                     target_position: Tuple[float, float, float],
                     image_size: Tuple[int, int] = (640, 480)) -> Dict:
        """
        验证当前视角是否适合执行任务
        
        Args:
            detection_result: 检测结果（包含 bbox, center, confidence 等）
            current_position: 当前无人机位置 (x, y, z)
            target_position: 目标位置 (x, y, z)
            image_size: 图像尺寸 (width, height)
        
        Returns:
            验证结果字典：
            {
                "is_valid": bool,           # 是否满足条件
                "distance": float,          # 当前距离（米）
                "distance_score": float,    # 距离得分（0-1）
                "center_score": float,      # 中心得分（0-1）
                "size_score": float,        # 大小得分（0-1）
                "overall_score": float,     # 总体得分（0-1）
                "adjustments": List[str],   # 需要调整的方向
                "adjustment_hints": Dict    # 微调建议
            }
        """
        if not detection_result:
            return {
                "is_valid": False,
                "distance": None,
                "distance_score": 0.0,
                "center_score": 0.0,
                "size_score": 0.0,
                "overall_score": 0.0,
                "adjustments": ["no_detection"],
                "adjustment_hints": {"action": "retry_detection"}
            }
        
        # 1. 计算距离
        distance = math.sqrt(
            (current_position[0] - target_position[0])**2 +
            (current_position[1] - target_position[1])**2 +
            (current_position[2] - target_position[2])**2
        )
        
        # 距离得分（越接近理想距离得分越高）
        if distance < self.min_distance:
            distance_score = 0.0
        elif distance > self.max_distance:
            distance_score = 0.0
        else:
            # 在范围内，越接近理想距离得分越高
            dist_diff = abs(distance - self.ideal_distance)
            max_diff = max(self.ideal_distance - self.min_distance, 
                          self.max_distance - self.ideal_distance)
            distance_score = max(0.0, 1.0 - (dist_diff / max_diff))
        
        # 2. 检查目标是否在图像中心
        bbox = detection_result.get('bbox', [])
        if len(bbox) >= 4:
            # bbox 格式: [x1, y1, x2, y2]
            center_x = (bbox[0] + bbox[2]) / 2.0
            center_y = (bbox[1] + bbox[3]) / 2.0
        else:
            center = detection_result.get('center', (image_size[0]//2, image_size[1]//2))
            center_x, center_y = center
        
        image_center_x = image_size[0] / 2.0
        image_center_y = image_size[1] / 2.0
        
        # 计算归一化距离
        dist_to_center_x = abs(center_x - image_center_x) / image_size[0]
        dist_to_center_y = abs(center_y - image_center_y) / image_size[1]
        dist_to_center = math.sqrt(dist_to_center_x**2 + dist_to_center_y**2)
        
        # 中心得分（距离中心越近得分越高）
        center_score = max(0.0, 1.0 - (dist_to_center / self.center_tolerance))
        
        # 3. 检查 bbox 大小
        if len(bbox) >= 4:
            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            bbox_area = bbox_width * bbox_height
            image_area = image_size[0] * image_size[1]
            bbox_area_ratio = bbox_area / image_area if image_area > 0 else 0.0
        else:
            area = detection_result.get('area', 0)
            image_area = image_size[0] * image_size[1]
            bbox_area_ratio = area / image_area if image_area > 0 else 0.0
        
        # 大小得分（在合理范围内得分高）
        if bbox_area_ratio < self.min_bbox_area_ratio:
            size_score = bbox_area_ratio / self.min_bbox_area_ratio
        elif bbox_area_ratio > self.max_bbox_area_ratio:
            size_score = max(0.0, 1.0 - (bbox_area_ratio - self.max_bbox_area_ratio) / (1.0 - self.max_bbox_area_ratio))
        else:
            size_score = 1.0
        
        # 4. 综合得分
        overall_score = (
            distance_score * 0.4 +
            center_score * 0.3 +
            size_score * 0.3
        )
        
        # 5. 判断是否满足条件
        is_valid = (
            distance_score > 0.5 and
            center_score > 0.5 and
            size_score > 0.5 and
            overall_score > 0.6
        )
        
        # 6. 生成调整建议
        adjustments = []
        adjustment_hints = {}
        
        if distance < self.min_distance:
            adjustments.append("too_close")
            adjustment_hints["move_back"] = self.ideal_distance - distance
        elif distance > self.max_distance:
            adjustments.append("too_far")
            adjustment_hints["move_forward"] = distance - self.ideal_distance
        
        if dist_to_center_x > self.center_tolerance * 0.5:
            if center_x < image_center_x:
                adjustments.append("move_right")
                adjustment_hints["move_right"] = dist_to_center_x * image_size[0] * 0.001  # 粗略转换
            else:
                adjustments.append("move_left")
                adjustment_hints["move_left"] = dist_to_center_x * image_size[0] * 0.001
        
        if dist_to_center_y > self.center_tolerance * 0.5:
            if center_y < image_center_y:
                adjustments.append("move_down")
                adjustment_hints["move_down"] = dist_to_center_y * image_size[1] * 0.001
            else:
                adjustments.append("move_up")
                adjustment_hints["move_up"] = dist_to_center_y * image_size[1] * 0.001
        
        if bbox_area_ratio < self.min_bbox_area_ratio:
            adjustments.append("too_small")
            adjustment_hints["move_closer"] = True
        elif bbox_area_ratio > self.max_bbox_area_ratio:
            adjustments.append("too_large")
            adjustment_hints["move_away"] = True
        
        return {
            "is_valid": is_valid,
            "distance": distance,
            "distance_score": distance_score,
            "center_score": center_score,
            "size_score": size_score,
            "overall_score": overall_score,
            "adjustments": adjustments,
            "adjustment_hints": adjustment_hints
        }
    
    def get_micro_adjustment(self,
                            validation_result: Dict,
                            current_position: Tuple[float, float, float],
                            target_position: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
        """
        根据验证结果生成微调位置
        
        Args:
            validation_result: validate_view 的返回结果
            current_position: 当前位置
            target_position: 目标位置
        
        Returns:
            微调后的目标位置，如果不需要调整则返回 None
        """
        if validation_result["is_valid"]:
            return None
        
        hints = validation_result.get("adjustment_hints", {})
        adjustments = validation_result.get("adjustments", [])
        
        if not adjustments:
            return None
        
        # 计算目标方向向量
        dx = target_position[0] - current_position[0]
        dy = target_position[1] - current_position[1]
        dz = target_position[2] - current_position[2]
        dist = math.sqrt(dx**2 + dy**2 + dz**2)
        
        if dist < 0.1:
            return None
        
        # 归一化方向向量
        dx_norm = dx / dist
        dy_norm = dy / dist
        dz_norm = dz / dist
        
        # 根据调整建议计算新位置
        new_x, new_y, new_z = current_position
        
        # 距离调整
        if "move_forward" in hints:
            move_dist = min(hints["move_forward"], 1.0)  # 限制最大调整距离
            new_x += dx_norm * move_dist
            new_y += dy_norm * move_dist
            new_z += dz_norm * move_dist
        elif "move_back" in hints:
            move_dist = min(hints["move_back"], 1.0)
            new_x -= dx_norm * move_dist
            new_y -= dy_norm * move_dist
            new_z -= dz_norm * move_dist
        
        # 左右调整（简化：垂直于视线方向）
        if "move_left" in hints:
            # 简化：向左移动（垂直于视线方向）
            perp_x = -dy_norm
            perp_y = dx_norm
            move_dist = min(hints.get("move_left", 0.5), 0.5)
            new_x += perp_x * move_dist
            new_y += perp_y * move_dist
        elif "move_right" in hints:
            perp_x = -dy_norm
            perp_y = dx_norm
            move_dist = min(hints.get("move_right", 0.5), 0.5)
            new_x -= perp_x * move_dist
            new_y -= perp_y * move_dist
        
        # 高度调整
        if "move_up" in hints:
            new_z -= min(hints.get("move_up", 0.3), 0.3)
        elif "move_down" in hints:
            new_z += min(hints.get("move_down", 0.3), 0.3)
        
        return (new_x, new_y, new_z)

