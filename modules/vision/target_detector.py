"""
视觉目标检测器
使用YOLOv8n进行目标检测，支持语义目标匹配
"""

import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
from utils.logger import get_logger

logger = get_logger()

# 尝试导入ultralytics，如果没有则使用模拟模式
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    logger.warning("ultralytics未安装，将使用模拟检测模式。安装: pip install ultralytics")


class VisionTargetDetector:
    """
    视觉目标检测器
    
    功能：
    1. 使用YOLOv8n进行目标检测
    2. 根据语义目标（类别、颜色、属性）过滤检测结果
    3. 计算目标在图像中的位置和置信度
    """
    
    # 能力标志位：不支持文本提示（YOLOv8是closed-set）
    supports_text_prompts = False
    
    # COCO类别映射（YOLOv8n预训练模型使用COCO数据集）
    COCO_CLASSES = {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
        5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
        10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
        14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
        20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
        25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
        30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
        35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket',
        39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife',
        44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich',
        49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza',
        54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant',
        59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop',
        64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
        69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
        74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
        79: 'toothbrush'
    }
    
    # 语义目标到COCO类别的映射
    SEMANTIC_TO_COCO = {
        # 车辆类
        'car': ['car', 'truck', 'bus', 'motorcycle'],
        'vehicle': ['car', 'truck', 'bus', 'motorcycle', 'bicycle'],
        'truck': ['truck'],
        'bus': ['bus'],
        'motorcycle': ['motorcycle'],
        'bicycle': ['bicycle'],
        
        # 人物类
        'person': ['person'],
        'people': ['person'],
        
        # 交通设施
        'traffic_light': ['traffic light'],
        'stop_sign': ['stop sign'],
        'parking_meter': ['parking meter'],
        'fire_hydrant': ['fire hydrant'],
        'lamp': ['traffic light'],  # 近似映射
        'light': ['traffic light'],
        
        # 家具类（Blocks场景常见）
        'bench': ['bench'],
        'chair': ['chair'],
        'couch': ['couch'],
        'sofa': ['couch'],  # 沙发
        'bed': ['bed'],
        'table': ['dining table'],
        'dining_table': ['dining table'],
        'desk': ['dining table'],  # 近似映射
        
        # 植物
        'plant': ['potted plant'],
        'potted_plant': ['potted plant'],
        'flower': ['potted plant'],  # 近似映射
        
        # 电子设备（Blocks场景可能有）
        'tv': ['tv'],
        'television': ['tv'],
        'laptop': ['laptop'],
        'computer': ['laptop'],  # 近似映射
        'monitor': ['tv'],  # 近似映射
        'mouse': ['mouse'],
        'keyboard': ['keyboard'],
        'remote': ['remote'],
        'cell_phone': ['cell phone'],
        'phone': ['cell phone'],
        'microwave': ['microwave'],
        'oven': ['oven'],
        'toaster': ['toaster'],
        'sink': ['sink'],
        'refrigerator': ['refrigerator'],
        'fridge': ['refrigerator'],
        
        # 日用品（Blocks场景可能有）
        'bottle': ['bottle'],
        'cup': ['cup'],
        'bowl': ['bowl'],
        'wine_glass': ['wine glass'],
        'glass': ['wine glass'],  # 近似映射
        'fork': ['fork'],
        'knife': ['knife'],
        'spoon': ['spoon'],
        'book': ['book'],
        'clock': ['clock'],
        'vase': ['vase'],
        'scissors': ['scissors'],
        'toothbrush': ['toothbrush'],
        'hair_drier': ['hair drier'],
        'hair_dryer': ['hair drier'],
        
        # 运动用品
        'ball': ['sports ball'],
        'sports_ball': ['sports ball'],
        'orange_ball': ['sports ball'],
        'red_ball': ['sports ball'],
        'blue_ball': ['sports ball'],
        'frisbee': ['frisbee'],
        'kite': ['kite'],
        'skateboard': ['skateboard'],
        'surfboard': ['surfboard'],
        'tennis_racket': ['tennis racket'],
        'baseball_bat': ['baseball bat'],
        'baseball_glove': ['baseball glove'],
        
        # 其他
        'backpack': ['backpack'],
        'umbrella': ['umbrella'],
        'handbag': ['handbag'],
        'suitcase': ['suitcase'],
        'teddy_bear': ['teddy bear'],
        'toilet': ['toilet'],
    }
    
    def __init__(self, model_path: Optional[str] = None, confidence_threshold: float = 0.25):
        """
        初始化目标检测器
        
        Args:
            model_path: YOLO模型路径（None则使用预训练yolov8n.pt）
                      支持 "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"
            confidence_threshold: 置信度阈值
        """
        self.confidence_threshold = confidence_threshold
        self.model = None
        
        if HAS_YOLO:
            try:
                if model_path:
                    self.model = YOLO(model_path)
                    model_name = model_path
                else:
                    # 使用预训练的YOLOv8n（会自动下载）
                    self.model = YOLO('yolov8n.pt')
                    model_name = 'yolov8n.pt'
                logger.info(f"✓ YOLO模型加载成功: {model_name}")
            except Exception as e:
                logger.error(f"YOLO模型加载失败: {e}，将使用模拟模式")
                self.model = None
        else:
            logger.warning("ultralytics未安装，使用模拟检测模式")
    
    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        检测图像中的目标
        
        Args:
            image: RGB图像 (H, W, 3)
        
        Returns:
            检测结果列表，每个结果包含：
            {
                'class_id': int,
                'class_name': str,
                'confidence': float,
                'bbox': [x1, y1, x2, y2],  # 边界框
                'center': [cx, cy],  # 中心点
                'area': float  # 面积
            }
        """
        if image is None or image.size == 0:
            return []
        
        # 如果是模拟模式
        if self.model is None:
            return self._mock_detect(image)
        
        try:
            h, w = image.shape[:2]
            image_area = h * w
            
            # YOLO检测（使用更严格的NMS）
            results = self.model(image, conf=self.confidence_threshold, iou=0.45, verbose=False)
            
            detections = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # 计算中心点和面积
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    area = (x2 - x1) * (y2 - y1)
                    
                    # 🔥 过滤异常大小的检测框（可能是误检）
                    area_ratio = area / image_area
                    if area_ratio > 0.8:  # 面积超过图像80%，很可能是误检
                        logger.debug(f"过滤过大检测框: {self.COCO_CLASSES.get(class_id, 'unknown')} (面积占比{area_ratio:.2%})")
                        continue
                    if area < 100:  # 面积太小（小于100像素），可能是噪声
                        logger.debug(f"过滤过小检测框: {self.COCO_CLASSES.get(class_id, 'unknown')} (面积{area:.0f}px²)")
                        continue
                    
                    class_name = self.COCO_CLASSES.get(class_id, f'class_{class_id}')
                    
                    detections.append({
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2],
                        'center': [cx, cy],
                        'area': area
                    })
            
            # 🔥 后处理：合并重叠的同类检测框（NMS）
            detections = self._merge_overlapping_detections(detections, iou_threshold=0.5)
            
            return detections
        
        except Exception as e:
            logger.error(f"目标检测失败: {e}")
            return []

    def fuse_detections(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        多帧/多视角检测结果融合：同类别、IOU>阈值的框做平均，置信度取平均。
        """
        if not detections:
            return []

        fused: List[Dict] = []
        used = [False] * len(detections)

        for i, det in enumerate(detections):
            if used[i]:
                continue
            group = [det]
            used[i] = True
            for j in range(i + 1, len(detections)):
                if used[j]:
                    continue
                if det["class_name"] != detections[j]["class_name"]:
                    continue
                iou = self._calculate_iou(det["bbox"], detections[j]["bbox"])
                if iou >= iou_threshold:
                    group.append(detections[j])
                    used[j] = True
            # 融合
            if len(group) == 1:
                fused.append(group[0])
                continue
            avg_conf = float(np.mean([g["confidence"] for g in group]))
            avg_bbox = np.mean([g["bbox"] for g in group], axis=0).tolist()
            avg_center = np.mean([g["center"] for g in group], axis=0).tolist()
            avg_area = float(np.mean([g["area"] for g in group]))
            
            # 🔥 修复：保留view字段（如果有多个视角，选择最常见的）
            view_counts = {}
            for g in group:
                view = g.get("view")
                if view:
                    view_counts[view] = view_counts.get(view, 0) + 1
            # 选择最常见的视角，如果没有则使用第一个检测的视角
            best_view = max(view_counts.items(), key=lambda x: x[1])[0] if view_counts else group[0].get("view")
            
            fused_det = {
                "class_id": group[0]["class_id"],
                "class_name": group[0]["class_name"],
                "confidence": avg_conf,
                "bbox": [int(b) for b in avg_bbox],
                "center": avg_center,
                "area": avg_area,
            }
            # 保留view字段（如果存在）
            if best_view:
                fused_det["view"] = best_view
            # 保留其他可能存在的字段（如image_shape）
            for key in ["image_shape", "quality_score"]:
                if key in group[0]:
                    fused_det[key] = group[0][key]
            
            fused.append(fused_det)

        return fused
    
    def filter_by_semantic_target(self, 
                                  detections: List[Dict],
                                  semantic_target: str,
                                  color_filter: Optional[str] = None) -> List[Dict]:
        """
        根据语义目标过滤检测结果
        
        Args:
            detections: 检测结果列表
            semantic_target: 语义目标（如 "red_car", "person", "traffic_light"）
            color_filter: 颜色过滤（如 "red", "blue"），如果为None则不进行颜色过滤
        
        Returns:
            过滤后的检测结果
        """
        if not detections:
            return []
        
        # 解析语义目标（支持完整指令和简单语义目标）
        semantic_target_lower = semantic_target.lower().strip()
        
        # 🔥 如果输入是完整指令（包含空格），尝试提取关键词
        if ' ' in semantic_target_lower:
            # 提取COCO类别关键词
            coco_keywords = ['car', 'truck', 'bus', 'person', 'bench', 'chair', 'traffic light', 
                           'potted plant', 'umbrella', 'sports ball', 'bottle', 'cup', 'tv', 'laptop']
            for keyword in coco_keywords:
                if keyword in semantic_target_lower:
                    semantic_target_lower = keyword.replace(' ', '_')
                    logger.debug(f"从完整指令中提取语义目标: '{semantic_target}' → '{semantic_target_lower}'")
                    break
        
        # 解析语义目标（支持下划线分隔，如 "red_car"）
        target_parts = semantic_target_lower.split('_')
        target_class = target_parts[-1]  # 最后一个词通常是类别
        
        # 🔥 调试：打印解析过程
        logger.debug(f"语义目标解析: '{semantic_target}' → target_class='{target_class}'")
        
        # 查找匹配的COCO类别
        matching_classes = []
        for key, classes in self.SEMANTIC_TO_COCO.items():
            if target_class in key or key in target_class:
                matching_classes.extend(classes)
                logger.debug(f"找到映射: '{key}' → {classes}")
        
        # 如果没有找到映射，尝试直接匹配
        if not matching_classes:
            matching_classes = [target_class]
            logger.debug(f"未找到映射，使用直接匹配: {matching_classes}")
        
        logger.debug(f"最终匹配类别列表: {matching_classes}")
        
        # 过滤检测结果
        filtered = []
        for det in detections:
            class_name = det['class_name']
            if class_name in matching_classes:
                # 如果指定了颜色过滤，进行颜色检查（简化版）
                if color_filter:
                    # 这里可以添加颜色检测逻辑
                    # 目前先跳过颜色过滤，因为需要额外的颜色检测
                    pass
                filtered.append(det)
        
        return filtered
    
    def find_best_target(self, 
                        detections: List[Dict],
                        image_center: Optional[Tuple[int, int]] = None) -> Optional[Dict]:
        """
        从检测结果中选择最佳目标
        
        策略：
        1. 优先选择置信度高的
        2. 优先选择靠近图像中心的
        3. 优先选择面积适中的（不太小也不太大）
        
        Args:
            detections: 检测结果列表
            image_center: 图像中心点 (cx, cy)，如果为None则使用图像中心
        
        Returns:
            最佳目标，如果没有则返回None
        """
        if not detections:
            return None
        
        if image_center is None:
            # 假设使用第一个检测结果的图像尺寸
            if detections:
                bbox = detections[0]['bbox']
                image_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            else:
                image_center = (320, 240)  # 默认值
        
        # 计算每个目标的得分
        scores = []
        for det in detections:
            # 置信度得分（0-1）
            conf_score = det['confidence']
            
            # 中心距离得分（距离中心越近得分越高）
            cx, cy = det['center']
            dist_to_center = np.sqrt((cx - image_center[0])**2 + (cy - image_center[1])**2)
            max_dist = np.sqrt(image_center[0]**2 + image_center[1]**2)
            center_score = 1.0 - (dist_to_center / max_dist) if max_dist > 0 else 0.5
            
            # 面积得分（适中的面积得分高）
            area = det['area']
            # 假设理想面积是图像的5-20%
            ideal_area_min = 1000  # 像素
            ideal_area_max = 50000  # 像素
            if ideal_area_min <= area <= ideal_area_max:
                area_score = 1.0
            elif area < ideal_area_min:
                area_score = area / ideal_area_min
            else:
                area_score = max(0.0, 1.0 - (area - ideal_area_max) / ideal_area_max)
            
            # 综合得分
            total_score = conf_score * 0.5 + center_score * 0.3 + area_score * 0.2
            scores.append(total_score)
        
        # 选择得分最高的
        best_idx = np.argmax(scores)
        return detections[best_idx]
    
    def _merge_overlapping_detections(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        合并重叠的同类检测框（NMS后处理）
        
        Args:
            detections: 检测结果列表
            iou_threshold: IoU阈值，超过此值则合并
        
        Returns:
            合并后的检测结果
        """
        if not detections:
            return []
        
        # 按类别分组
        by_class = {}
        for det in detections:
            class_name = det['class_name']
            if class_name not in by_class:
                by_class[class_name] = []
            by_class[class_name].append(det)
        
        merged = []
        
        for class_name, class_detections in by_class.items():
            if len(class_detections) == 1:
                merged.append(class_detections[0])
                continue
            
            # 按置信度排序
            sorted_dets = sorted(class_detections, key=lambda x: x['confidence'], reverse=True)
            
            # 贪心合并：保留高置信度的，合并与它重叠的低置信度检测
            kept = []
            for det in sorted_dets:
                should_keep = True
                bbox1 = det['bbox']
                
                for kept_det in kept:
                    bbox2 = kept_det['bbox']
                    iou = self._calculate_iou(bbox1, bbox2)
                    
                    if iou > iou_threshold:
                        # 重叠度高，合并（保留置信度更高的，更新边界框）
                        if det['confidence'] > kept_det['confidence']:
                            # 用当前检测替换已保留的检测
                            kept.remove(kept_det)
                            kept.append(det)
                        should_keep = False
                        break
                
                if should_keep:
                    kept.append(det)
            
            merged.extend(kept)
        
        return merged
    
    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """
        计算两个边界框的IoU（交并比）
        
        Args:
            bbox1: [x1, y1, x2, y2]
            bbox2: [x1, y1, x2, y2]
        
        Returns:
            IoU值 (0-1)
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # 计算交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 计算并集
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _mock_detect(self, image: np.ndarray) -> List[Dict]:
        """
        模拟检测（用于测试，不依赖YOLO）
        
        Args:
            image: RGB图像
        
        Returns:
            模拟的检测结果
        """
        h, w = image.shape[:2]
        
        # 模拟检测结果（在图像中心附近生成一个假目标）
        mock_detections = [
            {
                'class_id': 2,  # car
                'class_name': 'car',
                'confidence': 0.8,
                'bbox': [w//2 - 50, h//2 - 30, w//2 + 50, h//2 + 30],
                'center': [w//2, h//2],
                'area': 100 * 60
            }
        ]
        
        logger.debug("使用模拟检测模式")
        return mock_detections

