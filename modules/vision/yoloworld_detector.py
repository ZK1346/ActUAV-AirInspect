"""
YOLO-World检测器（基于Ultralytics）
"""
import threading
from typing import Dict, List, Optional

import numpy as np

from utils.logger import get_logger

logger = get_logger()

try:
    from ultralytics import YOLOWorld
    HAS_YOLO_WORLD = True
except ImportError:
    HAS_YOLO_WORLD = False
    logger.warning("ultralytics未安装或版本不支持YOLOWorld，安装: pip install ultralytics>=8.3.0")


class YOLOWorldDetector:
    """
    YOLO-World检测器（接口与VisionTargetDetector兼容）
    
    关键特性：
    - 使用Ultralytics YOLOWorld（yolov8s-worldv2.pt）
    - 支持自定义文本列表（custom_texts）
    - Prompt缓存（相同文本不重复set_classes）
    - 规范化prompt列表（避免顺序导致的标签错位）
    """
    
    # 能力标志位：明确支持文本提示
    supports_text_prompts = True
    
    def __init__(self, model_size: str = "s", device: str = "cuda", 
                 confidence_threshold: float = 0.1,  # 🔥 优化：从0.25降低到0.1（根据测试结果）
                 iou_threshold: float = 0.45):
        """
        初始化YOLO-World检测器
        
        Args:
            model_size: "s" | "m" | "l"（默认"s"）
            device: "cuda" | "cpu"
            confidence_threshold: 置信度阈值
            iou_threshold: NMS IoU 阈值（小目标可调高 IoU 或配合 conf 做实验）
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.model = None
        
        # Prompt缓存：避免重复set_classes
        self._cached_texts_hash = None
        self._cached_texts = None
        self._lock = threading.Lock()  # 多线程保护
        
        if HAS_YOLO_WORLD:
            try:
                # 使用Ultralytics推荐的模型
                model_name = f"yolov8{model_size}-worldv2.pt"
                
                # 🔥 优先使用本地模型文件（避免网络下载卡住）
                import os
                from pathlib import Path
                
                # 检查项目根目录是否有模型文件
                project_root = Path(__file__).parent.parent.parent
                local_model_path = project_root / model_name
                
                if local_model_path.exists():
                    logger.info(f"使用本地模型文件: {local_model_path}")
                    self.model = YOLOWorld(str(local_model_path))
                else:
                    # 如果本地没有，尝试使用ultralytics的自动下载（可能很慢）
                    logger.info(f"本地模型文件不存在 ({local_model_path})，尝试从网络下载（可能较慢）...")
                    logger.info(f"提示：可以将模型文件放到项目根目录: {model_name}")
                    self.model = YOLOWorld(model_name)
                
                # 确保模型在正确的设备上（修复设备不匹配问题）
                if device != "cpu" and hasattr(self.model, 'model') and hasattr(self.model.model, 'to'):
                    try:
                        self.model.model.to(device)
                    except Exception as e:
                        logger.warning(f"模型移动到{device}失败，使用CPU: {e}")
                        device = "cpu"
                        self.device = "cpu"
                
                logger.info(f"✓ YOLO-World模型加载成功: {model_name}, device={device}")
            except Exception as e:
                logger.error(f"YOLO-World模型加载失败: {e}")
                self.model = None
        else:
            logger.warning("ultralytics未安装，使用模拟模式")
    
    def canonicalize_prompts(self, texts: Optional[List[str]]) -> Optional[List[str]]:
        """
        规范化prompt列表（避免顺序导致的标签错位）
        
        规则：
        - 小写、strip、去重
        - 排序固定（确保class_id映射稳定）
        - None 和 [] 都转为 None（表示使用默认COCO）
        
        Args:
            texts: 原始文本列表
        
        Returns:
            规范化后的文本列表，或None（表示使用默认COCO）
        """
        if texts is None or len(texts) == 0:
            return None
        
        # 规范化：小写、strip、去重
        canonical = []
        seen = set()
        for text in texts:
            if text is None:
                continue
            text_clean = text.strip().lower()
            if text_clean and text_clean not in seen:
                canonical.append(text_clean)
                seen.add(text_clean)
        
        if len(canonical) == 0:
            return None
        
        # 排序固定（确保class_id映射稳定）
        canonical.sort()
        return canonical
    
    def detect(
        self,
        image: np.ndarray,
        custom_texts: Optional[List[str]] = None,
        task: str = "inspect",
        conf_threshold: Optional[float] = None,
        min_area_ratio: Optional[float] = None,
    ) -> List[Dict]:
        """
        检测接口（兼容VisionTargetDetector）
        
        Args:
            image: RGB图像 (H, W, 3)
            custom_texts: 自定义文本列表（如["blue sign", "directional sign"]）
                        如果为None或[]，使用默认COCO 80类离线词表
            task: "inspect" | "search" | "coarse" — 控制默认最小面积比（min_area_ratio 未指定时）
            conf_threshold: 覆盖实例默认置信度阈值（如 Anchor 查询用 0.15 提高召回）
            min_area_ratio: 覆盖 task 对应的最小归一化面积过滤下限（更小则保留更远/更小的框）
        
        Returns:
            List[Dict]: [
                {
                    'class_id': int,
                    'class_name': str,
                    'confidence': float,
                    'bbox': [x1, y1, x2, y2],
                    'center': [cx, cy],
                    'area': float,
                    'area_ratio': float,
                }
            ]
        """
        if image is None or image.size == 0:
            return []
        
        if self.model is None:
            return []
        
        # 语义本体映射：将 LLM/任务概念展开为 YOLO-World 更友好的短语列表
        if custom_texts:
            try:
                from modules.vision.concept_aligner import get_concept_aligner

                aligner = get_concept_aligner()
                merged: List[str] = []
                seen_q: set[str] = set()
                for t in custom_texts:
                    if t is None:
                        continue
                    for phrase in aligner.expand(str(t)):
                        pl = phrase.strip().lower()
                        if pl and pl not in seen_q:
                            seen_q.add(pl)
                            merged.append(pl)
                if merged:
                    custom_texts = merged
            except Exception as e:
                logger.debug(f"[ConceptAligner] 展开 custom_texts 失败，使用原词表: {e}")

        # 规范化prompt列表
        canonical_texts = self.canonicalize_prompts(custom_texts)
        conf_use = float(self.confidence_threshold if conf_threshold is None else conf_threshold)
        
        try:
            with self._lock:  # 多线程保护
                # Prompt缓存：只有当文本列表变化时才调用set_classes
                texts_hash = self._hash_texts(canonical_texts)
                current_hash = self._cached_texts_hash
                if texts_hash != current_hash:
                    if canonical_texts is not None:
                        # 设置自定义类别
                        try:
                            self.model.set_classes(canonical_texts)
                            logger.debug(f"[yoloworld] set_classes: {canonical_texts}")
                            
                            # 确保模型在正确的设备上（修复设备不匹配问题）
                            # 注意：set_classes内部可能会创建新的tensor，需要确保它们在正确的设备上
                            if hasattr(self.model, 'model'):
                                # 确保整个模型在正确的设备上
                                if hasattr(self.model.model, 'to'):
                                    self.model.model.to(self.device)
                                # 确保predictor也在正确的设备上（关键：predictor的设备必须匹配）
                                if hasattr(self.model, 'predictor') and self.model.predictor is not None:
                                    if hasattr(self.model.predictor, 'model') and hasattr(self.model.predictor.model, 'to'):
                                        self.model.predictor.model.to(self.device)
                                    # 确保predictor内部的设备设置正确
                                    if hasattr(self.model.predictor, 'device'):
                                        self.model.predictor.device = self.device
                        except Exception as e:
                            logger.error(f"[yoloworld] set_classes失败: {e}")
                            # 如果set_classes失败，仍然更新hash（避免重复尝试）
                            # 但记录错误，让调用方知道有问题
                            # 注意：这可能导致后续检测使用错误的类别，但至少不会卡住
                            logger.warning(f"[yoloworld] set_classes失败但继续执行，hash已更新")
                    # 如果canonical_texts是None，使用默认COCO（不需要set_classes）
                    
                    self._cached_texts_hash = texts_hash
                    self._cached_texts = canonical_texts

                # 检测（显式传 device 与置信度，支持按查询动态降阈）
                results = self.model.predict(
                    image,
                    conf=conf_use,
                    iou=self.iou_threshold,
                    device=self.device,
                    verbose=False,
                )
            
            detections = []
            raw_boxes_count = 0  # 🔥 P0-2验证：记录原始检测框数量
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                raw_boxes_count = len(boxes)  # 🔥 P0-2验证：记录原始检测框数量
                h, w = image.shape[:2]
                image_area = h * w
                
                # 获取类别名称映射（优先使用results[0].names）
                names_dict = results[0].names if hasattr(results[0], 'names') else {}
                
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
                    
                    # 🔥 P0-2修复：过滤异常大小的检测框（使用相对阈值，更稳定）
                    area_ratio = area / image_area
                    if area_ratio > 0.8:
                        continue
                    if min_area_ratio is not None:
                        mar = float(min_area_ratio)
                        # 明确支持“零面积过滤”：外部传 0.0 时底层不得再做任何面积下限拦截
                        if mar > 0.0 and area_ratio < mar:
                            continue
                    elif task == "coarse" or task == "search":
                        if area_ratio < 0.0001:
                            continue
                    else:
                        if area_ratio < 0.0003:
                            continue
                    
                    # 获取类别名称
                    class_name = self._get_class_name(
                        names_dict, class_id, canonical_texts
                    )
                    
                    detections.append({
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2],
                        'center': [cx, cy],
                        'area': area,
                        'area_ratio': float(area_ratio),
                    })
            
            queries_log = list(canonical_texts) if canonical_texts else custom_texts
            max_ar = max((d.get("area_ratio", 0.0) for d in detections), default=0.0)
            ar_floor = min_area_ratio
            if ar_floor is None:
                if task == "coarse" or task == "search":
                    ar_floor = 0.0001
                else:
                    ar_floor = 0.0003
            else:
                ar_floor = max(0.0, float(ar_floor))
            logger.debug(
                "[Vision] 针对词表 %s 原始框=%s 通过面积过滤=%s (conf≥%.3f, min_area_ratio≥%.5f)；"
                "最大归一化面积=%.5f",
                queries_log,
                raw_boxes_count,
                len(detections),
                conf_use,
                float(ar_floor),
                max_ar,
            )
            if raw_boxes_count > 0 and len(detections) == 0:
                logger.warning(
                    "[Vision] 词表 %s：模型检出 %s 个框，但全部被面积阈值过滤 (min_area_ratio≥%.5f)。",
                    queries_log,
                    raw_boxes_count,
                    float(ar_floor),
                )
            elif raw_boxes_count == 0:
                logger.info(
                    "[Vision] 词表 %s：未检出任何框 (conf≥%.3f)。",
                    queries_log,
                    conf_use,
                )
            
            return detections
        
        except Exception as e:
            logger.error(f"YOLO-World检测失败: {e}")
            return []
    
    def _get_class_name(self, names_dict: Dict[int, str], class_id: int, 
                       canonical_texts: Optional[List[str]]) -> str:
        """
        获取类别名称
        
        优先级：
        1. results[0].names（默认COCO类别名）
        2. canonical_texts[class_id]（自定义类别）
        3. class_{id}（fallback）
        
        Args:
            names_dict: results[0].names字典
            class_id: 类别ID
            canonical_texts: 规范化后的文本列表
        
        Returns:
            类别名称
        """
        # 优先使用results[0].names（默认COCO类别名）
        if names_dict and class_id in names_dict:
            return names_dict[class_id]
        
        # 其次使用canonical_texts（自定义类别）
        if canonical_texts and class_id < len(canonical_texts):
            return canonical_texts[class_id]
        
        # Fallback
        return f"class_{class_id}"
    
    def filter_by_semantic_target(self, detections: List[Dict], 
                                   semantic_target: str) -> List[Dict]:
        """
        语义过滤（保持接口兼容，但YOLO-World通常不需要）
        
        Args:
            detections: 检测结果列表
            semantic_target: 语义目标（如"blue_sign"）
        
        Returns:
            过滤后的检测结果
        """
        # YOLO-World已经通过custom_texts过滤，这里可以简单返回
        # 或者做额外的语义匹配（如颜色、属性）
        return detections
    
    def _hash_texts(self, texts: Optional[List[str]]) -> Optional[int]:
        """
        计算文本列表的hash（用于缓存）
        
        注意：使用规范化后的文本列表，确保顺序不影响hash
        """
        if texts is None:
            return None
        # 使用规范化后的tuple（已排序，顺序稳定）
        return hash(tuple(texts))

