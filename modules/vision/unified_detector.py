"""
统一检测调度器（UnifiedDetector）

功能：
1. 快路：YOLO每帧跑（将来可替换为YOLO-World）
2. 慢路：VLM只在"关键节点"或"丢失/歧义"触发
3. 缓存：last_good_bbox让控制先跑，不阻塞等VLM

返回格式：
{
    'bbox_list': List[Dict],  # 检测结果列表
    'source': str,             # 'yolo' | 'vlm' | 'cache' | 'none'
    'latency': float,         # 检测耗时（秒）
    'ts': float                # 时间戳
}
"""

import time
from typing import Dict, Optional, List, Any
import numpy as np


class UnifiedDetector:
    """
    统一检测调度器（PR-A: 独立模块）
    
    功能：
    1. 快路：YOLO每帧跑（将来可替换为YOLO-World）
    2. 慢路：VLM只在"关键节点"或"丢失/歧义"触发
    3. 缓存：last_good_bbox让控制先跑，不阻塞等VLM
    """
    
    def __init__(self, yolo_detector, vlm_detector=None, use_vlm=True,
                 cache_ttl: float = 2.0, yolo_fail_to_vlm: int = 5, logger=None,
                 vlm_cooldown: float = 6.0):
        """
        初始化统一检测器
        
        Args:
            yolo_detector: YOLO检测器实例（VisionTargetDetector或YOLOWorldDetector）
                         必须是raw detector，不能是DetectorFacade
            vlm_detector: VLM检测器实例（VLMDetector），可选
            use_vlm: 是否启用VLM（默认True）
            cache_ttl: 缓存有效期（秒，默认2.0）
            yolo_fail_to_vlm: 连续N次YOLO失败后触发VLM（默认5，PR-B提高门槛）
            logger: 日志记录器（从外部传入，避免循环依赖）
            vlm_cooldown: VLM冷却时间（秒，默认6.0，PR-B新增）
        """
        # ✅ P0: 硬断言，禁止拿 DetectorFacade 当 yolo_detector
        # 使用延迟导入避免循环依赖
        try:
            from modules.vision.detector_facade import DetectorFacade
            if isinstance(yolo_detector, DetectorFacade):
                raise TypeError(
                    "UnifiedDetector expects a RAW YOLO detector (VisionTargetDetector or YOLOWorldDetector), "
                    f"but got DetectorFacade instance. "
                    "Fix the caller: pass raw detector OR ensure DetectorFacade.__init__ unwraps it automatically. "
                    f"Got type: {type(yolo_detector)}"
                )
        except ImportError:
            # 如果无法导入DetectorFacade（循环依赖），跳过检查
            # 但这种情况不应该发生，因为DetectorFacade应该在UnifiedDetector之前初始化
            pass
        
        self.yolo_detector = yolo_detector
        self.vlm_detector = vlm_detector
        self.use_vlm = use_vlm and (vlm_detector is not None)
        self.cache_ttl = float(cache_ttl)
        self.yolo_fail_to_vlm = int(yolo_fail_to_vlm)
        self.vlm_cooldown = float(vlm_cooldown)  # PR-B: VLM冷却时间
        self.logger = logger
        
        # 缓存机制 - P0: 带上quality和semantic_target
        self._last_good = None  # (ts, bbox_list, quality, semantic_target) - P0: 增加quality和target
        self._last_track = None  # (ts, bbox, semantic_target) - P0: 用于weak IoU跟踪
        self._yolo_fail_streak = 0
        self._last_vlm_time = 0.0  # PR-B: 上次VLM调用时间
        
        # 统计信息 - P0: 区分yolo_strict和yolo_weak
        self._stats = {
            'yolo_strict': 0,
            'yolo_weak': 0,
            'vlm': 0,
            'cache': 0,
            'none': 0
        }
    
    def detect(self, image: np.ndarray, semantic_target: str, task: str = "inspect",
               mode: str = "auto", force_vlm: bool = False,
               custom_texts: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        统一检测接口
        
        Args:
            image: 输入图像（RGB，HxWx3）
            semantic_target: 语义目标（如 "red_car", "license plate"）
            task: 任务描述（"inspect" | "coarse"）
            mode: 检测模式
                - "auto": 自动选择（优先YOLO，失败才VLM）
                - "yolo_only": 只用YOLO
                - "vlm_only": 只用VLM
            force_vlm: 强制使用VLM（即使YOLO有结果）
        
        Returns:
            {
                'bbox_list': List[Dict] or None,
                'source': str,      # 'yolo' | 'vlm' | 'cache' | 'none'
                'quality': str,     # 'strict' | 'weak' | 'none' - P0: 新增quality字段
                'latency': float,   # 检测耗时（秒）
                'ts': float         # 时间戳
            }
        """
        t0 = time.time()
        
        # PR-B: cache判断必须用"当前时间"（time.time()），而不是t0
        now = time.time()
        
        # 模式1：只使用YOLO
        if mode == "yolo_only":
            result = self._try_yolo(image, semantic_target, task=task, custom_texts=custom_texts)
            t_end = time.time()  # PR-B: 用检测完成时间
            result['ts'] = t_end
            result['latency'] = t_end - t0
            # P0: 缓存带上quality和semantic_target
            if result['bbox_list']:
                self._last_good = (t_end, result['bbox_list'], result.get('quality', 'strict'), semantic_target)
            return result
        
        # 模式2：只使用VLM
        if mode == "vlm_only" or (mode == "auto" and force_vlm):
            if not self.use_vlm:
                if self.logger:
                    self.logger.warning("VLM未启用，回退到YOLO")
                result = self._try_yolo(image, semantic_target)
                t_end = time.time()
                result['ts'] = t_end
                result['latency'] = t_end - t0
                # P0: 缓存带上quality和semantic_target
                if result['bbox_list']:
                    self._last_good = (t_end, result['bbox_list'], result.get('quality', 'strict'), semantic_target)
                return result
            else:
                result = self._try_vlm(image, semantic_target, task)
                t_end = time.time()  # PR-B: 用检测完成时间
                result['ts'] = t_end
                result['latency'] = t_end - t0
                # P0: 缓存带上quality和semantic_target（VLM默认为strict）
                if result['bbox_list']:
                    self._last_good = (t_end, result['bbox_list'], result.get('quality', 'strict'), semantic_target)
                    self._last_vlm_time = t_end  # PR-B: 记录VLM调用时间
                return result
        
        # 模式3：自动选择（优先YOLO，失败才VLM）
        # 先尝试YOLO（快路）
        yolo_result = self._try_yolo(image, semantic_target, task=task, custom_texts=custom_texts)
        
        if yolo_result['bbox_list'] and len(yolo_result['bbox_list']) > 0:
            # YOLO有结果，直接返回
            t_end = time.time()  # PR-B: 用检测完成时间
            yolo_result['ts'] = t_end
            yolo_result['latency'] = t_end - t0
            # P0: 更新缓存（带上quality和semantic_target）
            self._last_good = (t_end, yolo_result['bbox_list'], yolo_result.get('quality', 'strict'), semantic_target)
            # P0: 只有strict成功才重置失败计数，weak不重置（因为可能误判）
            if yolo_result.get('quality') == 'strict':
                self._yolo_fail_streak = 0
            return yolo_result
        
        # YOLO失败，先检查缓存（PR-B: 缓存优先于VLM）
        # P0: 只对同一个semantic_target使用cache
        now = time.time()  # PR-B: 重新获取当前时间
        if self._last_good is not None and len(self._last_good) >= 4:
            ts0, b0, q0, tgt0 = self._last_good
            if tgt0 == semantic_target and ts0 is not None and (now - ts0) <= self.cache_ttl:
                if self.logger:
                    self.logger.debug(f"[detect] YOLO失败，使用缓存bbox（缓存年龄={now - ts0:.2f}s, quality={q0}）")
                self._stats['cache'] += 1
                return {
                    'bbox_list': b0,
                    'source': 'cache',
                    'quality': q0,  # P0: 返回cache的quality
                    'latency': time.time() - t0,
                    'ts': now
                }
        
        # PR-B: VLM触发条件（更严格）
        # 条件1：连续失败达到门槛
        # 条件2：VLM冷却时间已过
        # 条件3：无缓存可用（已在上面检查）
        should_use_vlm = False
        time_since_last_vlm = now - self._last_vlm_time
        
        if self._yolo_fail_streak >= self.yolo_fail_to_vlm:
            if time_since_last_vlm >= self.vlm_cooldown:
                should_use_vlm = True
                if self.logger:
                    self.logger.debug(f"[detect] 连续{self._yolo_fail_streak}次YOLO失败且冷却到（{time_since_last_vlm:.1f}s），触发VLM")
            else:
                if self.logger:
                    self.logger.debug(f"[detect] 连续{self._yolo_fail_streak}次YOLO失败，但VLM冷却中（还需{self.vlm_cooldown - time_since_last_vlm:.1f}s）")
        
        if should_use_vlm and self.use_vlm:
            # 使用VLM（慢路）
            vlm_result = self._try_vlm(image, semantic_target, task)
            t_end = time.time()  # PR-B: 用检测完成时间
            vlm_result['ts'] = t_end
            vlm_result['latency'] = t_end - t0
            
            # P0: 如果VLM有结果，更新缓存（带上quality和semantic_target）
            if vlm_result['bbox_list']:
                self._last_good = (t_end, vlm_result['bbox_list'], vlm_result.get('quality', 'strict'), semantic_target)
                self._last_vlm_time = t_end  # PR-B: 记录VLM调用时间
                self._yolo_fail_streak = 0  # 重置失败计数
            else:
                self._yolo_fail_streak += 1
            
            return vlm_result
        else:
            # 无缓存可用，且不满足VLM条件
            # P0: 只要yolo返回quality=='none'就增加失败计数
            if yolo_result.get('quality') == 'none':
                self._yolo_fail_streak += 1
            self._stats['none'] += 1
            return {
                'bbox_list': None,
                'source': 'none',
                'quality': 'none',  # P0: 返回quality
                'latency': time.time() - t0,
                'ts': now
            }
    
    def _try_yolo(self, image: np.ndarray, semantic_target: str, task: str = "inspect",
                  custom_texts: Optional[List[str]] = None) -> Dict[str, Any]:
        """YOLO检测（快路）- P0: 添加strict/weak两级过滤，支持YOLO-World自定义文本"""
        try:
            # PR-B: 调试日志 - 检查输入图像
            if self.logger:
                self.logger.debug(f"[yolo_debug] image shape={image.shape}, dtype={image.dtype}")
            
            # 检查是否支持custom_texts（YOLO-World）
            if getattr(self.yolo_detector, "supports_text_prompts", False):
                # YOLO-World模式：传递custom_texts和task（用于SEARCH阶段放宽阈值）
                detections = self.yolo_detector.detect(image, custom_texts=custom_texts, task=task)
            else:
                # YOLOv8模式（原有逻辑，不支持custom_texts）
                detections = self.yolo_detector.detect(image)
            
            # PR-B: 调试日志 - raw检测结果
            if self.logger:
                raw_classes = [d.get('class_name', 'unknown') for d in detections] if detections else []
                self.logger.debug(f"[yolo_debug] raw detections={len(detections) if detections else 0}, classes={raw_classes}")
            
            if not detections:
                return {'bbox_list': None, 'source': 'yolo', 'quality': 'none'}
            
            # ---------- strict filter ----------
            if hasattr(self.yolo_detector, "filter_by_semantic_target"):
                strict = self.yolo_detector.filter_by_semantic_target(detections, semantic_target)
            else:
                strict = detections
            
            # PR-B: 调试日志 - strict过滤后结果
            if self.logger:
                strict_classes = [d.get('class_name', 'unknown') for d in strict] if strict else []
                self.logger.debug(f"[yolo_debug] strict={len(strict) if strict else 0}, classes={strict_classes}, semantic_target={semantic_target}")
            
            if strict and len(strict) > 0:
                self._stats['yolo_strict'] += 1
                # P0: 更新track（用于后续weak IoU）
                best = strict[0]
                self._last_track = (time.time(), best, semantic_target)
                return {'bbox_list': strict, 'source': 'yolo', 'quality': 'strict'}
            
            # ---------- weak fallback ----------
            weak_det = self._select_weak_bbox(detections, image, semantic_target)
            if weak_det is not None:
                self._stats['yolo_weak'] += 1
                self._last_track = (time.time(), weak_det, semantic_target)
                return {'bbox_list': [weak_det], 'source': 'yolo', 'quality': 'weak'}
            
            return {'bbox_list': None, 'source': 'yolo', 'quality': 'none'}
        except Exception as e:
            if self.logger:
                import traceback
                self.logger.error(f"YOLO检测异常: {e}\n完整堆栈:\n{traceback.format_exc()}")
            return {'bbox_list': None, 'source': 'yolo', 'quality': 'none'}
    
    def _get_det_bbox_xyxy(self, det: Dict[str, Any]):
        """P0: 兼容不同det格式，提取bbox"""
        # 尽量兼容不同det格式
        for k in ('bbox', 'xyxy', 'bbox_xyxy', 'box'):
            if k in det and det[k] is not None:
                b = det[k]
                if isinstance(b, (list, tuple)) and len(b) >= 4:
                    return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
        return None
    
    def _iou_xyxy(self, a, b):
        """P0: 计算IoU"""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter + 1e-6
        return inter / union
    
    def _geom_ok(self, bbox, w, h, task: str, semantic_target: str):
        """P0: 几何约束检查"""
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 10 or bh < 10:
            return False
        area = (bw * bh) / (w * h + 1e-6)
        if area < 0.003 or area > 0.80:
            return False
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        if cx < 0.05 or cx > 0.95 or cy < 0.05 or cy > 0.95:
            return False
        # 车牌任务允许更扁的框，否则过滤掉 text-like 极端扁框
        ar = bw / (bh + 1e-6)
        if ('license' not in semantic_target.lower()) and (ar > 8.0 or ar < 0.2):
            return False
        return True
    
    def _red_ratio(self, roi_bgr):
        """P0: 计算红色占比（可选）"""
        try:
            import cv2
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            # 红色两段
            m1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
            m2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
            m = cv2.bitwise_or(m1, m2)
            return float((m > 0).mean())
        except:
            return 0.0
    
    def _select_weak_bbox(self, detections, image, semantic_target: str):
        """P0: weak bbox选择（IoU优先 + 几何约束 + 红色占比）"""
        h, w = image.shape[:2]
        
        # 取上一帧track bbox（同target才用）
        last_bbox = None
        if self._last_track is not None and self._last_track[2] == semantic_target:
            last_det = self._last_track[1]
            last_bbox = self._get_det_bbox_xyxy(last_det)
        
        # image是RGB，如果要算红色，占比前先转BGR
        want_red = ('red' in semantic_target.lower())
        bgr = None
        if want_red:
            try:
                import cv2
                bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            except:
                pass
        
        best = None
        best_score = -1e9
        
        for det in detections:
            bbox = self._get_det_bbox_xyxy(det)
            if bbox is None:
                continue
            
            # clamp
            x1, y1, x2, y2 = bbox
            x1 = max(0.0, min(x1, w - 1))
            y1 = max(0.0, min(y1, h - 1))
            x2 = max(x1 + 1.0, min(x2, w))
            y2 = max(y1 + 1.0, min(y2, h))
            
            bbox = [x1, y1, x2, y2]
            if not self._geom_ok(bbox, w, h, task="inspect", semantic_target=semantic_target):
                continue
            
            # score：优先IoU，其次中心
            score = 0.0
            if last_bbox is not None:
                score += 3.0 * self._iou_xyxy(bbox, last_bbox)
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            score += 0.5 * (1.0 - abs(cx - 0.5)) + 0.3 * (1.0 - abs(cy - 0.5))
            
            if want_red and bgr is not None:
                roi = bgr[int(y1):int(y2), int(x1):int(x2)]
                if roi.size > 0:
                    rr = self._red_ratio(roi)
                    score += 1.5 * rr  # 红色越多越像 red_car
            
            if score > best_score:
                best_score = score
                best = det
        
        return best
    
    def _try_vlm(self, image: np.ndarray, semantic_target: str, task: str) -> Dict[str, Any]:
        """VLM检测（慢路）- P0: 返回quality='strict'"""
        if not self.use_vlm:
            return {'bbox_list': None, 'source': 'vlm', 'quality': 'none'}
        
        try:
            # 尝试多种VLM接口（兼容不同实现）
            if hasattr(self.vlm_detector, "detect_fine_grained"):
                detections = self.vlm_detector.detect_fine_grained(
                    image=image,
                    semantic_target=semantic_target,
                    task=task
                )
            elif hasattr(self.vlm_detector, "detect"):
                detections = self.vlm_detector.detect(
                    image=image,
                    semantic_target=semantic_target,
                    task=task
                )
            else:
                if self.logger:
                    self.logger.warning("VLM检测器接口不兼容")
                return {'bbox_list': None, 'source': 'vlm', 'quality': 'none'}
            
            if detections and len(detections) > 0:
                self._stats['vlm'] += 1
                return {'bbox_list': detections, 'source': 'vlm', 'quality': 'strict'}  # P0: VLM默认为strict
            else:
                return {'bbox_list': None, 'source': 'vlm', 'quality': 'none'}
        except Exception as e:
            if self.logger:
                self.logger.error(f"VLM检测异常: {e}")
            return {'bbox_list': None, 'source': 'vlm', 'quality': 'none'}
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息 - P0: 区分yolo_strict和yolo_weak"""
        total = sum(self._stats.values()) or 1
        yolo_total = self._stats.get('yolo_strict', 0) + self._stats.get('yolo_weak', 0)
        return {
            **self._stats,
            "total": total,
            "yolo_strict_ratio": self._stats.get("yolo_strict", 0) / total,
            "yolo_weak_ratio": self._stats.get("yolo_weak", 0) / total,
            "yolo_total_ratio": yolo_total / total,
            "vlm_ratio": self._stats["vlm"] / total,
            "cache_ratio": self._stats["cache"] / total,
        }
    
    def clear_cache(self):
        """清除缓存"""
        self._last_good = None
        self._yolo_fail_streak = 0
        if self.logger:
            self.logger.debug("[detect] 缓存已清除")

