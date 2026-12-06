import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
from api.airsim_api import safe_wait_future
from modules.vision.detector_facade import DetectorFacade
from utils.logger import get_logger

logger = get_logger()


class ActionExecutor:
    """
    执行动作（inspect / take_photo / check_occupancy）的简单执行器。

    目标：补齐 “找到目标 → 执行动作 → 验证结果” 的闭环。
    """

    def __init__(self,
                 api,
                 detector,
                 base_dir: str = "action_outputs",
                 dwell_time: float = 0.8,
                 inspect_radius: float = 5.0,
                 inspect_views: int = 8,
                 use_visual_servoing: bool = True,
                 use_new_c_stage: bool = False):  # 🔥 新增：是否使用新C阶段设计
        self.api = api
        self.detector = detector
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.dwell_time = dwell_time
        self.inspect_radius = inspect_radius
        self.inspect_views = inspect_views
        self.use_visual_servoing = use_visual_servoing
        self.use_new_c_stage = use_new_c_stage  # 🔥 是否使用新C阶段设计
        
        # PR-A: 初始化DetectorFacade（全局唯一检测入口）
        self.detector_facade = DetectorFacade(
            yolo_detector=self.detector,
            vlm_detector=None,  # 动作执行器暂不使用VLM
            use_vlm=False,
            cache_ttl=2.0,
            yolo_fail_to_vlm=3,
            logger=logger
        )
        
        # 🔥 优先级1.3.1：初始化VisualServoingController
        if self.use_visual_servoing:
            try:
                from modules.vision.visual_servoing_controller import VisualServoingController
                self.visual_servoing = VisualServoingController(
                    api=self.api,
                    detector=self.detector,
                    image_width=640,
                    image_height=480,
                    deadzone_x=0.03,
                    deadzone_y=0.03,
                    stable_threshold=5,
                    max_yaw_rate=30.0,
                    max_vertical_rate=0.5,
                    use_vlm=True,  # 🔥 启用VLM辅助决策（优先级1.3.2-1.3.5）
                    vlm_api_key=None,  # 从环境变量或配置文件自动获取
                    use_vlm_detection=True,  # 🔥 启用VLM精细化检测（替代YOLO）
                    use_new_c_stage=self.use_new_c_stage  # 🔥 传递新C阶段标志
                )
                logger.info("✓ VisualServoingController 初始化成功")
            except Exception as e:
                logger.warning(f"VisualServoingController 初始化失败: {e}，将使用旧方法")
                self.use_visual_servoing = False
                self.visual_servoing = None
        else:
            self.visual_servoing = None

    def execute(self, action: str, target_pos: Tuple[float, float, float], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        action = (action or "inspect").lower()
        context = context or {}
        if action in ["inspect", "observe"]:
            return self.execute_inspect(target_pos, context)
        if action in ["take_photo", "photo", "capture"]:
            return self.execute_take_photo(target_pos, context)
        if action in ["check_occupancy", "check_person", "detect_person"]:
            return self.execute_check_occupancy(target_pos, context)
        # 默认回退到 inspect
        return self.execute_inspect(target_pos, context)

    def execute_inspect(self, target_pos: Tuple[float, float, float], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行inspect动作
        
        如果启用视觉伺服控制，使用C1+C2+C3阶段：
        - C1：视觉对齐（基于像素误差）
        - C2：受控下降（Decoupling规则）
        - C3：任务执行（拍照）
        
        否则使用旧方法：环绕移动 + 多视角拍照
        """
        images: List[str] = []
        
        # 🔥 优先级1.3.1：如果启用视觉伺服控制，使用新的C阶段流程
        if self.use_visual_servoing and self.visual_servoing:
            try:
                # 🔥 新架构：从context获取三层目标结构
                anchor = context.get("anchor")  # A阶段目标：参照物（如果有）
                semantic_target = context.get("semantic_target", "car")  # B阶段目标：目标整体
                evidence_target = context.get("evidence_target")  # C阶段目标：局部
                task_intent = context.get("task_intent")  # 任务意图
                
                target_height = context.get("target_height", 2.0)  # 默认2m高度
                
                # 🔥 从context获取详细任务描述（LLM解析后的子任务）
                # 如果context中有task_description，使用它；否则使用action或默认"inspect"
                task_description = context.get("task_description") or context.get("action", "inspect")
                # 如果task_description是简单动作（如"inspect"），可以扩展为更详细的描述
                if task_description == "inspect" and context.get("inspection_detail"):
                    task_description = context.get("inspection_detail")  # 如"检查左后轮是否爆胎"
                
                # 🔥 检查是否使用新C阶段设计
                use_new_c_stage = getattr(self.visual_servoing, 'use_new_c_stage', False)
                
                if use_new_c_stage:
                    # ✅ 使用新C阶段设计（C0'/C1'/C2'）
                    logger.info(f"📍 使用新C阶段设计执行任务（语义目标: {semantic_target}, 任务: {task_description}）")
                    
                    # 🔧 YOLO-World集成：从context提取custom_texts
                    custom_texts = context.get("custom_texts")
                    if not custom_texts:
                        # 从task_spec提取
                        task_spec = context.get("task_spec")
                        if task_spec:
                            from modules.vision.task_spec_parser import extract_detection_texts
                            custom_texts = extract_detection_texts(task_spec, semantic_target)
                    
                    expected_value = context.get("expected_value")  # 🔥 期望值（如"123456"用于车牌验证）
                    vlm_question = context.get("vlm_question")  # 🔥 最终要问VLM的问题
                    answer_type = context.get("answer_type")  # 🔥 VLM答案类型
                    success, photo_path, task_result = self.visual_servoing.execute_c_stage_new(
                        semantic_target=semantic_target,
                        task=task_description,
                        target_area_min=0.02,  # 2%图像面积
                        target_area_max=0.08,  # 8%图像面积
                        custom_texts=custom_texts,  # 🔧 YOLO-World集成
                        target_position=target_pos,  # 🔥 传递B阶段的目标位置
                        evidence_target=evidence_target,  # 🔥 新架构：C阶段目标（局部）
                        task_intent=task_intent,  # 🔥 新架构：任务意图
                        expected_value=expected_value,  # 🔥 期望值
                        vlm_question=vlm_question,  # 🔥 最终要问VLM的问题
                        answer_type=answer_type  # 🔥 VLM答案类型
                    )
                    
                    if photo_path:
                        images.append(photo_path)
                    
                    # 悬停
                    try:
                        safe_wait_future(self.api.client.hoverAsync(), timeout_sec=2.0)
                    except:
                        pass
                    
                    return {
                        "success": success,
                        "quality_metric": 1.0 if success else 0.0,
                        "images": images,
                        "task_result": task_result,  # 🔥 返回任务执行结果（如爆胎检测结果）
                        "logs": ["visual_servoing_c0_prime_c1_prime_c2_prime"]
                    }
                else:
                    # 使用新C阶段设计（C0'/C1'/C2'）
                    logger.info(f"📍 使用新C阶段设计执行任务（语义目标: {semantic_target}, 任务: {task_description}）")
                    
                    # 获取B阶段的目标位置（如果有）
                    target_position = None
                    if target_pos:
                        target_position = (target_pos[0], target_pos[1], target_pos[2])
                    
                    # 执行新C阶段（统一入口）
                    # 🔧 YOLO-World集成：从context提取custom_texts
                    custom_texts = context.get("custom_texts")
                    if not custom_texts:
                        # 从task_spec提取
                        task_spec = context.get("task_spec")
                        if task_spec:
                            from modules.vision.task_spec_parser import extract_detection_texts
                            custom_texts = extract_detection_texts(task_spec, semantic_target)
                    
                    expected_value = context.get("expected_value")  # 🔥 期望值（如"123456"用于车牌验证）
                    vlm_question = context.get("vlm_question")  # 🔥 最终要问VLM的问题
                    answer_type = context.get("answer_type")  # 🔥 VLM答案类型
                    success, photo_path, task_result = self.visual_servoing.execute_c_stage_new(
                        semantic_target=semantic_target,
                        task=task_description,
                        target_area_min=0.02,
                        target_area_max=0.08,
                        target_position=target_position,
                        custom_texts=custom_texts,  # 🔧 YOLO-World集成
                        evidence_target=evidence_target,  # 🔥 新架构：C阶段目标（局部）
                        task_intent=task_intent,  # 🔥 新架构：任务意图
                        expected_value=expected_value,  # 🔥 期望值
                        vlm_question=vlm_question,  # 🔥 最终要问VLM的问题
                        answer_type=answer_type  # 🔥 VLM答案类型
                    )
                    
                    if success and photo_path:
                        images.append(photo_path)
                    
                    # 悬停
                    try:
                        safe_wait_future(self.api.client.hoverAsync(), timeout_sec=2.0)
                    except:
                        pass
                    
                    return {
                        "success": len(images) > 0,
                        "quality_metric": len(images),
                        "images": images,
                        "task_result": c3_result.get("task_result"),  # 🔥 返回任务执行结果（如爆胎检测结果）
                        "logs": ["visual_servoing_c0_c1_c2_c3"]
                    }
                
            except Exception as e:
                logger.error(f"视觉伺服控制执行失败: {e}，回退到旧方法")
                return self._execute_inspect_legacy(target_pos, context)
        
        # 旧方法：环绕移动 + 多视角拍照
        return self._execute_inspect_legacy(target_pos, context)
    
    def _execute_inspect_legacy(self, target_pos: Tuple[float, float, float], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        旧方法：围绕目标生成多个观测点，采集多视角图像。
        """
        images: List[str] = []
        try:
            # 🔥 关键修复：如果距离估计不准，禁用环绕移动，只在前方拍照
            # 检查上下文中的距离估计方法，如果不可靠，只拍一张
            method_used = context.get("distance_method", "")
            is_unreliable = "unreliable" in method_used or method_used == ""
            
            if is_unreliable:
                # 距离估计不可靠，只在前方拍照，不环绕
                logger.warning(f"距离估计不可靠（方法: {method_used}），禁用环绕移动，只在前方拍照")
                saved = self._capture_and_save_images(prefix="inspect_front_only")
                images.extend(saved)
                return {
                    "success": len(saved) > 0,
                    "images": images,
                    "quality_metric": 0.5 if len(saved) > 0 else 0.0,
                    "reason": "distance_unreliable_no_circle"
                }
            
            # 距离估计可靠，执行环绕
            # 生成环绕观测点
            cx, cy, cz = target_pos
            radius = float(context.get("inspect_radius", self.inspect_radius))
            views = int(context.get("inspect_views", self.inspect_views))
            dwell = float(context.get("dwell_time", self.dwell_time))
            
            for i in range(views):
                angle = 2 * np.pi * i / views
                x = cx + radius * np.cos(angle)
                y = cy + radius * np.sin(angle)
                z = cz  # 保持高度
                # 快速移动到观测点（使用move_to_position，速度较低确保稳定）
                try:
                    future = self.api.move_to_position(float(x), float(y), float(z), velocity=2.0)
                    safe_wait_future(future, timeout_sec=10.0)
                except Exception:
                    # 如果移动失败，跳过该观测点
                    continue

                time.sleep(dwell)
                saved = self._capture_and_save_images(prefix=f"inspect_view_{i}")
                images.extend(saved)

            return {
                "success": len(images) > 0,
                "quality_metric": len(images),
                "images": images,
                "logs": []
            }
        except Exception as e:
            return {
                "success": False,
                "quality_metric": 0,
                "images": images,
                "logs": [f"inspect failed: {e}"]
            }

    def execute_take_photo(self, target_pos: Tuple[float, float, float], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        在当前视角拍照，并用检测器验证目标是否在画面内。若失败重试最多2次。
        """
        images: List[str] = []
        try:
            retries = 3
            success = False
            quality = 0.0
            for i in range(retries):
                saved = self._capture_and_save_images(prefix=f"take_photo_try_{i}")
                images.extend(saved)

                # 取front视角再跑检测，验证目标是否在frame内
                if saved:
                    front_img = cv2.imread(saved[0])
                    if front_img is not None:
                        # PR-A: 使用DetectorFacade（全局唯一检测入口）
                        result = self.detector_facade.detect(
                            cv2.cvtColor(front_img, cv2.COLOR_BGR2RGB),
                            semantic_target="", task="inspect", mode="yolo_only"
                        )
                        detections = result['bbox_list']
                        if detections:
                            success = True
                            quality = max([d.get("confidence", 0) for d in detections])
                            break
                time.sleep(0.3)

            return {
                "success": success,
                "quality_metric": quality,
                "images": images,
                "logs": []
            }
        except Exception as e:
            return {
                "success": False,
                "quality_metric": 0,
                "images": images,
                "logs": [f"take_photo failed: {e}"]
            }

    def execute_check_occupancy(self, target_pos: Tuple[float, float, float], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        多角度人/头检测，判断车内是否有人。
        """
        images: List[str] = []
        try:
            views = 4
            radius = float(context.get("inspect_radius", self.inspect_radius / 2))
            dwell = float(context.get("dwell_time", self.dwell_time))
            max_conf = 0.0

            cx, cy, cz = target_pos
            for i in range(views):
                angle = 2 * np.pi * i / views
                x = cx + radius * np.cos(angle)
                y = cy + radius * np.sin(angle)
                z = cz
                try:
                    future = self.api.move_to_position(float(x), float(y), float(z), velocity=2.0)
                    safe_wait_future(future, timeout_sec=10.0)
                except Exception:
                    continue

                time.sleep(dwell)
                saved = self._capture_and_save_images(prefix=f"occupancy_view_{i}")
                images.extend(saved)

                # 重新跑检测，找person
                for path in saved:
                    img = cv2.imread(path)
                    if img is None:
                        continue
                    # PR-A: 使用DetectorFacade（全局唯一检测入口）
                    result = self.detector_facade.detect(
                        cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        semantic_target="person", task="inspect", mode="yolo_only"
                    )
                    detections = result['bbox_list']
                    for d in detections:
                        if d.get("class_name") == "person":
                            max_conf = max(max_conf, d.get("confidence", 0))

            success = max_conf > 0.2
            return {
                "success": success,
                "quality_metric": max_conf,
                "images": images,
                "logs": []
            }
        except Exception as e:
            return {
                "success": False,
                "quality_metric": 0,
                "images": images,
                "logs": [f"check_occupancy failed: {e}"]
            }

    def _capture_and_save_images(self, prefix: str) -> List[str]:
        """
        获取所有视角图像并保存到磁盘。
        """
        saved_paths: List[str] = []
        ts = int(time.time() * 1000)
        try:
            try:
                images = self.api.get_all_rgb_images()
            except Exception:
                front, _ = self.api.get_rgb_images()
                images = {"front": front} if front is not None else {}

            for view, img in images.items():
                if img is None:
                    continue
                fname = self.base_dir / f"{prefix}_{view}_{ts}.jpg"
                # AirSim返回RGB，需要转BGR保存
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(fname), bgr)
                saved_paths.append(str(fname))
        except Exception:
            pass
        return saved_paths


