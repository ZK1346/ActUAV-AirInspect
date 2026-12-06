"""
C3阶段：Execute（执行与拍照）

正确设计：
- 目标：在C2已通过质量门槛的情况下拍照/动作
- 若拍照失败或目标丢失 => 返回LOST，让manager回退到C1/C0
- C3不做长时间等待
"""

import math
import time
from typing import Optional
from .types import StageContext, StageResult
from utils.logger import get_logger

logger = get_logger()


class C3Stage:
    """C3阶段：Execute（两张拍照 + 微伺服）"""
    
    def __init__(self):
        self.photo_retry_count = 0
        self.max_photo_retries = 2  # 🔥 修复5：最多1-2次快速重试
        # 🔥 C3状态机：C3-0(guard) → C3-1(Shot#1) → C3-2(Down-probe) → C3-3(Shot#2)
        self.c3_state = "guard"  # guard / shot1 / down_probe / shot2
        self.first_photo_path = None
        self.second_photo_path = None
        self.down_probe_start_ts = None
        self.down_probe_timeout = 6.0  # 下探最长6秒
        self.detection_lost_threshold = 1.0  # 下探过程中丢检超过1秒就停止
    
    def tick(self, ctx: StageContext, dt: float) -> StageResult:
        """
        执行C3阶段一个tick（快速返回，不阻塞）
        
        P0-3：丢失硬切断
        
        Args:
            ctx: 阶段上下文
            dt: 时间步长（秒）
        
        Returns:
            StageResult: RUNNING / PASS / LOST / FAIL
        """
        now = time.monotonic()
        
        # ============================================================
        # C3-0: Guard（丢失硬切断）
        # ============================================================
        if ctx.state.last_detection_ts is not None:
            elapsed = now - ctx.state.last_detection_ts
            if elapsed > ctx.config.c3.detection_lost_timeout:
                logger.warning(f"C3检测丢失（{elapsed:.1f}s > {ctx.config.c3.detection_lost_timeout:.1f}s），返回LOST")
                return StageResult.LOST
        
        # 初始化状态机
        if self.c3_state == "guard":
            self.c3_state = "shot1"
            logger.info("C3: 进入状态机，开始Shot#1（保底）")
        
        # 获取拍照计划（从C2传递，不要猜）
        camera = ctx.state.photo_camera or ctx.state.best_camera or "front"
        photo_h1 = ctx.state.photo_h1
        photo_h2 = ctx.state.photo_h2
        photo_need_plate = ctx.state.photo_need_plate
        
        # ============================================================
        # C3-1: Shot#1（保底，就地拍）
        # ============================================================
        if self.c3_state == "shot1":
            if self.photo_retry_count >= self.max_photo_retries:
                logger.error(f"C3: Shot#1拍照失败（已重试{self.max_photo_retries}次），返回LOST")
                return StageResult.LOST
            
            # 拍照（带超时）
            import threading
            photo_result = {"success": False, "path": None, "error": None}
            
            def _take_photo_thread():
                try:
                    photo_result["path"] = ctx.controller.take_photo(camera)
                    photo_result["success"] = True
                except Exception as e:
                    photo_result["error"] = e
            
            photo_thread = threading.Thread(target=_take_photo_thread, daemon=True)
            photo_thread.start()
            photo_thread.join(timeout=2.0)  # 2秒超时
            
            if photo_thread.is_alive():
                self.photo_retry_count += 1
                logger.warning(f"C3: Shot#1拍照超时（2秒），重试{self.photo_retry_count}/{self.max_photo_retries}")
                if self.photo_retry_count >= self.max_photo_retries:
                    return StageResult.LOST
                return StageResult.RUNNING
            
            if not photo_result["success"]:
                self.photo_retry_count += 1
                error_msg = str(photo_result["error"]) if photo_result["error"] else "unknown error"
                logger.warning(f"C3: Shot#1拍照失败（{error_msg}），重试{self.photo_retry_count}/{self.max_photo_retries}")
                if self.photo_retry_count >= self.max_photo_retries:
                    return StageResult.LOST
                return StageResult.RUNNING
            
            # Shot#1成功
            self.first_photo_path = photo_result["path"]
            logger.info(f"C3: Shot#1成功（保底），路径={self.first_photo_path}")
            
            # 🔥 新增：拍照后立即进行VLM任务判断（如果任务需要）
            logger.info(f"C3: 检查VLM任务判断条件: vlm_question={ctx.vlm_question}, expected_value={ctx.expected_value}, task_intent={ctx.task_intent}")
            if ctx.vlm_question or (ctx.expected_value and ctx.task_intent):
                logger.info(f"C3: 开始VLM任务判断，照片路径={self.first_photo_path}")
                task_result = self._perform_vlm_task_judgment(ctx, self.first_photo_path)
                if task_result:
                    ctx.state.final_task_result = task_result
                    logger.info(f"C3: ✅ VLM任务判断完成，结果={task_result}")
                    print(f"✅ VLM任务判断结果: {task_result}")
                else:
                    logger.warning(f"C3: ⚠️ VLM任务判断返回None，可能调用失败")
            else:
                logger.info(f"C3: 跳过VLM任务判断（条件不满足）")
            
            # 判断是否需要下探拍第二张
            if photo_need_plate and photo_h2 is not None:
                self.c3_state = "down_probe"
                self.down_probe_start_ts = now
                logger.info(f"C3: 进入Down-probe阶段，目标高度={photo_h2:.2f}m")
            else:
                # 不需要下探，直接完成
                ctx.state.final_photo_path = self.first_photo_path
                if not ctx.state.final_task_result:
                    ctx.state.final_task_result = "success"
                logger.info(f"C3: 不需要下探，直接完成（只有一张照片），照片路径={self.first_photo_path}，任务结果={ctx.state.final_task_result}")
                return StageResult.PASS
            
            return StageResult.RUNNING
        
        # ============================================================
        # C3-2: Down-probe（下探微伺服，短时）
        # ============================================================
        if self.c3_state == "down_probe":
            # 硬约束1：下探超时
            if self.down_probe_start_ts and (now - self.down_probe_start_ts) > self.down_probe_timeout:
                logger.warning(f"C3: Down-probe超时（{self.down_probe_timeout:.1f}s），停止下探，进入Shot#2")
                self.c3_state = "shot2"
                return StageResult.RUNNING
            
            # 硬约束2：下探过程中丢检
            if ctx.state.last_detection_ts is not None:
                det_age = now - ctx.state.last_detection_ts
                if det_age > self.detection_lost_threshold:
                    logger.warning(f"C3: Down-probe过程中检测丢失（{det_age:.1f}s > {self.detection_lost_threshold:.1f}s），停止下探，进入Shot#2")
                    self.c3_state = "shot2"
                    return StageResult.RUNNING
            
            # 获取当前高度和目标高度
            current_h = ctx.controller.get_height_agl()
            if current_h is None:
                return StageResult.RUNNING
            
            target_h = photo_h2
            height_tolerance = 0.1  # 10cm容差
            
            if abs(current_h - target_h) <= height_tolerance:
                # 已到位，进入Shot#2
                logger.info(f"C3: Down-probe到位（h={current_h:.2f}m ≈ {target_h:.2f}m），进入Shot#2")
                self.c3_state = "shot2"
                return StageResult.RUNNING
            
            # 下探控制：vx=0, vy=小横移居中, z=缓慢下降
            # 获取检测信息用于居中
            detection = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.semantic_target)
            ex = 0.0
            if detection and detection.get("bbox"):
                bbox = detection["bbox"]
                img_w, img_h = 640, 480  # 假设图像尺寸
                bbox_cx = (bbox[0] + bbox[2]) / 2
                ex = (bbox_cx - img_w / 2) / (img_w / 2)  # 归一化中心误差
            
            # vy_body：小横移居中（clamp到±0.1 m/s）
            vy_body = max(-0.1, min(0.1, -ex * 0.3))  # 增益0.3，限制±0.1
            
            # z：缓慢下降（0.1-0.2 m/s）
            if current_h > target_h:
                descend_rate = 0.15  # 0.15 m/s下降速度
                target_z_ned = None
                if ctx.controller.takeoff_pos:
                    target_h_new = max(target_h, current_h - descend_rate * dt)
                    target_z_ned = ctx.controller.takeoff_pos[2] - target_h_new
                else:
                    # 如果没有takeoff_pos，使用相对下降
                    pos = ctx.controller.get_position_ned()
                    if pos:
                        target_z_ned = pos[2] + descend_rate * dt  # NED坐标系，z下降为正
                
                if target_z_ned is not None:
                    current_yaw_rad = ctx.controller.get_body_yaw_rad() or 0.0
                    ctx.controller.move_by_velocity_z_with_yaw(
                        0.0, vy_body, target_z_ned, current_yaw_rad, duration=dt
                    )
            else:
                # 已经低于目标高度，停止下降，进入Shot#2
                logger.info(f"C3: Down-probe已低于目标高度（h={current_h:.2f}m < {target_h:.2f}m），进入Shot#2")
                self.c3_state = "shot2"
            
            return StageResult.RUNNING
        
        # ============================================================
        # C3-3: Shot#2（下探后拍）
        # ============================================================
        if self.c3_state == "shot2":
            # 重置重试计数（第二张照片独立重试）
            if not hasattr(self, 'shot2_retry_count'):
                self.shot2_retry_count = 0
            
            if self.shot2_retry_count >= self.max_photo_retries:
                # Shot#2失败，但至少保底图在，返回PASS
                logger.warning(f"C3: Shot#2拍照失败（已重试{self.max_photo_retries}次），使用Shot#1作为最终照片")
                ctx.state.final_photo_path = self.first_photo_path
                ctx.state.final_task_result = "success"
                return StageResult.PASS
            
            # 拍照（带超时）
            import threading
            photo_result = {"success": False, "path": None, "error": None}
            
            def _take_photo_thread():
                try:
                    photo_result["path"] = ctx.controller.take_photo(camera)
                    photo_result["success"] = True
                except Exception as e:
                    photo_result["error"] = e
            
            photo_thread = threading.Thread(target=_take_photo_thread, daemon=True)
            photo_thread.start()
            photo_thread.join(timeout=2.0)  # 2秒超时
            
            if photo_thread.is_alive():
                self.shot2_retry_count += 1
                logger.warning(f"C3: Shot#2拍照超时（2秒），重试{self.shot2_retry_count}/{self.max_photo_retries}")
                if self.shot2_retry_count >= self.max_photo_retries:
                    # 使用Shot#1作为最终照片
                    ctx.state.final_photo_path = self.first_photo_path
                    ctx.state.final_task_result = "success"
                    return StageResult.PASS
                return StageResult.RUNNING
            
            if not photo_result["success"]:
                self.shot2_retry_count += 1
                error_msg = str(photo_result["error"]) if photo_result["error"] else "unknown error"
                logger.warning(f"C3: Shot#2拍照失败（{error_msg}），重试{self.shot2_retry_count}/{self.max_photo_retries}")
                if self.shot2_retry_count >= self.max_photo_retries:
                    # 使用Shot#1作为最终照片
                    ctx.state.final_photo_path = self.first_photo_path
                    ctx.state.final_task_result = "success"
                    return StageResult.PASS
                return StageResult.RUNNING
            
            # Shot#2成功
            self.second_photo_path = photo_result["path"]
            ctx.state.final_photo_path = self.second_photo_path  # 使用第二张作为最终照片
            
            # 🔥 新增：拍照后立即进行VLM任务判断（如果任务需要，优先使用第二张照片）
            logger.info(f"C3: 检查VLM任务判断条件（第二张照片）: vlm_question={ctx.vlm_question}, expected_value={ctx.expected_value}, task_intent={ctx.task_intent}")
            if ctx.vlm_question or (ctx.expected_value and ctx.task_intent):
                logger.info(f"C3: 开始VLM任务判断（使用第二张照片），照片路径={self.second_photo_path}")
                task_result = self._perform_vlm_task_judgment(ctx, self.second_photo_path)
                if task_result:
                    ctx.state.final_task_result = task_result
                    logger.info(f"C3: ✅ VLM任务判断完成（使用第二张照片），结果={task_result}")
                    print(f"✅ VLM任务判断结果（第二张照片）: {task_result}")
                else:
                    logger.warning(f"C3: ⚠️ VLM任务判断返回None（第二张照片），可能调用失败")
            else:
                logger.info(f"C3: 跳过VLM任务判断（第二张照片，条件不满足）")
            
            if not ctx.state.final_task_result:
                ctx.state.final_task_result = "success"
            logger.info(f"C3: Shot#2成功（下探后），路径={self.second_photo_path}，最终照片={self.second_photo_path}，任务结果={ctx.state.final_task_result}")
            return StageResult.PASS
        
        # 未知状态，返回RUNNING
        return StageResult.RUNNING
    
    def _perform_vlm_task_judgment(self, ctx: StageContext, photo_path: str) -> Optional[str]:
        """
        执行VLM任务判断（使用vlm_question和关键图片ROI）
        
        Args:
            ctx: 阶段上下文
            photo_path: 照片路径
        
        Returns:
            任务结果字符串（根据answer_type返回相应格式）
        """
        # 🔥 优先级1：使用vlm_question（如果提供）
        if ctx.vlm_question:
            vlm_question = ctx.vlm_question
            answer_type = ctx.answer_type or "binary"  # 默认二元判断
            logger.info(f"C3: 使用vlm_question进行VLM判断: {vlm_question}, answer_type={answer_type}")
        # 🔥 优先级2：回退到基于task_intent和expected_value生成问题（向后兼容）
        elif ctx.expected_value and ctx.task_intent:
            # 向后兼容：根据task_intent生成问题
            task_intent_lower = ctx.task_intent.lower()
            if "license_plate" in task_intent_lower or "plate" in task_intent_lower:
                vlm_question = f"车牌号码是否是{ctx.expected_value}"
                answer_type = "binary"
            else:
                vlm_question = f"任务是否符合期望值{ctx.expected_value}"
                answer_type = "binary"
            logger.info(f"C3: 基于task_intent生成VLM问题: {vlm_question}, answer_type={answer_type}")
        else:
            # 没有VLM问题，跳过判断
            logger.warning(f"C3: 没有VLM问题，跳过判断（vlm_question={ctx.vlm_question}, expected_value={ctx.expected_value}, task_intent={ctx.task_intent}）")
            return None
        
        try:
            import cv2
            import numpy as np
            
            # 读取照片
            image = cv2.imread(photo_path)
            if image is None:
                logger.warning(f"C3: 无法读取照片 {photo_path}，跳过VLM任务判断")
                return None
            
            # 转换为RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 🔥 关键设计：如果有evidence_target的bbox，裁剪ROI作为关键图片
            roi_image = None
            used_roi = False
            pred_roi_bbox_px = None
            roi_image_path = None
            
            if ctx.evidence_target and ctx.state.target_bbox:
                # 裁剪evidence_target的ROI（关键区域）
                bbox = ctx.state.target_bbox
                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                # 确保bbox在图像范围内
                h, w = image_rgb.shape[:2]
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                if x2 > x1 and y2 > y1:
                    roi_image = image_rgb[y1:y2, x1:x2].copy()
                    used_roi = True
                    pred_roi_bbox_px = [x1, y1, x2, y2]
                    logger.info(f"C3: 裁剪{ctx.evidence_target}的ROI: bbox=[{x1}, {y1}, {x2}, {y2}], 尺寸={roi_image.shape[:2]}")
                else:
                    logger.warning(f"C3: ROI bbox无效，使用完整图片")
            
            # 使用ROI图片（如果有），否则使用完整图片
            vlm_image = roi_image if roi_image is not None else image_rgb
            
            # 构建VLM提示词（基于vlm_question和answer_type）
            prompt = self._build_vlm_prompt(vlm_question, answer_type, ctx.evidence_target)
            
            # 调用VLM（使用关键图片ROI或完整图片）
            raw_response = None
            parsed_answer = None
            is_valid = None
            
            # 🔥 优先级1：使用DetectorFacade的VLM（如果可用）
            if hasattr(ctx.detector, 'detector_facade'):
                detector_facade = ctx.detector.detector_facade
                if hasattr(detector_facade, 'vlm_detector') and detector_facade.vlm_detector:
                    vlm_detector = detector_facade.vlm_detector
                    if hasattr(vlm_detector, 'vlm_client'):
                        try:
                            images_dict = {"front": vlm_image}
                            raw_response = vlm_detector.vlm_client.call_vlm(images_dict, prompt)
                            logger.info(f"C3: VLM任务判断响应: {raw_response}")
                            parsed_answer = self._parse_vlm_response(raw_response, answer_type)
                            return parsed_answer
                        except Exception as e:
                            logger.warning(f"C3: VLM任务判断失败（使用vlm_detector.vlm_client）: {e}")
                            # 继续尝试其他方法
                    elif hasattr(vlm_detector, 'call_vlm'):
                        try:
                            images_dict = {"front": vlm_image}
                            raw_response = vlm_detector.call_vlm(images_dict, prompt)
                            logger.info(f"C3: VLM任务判断响应: {raw_response}")
                            parsed_answer = self._parse_vlm_response(raw_response, answer_type)
                            is_valid = parsed_answer is not None
                            return parsed_answer
                        except Exception as e:
                            logger.warning(f"C3: VLM任务判断失败（使用vlm_detector.call_vlm）: {e}")
                            # 继续尝试其他方法
            
            # 🔥 优先级2：使用VLMClient（直接创建）
            try:
                from modules.llm.vlm_client import VLMClient
                vlm_client = VLMClient()
                images_dict = {"front": vlm_image}
                raw_response = vlm_client.call_vlm(images_dict, prompt)
                logger.info(f"C3: VLM任务判断响应: {raw_response}")
                parsed_answer = self._parse_vlm_response(raw_response, answer_type)
                return parsed_answer
            except Exception as e:
                logger.warning(f"C3: VLM任务判断失败（使用VLMClient）: {e}")
                return None
        except Exception as e:
            logger.warning(f"C3: VLM任务判断异常: {e}")
            return None
    
    def _build_vlm_prompt(self, vlm_question: str, answer_type: str, evidence_target: Optional[str] = None) -> str:
        """
        构建VLM提示词（基于vlm_question和answer_type）
        
        Args:
            vlm_question: 要问VLM的问题
            answer_type: 答案类型（"binary", "ternary", "count", "reasoning", "text"）
            evidence_target: 证据目标（如"license_plate", "trash_bin"），用于上下文
        
        Returns:
            VLM提示词
        """
        # 基础提示词
        base_prompt = f"""请仔细查看这张图像。
        
任务：{vlm_question}

"""
        
        # 根据answer_type添加格式要求
        if answer_type == "binary":
            # 二元判断：是/否
            format_instruction = """请只回答"是"或"否"，不要其他文字。
- 如果答案是肯定的，回答"是"
- 如果答案是否定的，回答"否"
- 如果无法判断，回答"无法判断"

只回答"是"、"否"或"无法判断"，不要其他文字。"""
        elif answer_type == "ternary":
            # 三元判断：A/B/C
            format_instruction = """请只回答选项之一，不要其他文字。
- 如果无法判断，回答"无法判断"

只回答选项之一或"无法判断"，不要其他文字。"""
        elif answer_type == "count":
            # 计数：数字
            format_instruction = """请只回答数字，不要其他文字。
- 如果无法计数，回答"无法计数"

只回答数字或"无法计数"，不要其他文字。"""
        elif answer_type == "reasoning":
            # 轻推理：简短描述
            format_instruction = """请用一句话回答，简洁明确。
- 如果无法判断，回答"无法判断"

只回答一句话或"无法判断"，不要其他文字。"""
        elif answer_type == "text":
            # 文本提取：OCR
            format_instruction = """请只回答提取的文本内容，不要其他文字。
- 如果无法识别，回答"无法识别"

只回答文本内容或"无法识别"，不要其他文字。"""
        else:
            # 默认：简短回答
            format_instruction = """请简洁明确地回答，不要其他文字。"""
        
        # 如果有evidence_target，添加上下文
        if evidence_target:
            context = f"""
注意：请重点关注图像中的{evidence_target}区域。

"""
            return base_prompt + context + format_instruction
        else:
            return base_prompt + format_instruction
    
    def _parse_vlm_response(self, response: str, answer_type: str) -> str:
        """
        解析VLM响应（根据answer_type格式化）
        
        Args:
            response: VLM原始响应
            answer_type: 答案类型（"binary", "ternary", "count", "reasoning", "text"）
        
        Returns:
            格式化后的答案
        """
        if not response:
            return "无法判断"
        
        response = response.strip()
        
        if answer_type == "binary":
            # 二元判断：提取"是"/"否"
            response_lower = response.lower()
            if "是" in response or "yes" in response_lower or "true" in response_lower:
                return "是"
            elif "否" in response or "no" in response_lower or "false" in response_lower:
                return "否"
            else:
                return response  # 返回原始响应
        elif answer_type == "ternary":
            # 三元判断：返回原始响应（应该是选项之一）
            return response
        elif answer_type == "count":
            # 计数：提取数字
            import re
            numbers = re.findall(r'\d+', response)
            if numbers:
                return numbers[0]  # 返回第一个数字
            else:
                return response  # 返回原始响应
        elif answer_type == "reasoning":
            # 轻推理：返回原始响应（一句话描述）
            return response
        elif answer_type == "text":
            # 文本提取：返回原始响应（提取的文本）
            return response
        else:
            # 默认：返回原始响应
            return response
    
    def run(self, ctx: StageContext) -> bool:
        """
        执行C3阶段（兼容旧接口）
        
        Returns:
            bool: True=成功，False=失败
        """
        start = time.monotonic()
        last_heartbeat = start
        tick_count = 0
        
        while time.monotonic() - start < ctx.config.c3.timeout_s:
            now = time.monotonic()
            dt = 0.1  # 10Hz
            
            result = self.tick(ctx, dt)
            
            if result == StageResult.PASS:
                logger.info("C3: Execute完成")
                return True
            elif result == StageResult.LOST:
                logger.warning("C3: 检测丢失，返回失败")
                return False
            elif result == StageResult.FAIL:
                logger.error("C3: 执行失败")
                return False
            # RUNNING继续循环
            
            # 心跳日志（每1秒一次）
            if now - last_heartbeat >= 1.0:
                height_agl = ctx.controller.get_height_agl()
                yaw_rad = ctx.controller.get_body_yaw_rad()
                yaw_deg = math.degrees(yaw_rad) if yaw_rad is not None else 0.0
                height_val = height_agl if height_agl is not None else 0.0
                logger.info(
                    f"Heartbeat C3 tick={tick_count} yaw_deg={yaw_deg:.1f} "
                    f"height={height_val:.2f} cmd=execute"
                )
                last_heartbeat = now
            
            tick_count += 1
            time.sleep(0.1)
        
        logger.warning("C3: 超时")
        return False
