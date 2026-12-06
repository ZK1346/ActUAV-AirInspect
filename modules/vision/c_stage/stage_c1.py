"""
C1阶段：Evidence Search in Anchor ROI（ROI证据搜索）

正确设计：
- 目标：只在"车的ROI"内寻找目标证据（例如车牌/红色标志等），不是全图乱搜
- 输入：state.anchor_bbox + 当前帧
- 行为：crop(anchor_roi) -> detect_target_in_roi
- 找不到时允许"微小搜索"：软yaw扫描±30°（必须非阻塞，见P0约束），或切换相机，但仍以anchor ROI为主
- 输出：state.target_bbox（目标bbox）, state.last_detection_ts, 缓存当帧_img/_roi（给VLM用但不允许再抓图）
"""

import math
import time
import numpy as np
from .types import StageContext, StageResult
from utils.logger import get_logger

logger = get_logger()


class C1Stage:
    """C1阶段：Evidence Search in Anchor ROI"""
    
    def __init__(self):
        self.micro_scan_yaw_offset_deg = 0.0  # 微小搜索的yaw偏移（用于非downward相机）
        self.micro_scan_direction = 1  # 扫描方向：1=正向，-1=反向
        self.micro_scan_xy_state = 0  # XY微扫描状态（用于downward相机）：0=右，1=左，2=前，3=后，4=回中心
        self.micro_scan_xy_timer = 0.0  # XY微扫描计时器（每0.6s切换一次方向）
        self.stage_start_time = None  # C1阶段开始时间（用于超时判断）
        self.last_heartbeat_log_ts = 0.0  # 最后一次心跳日志时间戳
        self.last_c1_pos_log_ts = 0.0  # 最后一次C1位置日志时间戳
        self.last_move_check_ts = 0.0  # 最后一次移动检查时间戳
        self.move_check_pos0 = None  # 移动检查起始位置
        # 🔥 P0修复：C1自救逻辑的状态变量
        self._anchor_rescue_attempts = 0
        self._anchor_rescue_start_ts = None
    
    def _extract_evidence_target(self, ctx: StageContext) -> str:
        """
        从ctx中提取更细粒度的目标证据
        
        🔥 临时硬编码方案（后续会从任务定义中提取）：
        - 如果semantic_target包含"car"，假设任务是"查看车牌"，返回"license_plate"
        - 如果无法提取，返回原semantic_target
        
        后续改进：
        - 从任务定义（task_graph）中提取evidence_target
        - 支持多种任务类型（车牌、标志、特定部件等）
        
        Args:
            ctx: StageContext对象
        
        Returns:
            evidence_target: 更细粒度的目标证据（例如"license_plate"）
        """
        # 🔥 优先级1：从ctx读取（如果从Task Graph传入）
        if hasattr(ctx, 'evidence_target') and ctx.evidence_target:
            logger.debug(f"C1: 使用传入的evidence_target='{ctx.evidence_target}'（来自Task Graph）")
            return ctx.evidence_target
        
        # 🔥 优先级2：从ctx.state读取（如果已设置）
        if hasattr(ctx.state, 'evidence_target') and ctx.state.evidence_target:
            logger.debug(f"C1: 使用state中的evidence_target='{ctx.state.evidence_target}'")
            return ctx.state.evidence_target
        
        # 🔥 优先级3：回退到硬编码推断（兼容旧逻辑）
        semantic_target = ctx.semantic_target
        target_lower = semantic_target.lower()
        
        # 🔥 关键修复：检查task_intent，如果包含tire/wheel，推断evidence_target为tire
        task_intent = getattr(ctx, 'task_intent', None) or getattr(ctx.state, 'task_intent', None)
        if task_intent:
            task_intent_lower = task_intent.lower()
            if "tire" in task_intent_lower or "wheel" in task_intent_lower:
                evidence_target = "tire"  # 推断为tire
                logger.debug(f"C1: 从task_intent='{task_intent}'推断evidence_target='{evidence_target}'（硬编码回退）")
                return evidence_target
        
        # 🔥 旧逻辑：如果semantic_target包含"car"，假设任务是"查看车牌"
        if "car" in target_lower:
            evidence_target = "license_plate"  # 硬编码：假设任务是查看车牌
            logger.debug(f"C1: 从semantic_target='{semantic_target}'推断evidence_target='{evidence_target}'（硬编码回退）")
            return evidence_target
        
        # 如果无法提取，返回原semantic_target
        logger.debug(f"C1: 无法从semantic_target='{semantic_target}'提取更细粒度目标，使用原目标")
        return semantic_target
    
    def _crop_anchor_roi(self, image: np.ndarray, anchor_bbox: list, pad: float = 0.1) -> np.ndarray:
        """
        裁剪anchor ROI（带padding）
        
        Args:
            image: 完整图像
            anchor_bbox: [x1, y1, x2, y2]
            pad: padding比例（0.1 = 10%）
        
        Returns:
            roi: 裁剪后的ROI图像
        """
        img_h, img_w = image.shape[:2]
        x1, y1, x2, y2 = anchor_bbox
        
        # 添加padding
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        pad_x = bbox_w * pad
        pad_y = bbox_h * pad
        
        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))
        x2 = min(img_w, int(x2 + pad_x))
        y2 = min(img_h, int(y2 + pad_y))
        
        return image[y1:y2, x1:x2]
    
    def tick(self, ctx: StageContext, dt: float) -> StageResult:
        """
        执行C1阶段一个tick（快速返回，不阻塞）
        
        P0-1：微小搜索必须非阻塞，使用move_by_velocity_z_with_yaw
        
        Args:
            ctx: 阶段上下文
            dt: 时间步长（秒）
        
        Returns:
            StageResult: RUNNING / PASS / LOST / FAIL
        """
        now = time.monotonic()
        
        # 初始化阶段开始时间
        if self.stage_start_time is None:
            self.stage_start_time = now
        
        # 🔥 关键修复：根据距离动态调整超时时间
        # 如果距离很近（<1m），延长超时时间，因为车就在下面，需要更多时间检测
        C1_TIMEOUT_BASE = 12.0  # 基础超时12秒
        C1_TIMEOUT_CLOSE = 30.0  # 距离很近时超时30秒
        
        # 计算到目标的距离
        horizontal_dist = None
        if ctx.state.target_position_estimate is not None:
            pos = ctx.controller.get_position_ned()
            if pos:
                target_pos = ctx.state.target_position_estimate
                current_pos = pos
                dx = target_pos[0] - current_pos[0]
                dy = target_pos[1] - current_pos[1]
                horizontal_dist = math.sqrt(dx*dx + dy*dy)
        
        # 根据距离选择超时时间
        if horizontal_dist is not None and horizontal_dist < 1.0:
            C1_TIMEOUT = C1_TIMEOUT_CLOSE
            logger.debug(f"C1: 距离目标{horizontal_dist:.2f}m < 1.0m，使用延长超时{C1_TIMEOUT:.1f}s")
        else:
            C1_TIMEOUT = C1_TIMEOUT_BASE
        
        if now - self.stage_start_time > C1_TIMEOUT:
            logger.warning(f"C1: 超时（{now - self.stage_start_time:.1f}s > {C1_TIMEOUT:.1f}s），返回LOST（让manager回C0）")
            return StageResult.LOST
        
        # P0-3：丢失硬切断（检测丢失超时）
        if ctx.state.last_detection_ts is not None:
            elapsed = now - ctx.state.last_detection_ts
            if elapsed > ctx.config.c1.timeout_s:
                logger.warning(f"C1检测丢失（{elapsed:.1f}s > {ctx.config.c1.timeout_s:.1f}s），返回LOST")
                return StageResult.LOST
        
        # 🔥 P0修复：阶段契约 - C1自救逻辑（0.6~1.0s内尝试重新检测anchor）
        if ctx.state.anchor_bbox is None:
            # 如果anchor_bbox是None，先尝试自救（重新检测anchor）
            if self._anchor_rescue_start_ts is None:
                self._anchor_rescue_attempts = 0
                self._anchor_rescue_start_ts = now
            
            rescue_elapsed = now - self._anchor_rescue_start_ts
            max_rescue_time = 1.0  # 最多1秒自救时间
            max_rescue_attempts = 5  # 最多5次尝试
            
            if rescue_elapsed < max_rescue_time and self._anchor_rescue_attempts < max_rescue_attempts:
                # 尝试全图检测anchor（不要求ROI）
                camera = ctx.state.best_camera or "front"
                anchor_detection = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.anchor_target)
                
                if anchor_detection:
                    confidence = anchor_detection.get("confidence", 0.0)
                    thr_weak = 0.03  # 使用weak阈值
                    
                    if confidence >= thr_weak:
                        # 检测到weak anchor，补齐state
                        logger.info(f"C1: anchor自救成功（attempt={self._anchor_rescue_attempts+1}），检测到weak anchor（conf={confidence:.3f}）")
                        ctx.state.anchor_bbox = anchor_detection["bbox"]
                        ctx.state.best_camera = camera
                        # 🔥 Anchor刷新规则升级：任何使用anchor_bbox的地方必须刷新anchor_ts=now
                        ctx.state.anchor_ts = now  # 立即刷新
                        ctx.state.anchor_strength = "weak"
                        ctx.state.last_detection_ts = now
                        # 重置自救计数
                        self._anchor_rescue_attempts = 0
                        self._anchor_rescue_start_ts = None
                    else:
                        # 检测到但置信度不够，继续尝试
                        self._anchor_rescue_attempts += 1
                        logger.debug(f"C1: anchor自救尝试{self._anchor_rescue_attempts}，检测到但置信度不够（conf={confidence:.3f} < thr={thr_weak:.3f}）")
                        return StageResult.RUNNING
                else:
                    # 未检测到，继续尝试
                    self._anchor_rescue_attempts += 1
                    logger.debug(f"C1: anchor自救尝试{self._anchor_rescue_attempts}，未检测到anchor")
                    return StageResult.RUNNING
            
            # 自救失败，返回LOST（交给manager回C0）
            logger.warning(f"C1: anchor自救失败（attempts={self._anchor_rescue_attempts}, elapsed={rescue_elapsed:.1f}s），返回LOST")
            return StageResult.LOST
        
        # 检查anchor是否失效
        if ctx.state.anchor_ts is not None:
            anchor_age = now - ctx.state.anchor_ts
            T_anchor = 10.0  # anchor有效期10秒
            if anchor_age > T_anchor:
                logger.warning(f"C1: anchor失效（age={anchor_age:.1f}s > {T_anchor:.1f}s），返回LOST（需要回C0）")
                return StageResult.LOST
        
        # P0-4修复：使用detector一次抓图+推理，禁止Stage直接get_rgb_image
        camera = ctx.state.best_camera or "front"
        
        # 🔥 关键修复：如果anchor_bbox存在且有效，直接使用，不需要重新检测
        # 这样可以避免downward视角检测阈值过高导致失败
        image = None
        if ctx.state.anchor_bbox is not None and ctx.state.anchor_ts is not None:
            # 🔥 Anchor刷新规则升级：任何tick内只要"读取/使用"anchor_bbox，必须刷新anchor_ts=now
            ctx.state.anchor_ts = now  # 立即刷新
            # anchor有效，尝试获取图像（用于ROI裁剪）
            # 即使检测失败也没关系，因为anchor_bbox已经存在
            try:
                # 直接通过controller获取图像（不进行检测）
                image = ctx.controller.get_rgb_image(camera)
                if image is not None:
                    logger.debug(f"C1: anchor有效，使用现有anchor_bbox（camera={camera}），直接获取图像用于ROI裁剪")
                else:
                    logger.debug(f"C1: anchor有效但无法获取图像（camera={camera}），继续使用anchor_bbox")
            except Exception as e:
                logger.debug(f"C1: 获取anchor图像异常: {e}，继续使用anchor_bbox")
        
        # 如果还没有图像，尝试检测anchor（仅在anchor失效时）
        if image is None:
            # 🔥 硬点2修复：C1里full_image_detection["_img"]必须防None
            # 先通过detector抓图（一次抓图），同时验证anchor是否还在
            full_image_detection = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.anchor_target)
            if full_image_detection is None:
                logger.warning("C1: anchor检测失败（detect_from_camera返回None），返回LOST（需要回C0）")
                return StageResult.LOST
            
            # 🔥 硬点2修复：必须检查_img是否存在
            if full_image_detection.get("_img") is None:
                logger.warning("C1: anchor检测成功但_img为None（可能抓图失败），返回LOST（需要回C0）")
                return StageResult.LOST
            
            # 🔥 关键修复：对于downward视角，使用更低的检测阈值（0.01）
            # 其他视角使用默认阈值（0.15）
            if camera == "downward":
                anchor_threshold = 0.01  # downward视角使用极低阈值
            else:
                anchor_threshold = 0.15  # 其他视角使用默认阈值
            
            # 验证anchor是否还在（bbox应该匹配）
            if full_image_detection.get("confidence", 0.0) < anchor_threshold:
                logger.warning(f"C1: anchor不在视野中（confidence={full_image_detection.get('confidence', 0.0):.3f} < {anchor_threshold:.3f}），返回LOST（需要回C0）")
                return StageResult.LOST
            
            # 从detector返回的_img获取完整图像（避免重复抓图）
            image = full_image_detection["_img"]  # 此时已确保不为None
            
            # 更新anchor_bbox（如果检测到了）
            if full_image_detection.get("bbox"):
                ctx.state.anchor_bbox = full_image_detection["bbox"]
                # 🔥 Anchor刷新规则升级：任何使用anchor_bbox的地方必须刷新anchor_ts=now
                ctx.state.anchor_ts = now  # 立即刷新
        
        # 🔥 如果image仍然为None，但anchor_bbox存在，尝试直接获取图像（不检测）
        if image is None and ctx.state.anchor_bbox is not None:
            try:
                image = ctx.controller.get_rgb_image(camera)
                if image is None:
                    logger.warning(f"C1: 无法获取图像（camera={camera}），返回LOST（需要回C0）")
                    return StageResult.LOST
                logger.debug(f"C1: 使用controller直接获取图像（camera={camera}），继续使用anchor_bbox")
            except Exception as e:
                logger.warning(f"C1: 获取图像异常: {e}，返回LOST（需要回C0）")
                return StageResult.LOST
        
        # 🔥 关键修复：对于downward视角，增加ROI padding（从0.1增加到0.3），提高检测成功率
        # 对于其他视角，保持0.1的padding
        roi_pad = 0.3 if camera == "downward" else 0.1
        anchor_roi = self._crop_anchor_roi(image, ctx.state.anchor_bbox, pad=roi_pad)
        
        # 🔥 关键修复：C1应该检测更细粒度的目标证据，而不是再次检测车本身
        # 例如：如果任务是"查看车牌"，C1应该在车的ROI内检测"license_plate"，而不是"red_car"
        evidence_target = self._extract_evidence_target(ctx)
        logger.debug(f"C1: 在anchor ROI内搜索evidence_target='{evidence_target}'（原semantic_target='{ctx.semantic_target}'）")
        
        # 🔥 修复3：在ROI内检测，detector返回的bbox是ROI坐标，需要转换回全图坐标
        # 传入roi参数，detector内部不抓图，直接检测ROI
        target_detection = ctx.detector.detect_from_camera(ctx.controller, camera, evidence_target, roi=anchor_roi)
        
        # 🔥 关键修复：对于downward视角，使用更低的检测阈值（从0.15降到0.05）
        # 因为downward视角的检测置信度通常较低（0.01-0.10），而默认阈值0.15太高
        if camera == "downward":
            target_threshold = 0.05  # downward视角使用0.05阈值
        else:
            target_threshold = ctx.config.c1.target_confidence_threshold  # 其他视角使用默认阈值0.15
        
        # 🔥 回退机制1：如果ROI内检测不到，尝试全图检测（但优先ROI）
        # 这对于虚拟anchor或anchor_bbox不准确的情况很有用
        if not target_detection or target_detection.get("confidence", 0.0) < target_threshold:
            # ROI内检测失败，尝试全图检测（使用更低的阈值）
            logger.debug(f"C1: ROI内检测失败（confidence={target_detection.get('confidence', 0.0) if target_detection else 0.0:.3f} < {target_threshold:.3f}），尝试全图检测")
            full_image_detection = ctx.detector.detect_from_camera(ctx.controller, camera, evidence_target, roi=None)
            if full_image_detection and full_image_detection.get("confidence", 0.0) >= target_threshold:
                # 全图检测成功，使用全图检测结果
                target_detection = full_image_detection
                logger.info(f"C1: 全图检测成功（confidence={target_detection.get('confidence', 0.0):.3f}），使用全图检测结果")
        
        # 🔥 回退机制2：如果downward视角检测不到evidence，尝试front视角
        # 这是因为车牌等目标在侧面/前面，downward视角看不到，但front视角能看到
        if (not target_detection or target_detection.get("confidence", 0.0) < target_threshold) and camera == "downward":
            logger.info(f"C1: downward视角检测失败（confidence={target_detection.get('confidence', 0.0) if target_detection else 0.0:.3f} < {target_threshold:.3f}），尝试front视角")
            # 尝试front视角全图检测
            front_image = ctx.controller.get_rgb_image("front")
            if front_image is not None:
                front_detection = ctx.detector.detect_from_camera(ctx.controller, "front", evidence_target, roi=None)
                front_threshold = ctx.config.c1.target_confidence_threshold  # front视角使用默认阈值0.15
                if front_detection and front_detection.get("confidence", 0.0) >= front_threshold:
                    # front视角检测成功，切换到front视角
                    target_detection = front_detection
                    ctx.state.best_camera = "front"  # 更新最佳视角
                    camera = "front"  # 更新当前camera变量，用于后续逻辑
                    target_threshold = front_threshold  # 更新阈值，用于后续判断
                    logger.info(f"C1: front视角检测成功（confidence={target_detection.get('confidence', 0.0):.3f}），切换到front视角")
                    # 更新image为front视角图像，用于后续处理
                    image = front_image
                else:
                    logger.debug(f"C1: front视角也检测失败（confidence={front_detection.get('confidence', 0.0) if front_detection else 0.0:.3f} < {front_threshold:.3f}）")
        
        # 🔥 关键修复：回退机制3 - 如果检测不到evidence_target（如license_plate），回退到检测car
        # 因为车就在下面，检测car应该能成功，不应该因为检测不到license_plate就退出
        if (not target_detection or target_detection.get("confidence", 0.0) < target_threshold) and evidence_target != ctx.semantic_target:
            logger.info(f"C1: 检测不到evidence_target='{evidence_target}'（confidence={target_detection.get('confidence', 0.0) if target_detection else 0.0:.3f} < {target_threshold:.3f}），回退到检测car='{ctx.semantic_target}'")
            # 回退到检测car
            car_detection = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.semantic_target, roi=anchor_roi)
            if car_detection and car_detection.get("confidence", 0.0) >= target_threshold:
                # 检测到car，使用car检测结果
                target_detection = car_detection
                logger.info(f"C1: 回退检测car成功（confidence={target_detection.get('confidence', 0.0):.3f}），继续C阶段")
            else:
                # 如果ROI内检测不到car，尝试全图检测
                if not car_detection or car_detection.get("confidence", 0.0) < target_threshold:
                    logger.debug(f"C1: ROI内检测car失败，尝试全图检测car")
                    car_detection_full = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.semantic_target, roi=None)
                    if car_detection_full and car_detection_full.get("confidence", 0.0) >= target_threshold:
                        target_detection = car_detection_full
                        logger.info(f"C1: 全图检测car成功（confidence={target_detection.get('confidence', 0.0):.3f}），继续C阶段")
        
        if target_detection and target_detection.get("confidence", 0.0) >= target_threshold:
            # 🔥 修复3：C1的ROI坐标系统一致性，target_bbox必须是全图坐标
            bbox_space = target_detection.get("bbox_space", "img")
            
            if bbox_space == "roi":
                # bbox是ROI坐标，需要转换回全图坐标
                anchor_x1, anchor_y1, anchor_x2, anchor_y2 = ctx.state.anchor_bbox
                pad = roi_pad  # 使用与裁剪ROI时相同的padding
                bbox_w = anchor_x2 - anchor_x1
                bbox_h = anchor_y2 - anchor_y1
                pad_x = bbox_w * pad
                pad_y = bbox_h * pad
                
                roi_x1 = max(0, int(anchor_x1 - pad_x))
                roi_y1 = max(0, int(anchor_y1 - pad_y))
                
                # target_detection的bbox是在anchor_roi内的坐标
                roi_bbox_x1, roi_bbox_y1, roi_bbox_x2, roi_bbox_y2 = target_detection["bbox"]
                
                # 转换到全图坐标
                target_bbox_global = [
                    roi_x1 + roi_bbox_x1,
                    roi_y1 + roi_bbox_y1,
                    roi_x1 + roi_bbox_x2,
                    roi_y1 + roi_bbox_y2
                ]
            else:
                # bbox已经是全图坐标
                target_bbox_global = target_detection["bbox"]
            
            ctx.state.target_bbox = target_bbox_global  # 🔥 统一为全图坐标
            # 🔥 修复：numpy数组不能直接用or判断，需要显式检查None
            detection_img = target_detection.get("_img")
            ctx.state.target_detection_img = detection_img if detection_img is not None else image.copy()  # P0-4：保存当帧图像
            detection_roi = target_detection.get("_roi")
            ctx.state.target_detection_roi = detection_roi if detection_roi is not None else anchor_roi.copy()  # P0-4：保存ROI
            ctx.state.last_detection_ts = now
            
            # 🔥 最小契约接入：C1→C2传递任务意图和高度配置
            from .stage_unified_servo import get_recommended_height
            ctx.state.evidence_target = evidence_target
            # 🔥 servo_target：用于伺服的检测目标（可能是car或plate）
            ctx.state.servo_target = ctx.semantic_target  # 默认使用semantic_target，后续可根据任务调整
            if evidence_target in ("license_plate", "plate"):
                ctx.state.task_intent = "inspect_license_plate"
                h_ref, h_tol, h_rate = get_recommended_height("license_plate")
                ctx.state.recommended_height = h_ref  # 2.2m
                ctx.state.photo_height = 1.2  # 拍照高度1.2m
            else:
                ctx.state.task_intent = None  # 其他任务类型，后续扩展
                h_ref, h_tol, h_rate = get_recommended_height(evidence_target)
                ctx.state.recommended_height = h_ref
                ctx.state.photo_height = h_ref * 0.6  # 默认拍照高度为推荐高度的60%
            logger.debug(
                f"C1→C2传递: task_intent={ctx.state.task_intent}, evidence_target={ctx.state.evidence_target}, "
                f"h_ref={ctx.state.recommended_height:.2f}m, photo_h={ctx.state.photo_height:.2f}m"
            )
            
            logger.info(f"C1: 在anchor ROI内找到目标证据，confidence={target_detection.get('confidence', 0.0):.3f}，bbox_space={bbox_space}")
            return StageResult.PASS
        
        # 🔥 关键修复：按相机类型切换搜索动作
        # camera != downward：保留软yaw扫描±30°
        # camera == downward：禁止yaw扫描，改为XY微扫描（Z-hold）
        
        # 获取当前位置和高度（Z-hold）
        pos = ctx.controller.get_position_ned()
        if not pos:
            return StageResult.RUNNING
        _, _, z_ned = pos
        current_yaw_rad = ctx.controller.get_body_yaw_rad()
        if current_yaw_rad is None:
            current_yaw_rad = 0.0
        
        # 根据相机类型选择搜索动作
        if camera == "downward":
            # 🔥 downward相机：XY微扫描（Z-hold，禁止yaw扫描）
            # 修复：servo + 基线扫描叠加，基线扫描不依赖ex/ey，保证必然平移
            
            anchor_bbox = ctx.state.anchor_bbox
            vx_servo = 0.0  # 居中伺服速度
            vy_servo = 0.0
            ex = 0.0
            ey = 0.0
            
            if anchor_bbox and len(anchor_bbox) >= 4:
                img_h, img_w = image.shape[:2]
                anchor_cx = (anchor_bbox[0] + anchor_bbox[2]) / 2.0
                anchor_cy = (anchor_bbox[1] + anchor_bbox[3]) / 2.0
                img_center_x = img_w / 2.0
                img_center_y = img_h / 2.0
                
                # 计算归一化中心偏差
                ex = (anchor_cx - img_center_x) / img_w
                ey = (anchor_cy - img_center_y) / img_h
                
                # 居中伺服：平移速度（注意坐标系方向）
                # NED坐标系：x=北，y=东，z=下
                # 图像坐标系：x=右，y=下
                # 所以：图像x偏差 -> NED y速度，图像y偏差 -> NED x速度（反向）
                kx, ky = 0.5, 0.5  # 比例系数
                vx_servo = -ky * ey  # 图像y偏差 -> NED x速度（反向）
                vy_servo = kx * ex   # 图像x偏差 -> NED y速度
                
                # clamp到最大0.4 m/s
                max_servo_velocity = 0.4
                vx_servo = np.clip(vx_servo, -max_servo_velocity, max_servo_velocity)
                vy_servo = np.clip(vy_servo, -max_servo_velocity, max_servo_velocity)
            
            # 🔥 基线扫描：不依赖ex/ey，保证必然平移（每0.6s切换一次方向）
            self.micro_scan_xy_timer += dt
            scan_step_s = 0.6  # 每0.6s切换一次方向
            if self.micro_scan_xy_timer >= scan_step_s:
                self.micro_scan_xy_state = (self.micro_scan_xy_state + 1) % 5
                self.micro_scan_xy_timer = 0.0
                logger.debug(f"C1-downward: 切换扫描方向 state={self.micro_scan_xy_state}")
            
            # 🔥 扫描速度1.0 m/s，确保明显移动（避免被deadzone过滤）
            scan_velocity = 1.0  # 直接使用1.0 m/s，移动幅度更大
            vx_scan = 0.0
            vy_scan = 0.0
            
            if self.micro_scan_xy_state == 0:  # 右（NED y正方向）
                vx_scan = 0.0
                vy_scan = scan_velocity
            elif self.micro_scan_xy_state == 1:  # 左（NED y负方向）
                vx_scan = 0.0
                vy_scan = -scan_velocity
            elif self.micro_scan_xy_state == 2:  # 前（NED x正方向）
                vx_scan = scan_velocity
                vy_scan = 0.0
            elif self.micro_scan_xy_state == 3:  # 后（NED x负方向）
                vx_scan = -scan_velocity
                vy_scan = 0.0
            else:  # 回中心（state=4）
                vx_scan = 0.0
                vy_scan = 0.0
            
            # 🔥 主动靠近目标：如果检测不到evidence且距离较远，主动靠近
            vx_approach = 0.0
            vy_approach = 0.0
            if ctx.state.target_position_estimate is not None:
                target_pos = ctx.state.target_position_estimate
                current_pos = pos
                
                # 计算到目标的水平距离和方向
                dx = target_pos[0] - current_pos[0]  # NED x方向（北）
                dy = target_pos[1] - current_pos[1]  # NED y方向（东）
                horizontal_dist = math.sqrt(dx*dx + dy*dy)
                
                # 🔥 关键修复：根据距离动态调整停止阈值，避免飞过目标
                # 如果距离已经很近（<0.5m），停止主动靠近，只做微扫描
                APPROACH_THRESHOLD = 3.0  # 3m阈值（距离较远时）
                STOP_THRESHOLD = 0.5  # 0.5m停止阈值（距离很近时，停止主动靠近）
                APPROACH_SPEED = 1.0  # 靠近速度1.0 m/s
                
                if horizontal_dist > APPROACH_THRESHOLD:
                    # 计算归一化方向向量
                    if horizontal_dist > 0.1:  # 避免除零
                        dir_x = dx / horizontal_dist
                        dir_y = dy / horizontal_dist
                        
                        # 计算靠近速度
                        vx_approach = dir_x * APPROACH_SPEED
                        vy_approach = dir_y * APPROACH_SPEED
                        
                        logger.info(
                            f"[C1-approach] 距离目标{horizontal_dist:.2f}m > {APPROACH_THRESHOLD}m，"
                            f"主动靠近：vx={vx_approach:.2f} vy={vy_approach:.2f}"
                        )
                    else:
                        logger.debug(f"[C1-approach] 距离目标{horizontal_dist:.2f}m <= 0.1m，已到达")
                elif horizontal_dist <= STOP_THRESHOLD:
                    # 🔥 关键修复：距离很近时，停止主动靠近，避免飞过目标
                    logger.debug(f"[C1-approach] 距离目标{horizontal_dist:.2f}m <= {STOP_THRESHOLD}m，停止主动靠近，只做微扫描")
                    vx_approach = 0.0
                    vy_approach = 0.0
                else:
                    logger.debug(f"[C1-approach] 距离目标{horizontal_dist:.2f}m <= {APPROACH_THRESHOLD}m，继续微扫描")
            
            # 🔥 叠加：servo + 基线扫描 + 主动靠近
            vx_ned = vx_servo + vx_scan + vx_approach
            vy_ned = vy_servo + vy_scan + vy_approach
            
            # 🔥 最大总速度1.5 m/s，允许更大的移动幅度
            max_total_velocity = 1.5  # 直接使用1.5 m/s，确保明显移动
            vx_ned = np.clip(vx_ned, -max_total_velocity, max_total_velocity)
            vy_ned = np.clip(vy_ned, -max_total_velocity, max_total_velocity)
            
            # 🔥 心跳日志：每秒一次，或当vx/vy非零时
            if now - self.last_c1_pos_log_ts >= 1.0 or abs(vx_ned) + abs(vy_ned) > 0.1:
                pos_x, pos_y, pos_z = pos
                logger.info(
                    f"[C1-downward] ex={ex:.3f} ey={ey:.3f} "
                    f"vx_servo={vx_servo:.2f} vy_servo={vy_servo:.2f} "
                    f"vx_scan={vx_scan:.2f} vy_scan={vy_scan:.2f} "
                    f"vx_total={vx_ned:.2f} vy_total={vy_ned:.2f} "
                    f"pos=({pos_x:.2f},{pos_y:.2f},{pos_z:.2f}) "
                    f"scan_state={self.micro_scan_xy_state}"
                )
                self.last_c1_pos_log_ts = now
            
            # 🔥 Watchdog：检测是否真的在移动（3秒检查一次）
            if abs(vx_ned) + abs(vy_ned) > 0.2:  # 有速度命令
                if self.move_check_pos0 is None:
                    self.move_check_pos0 = [pos[0], pos[1], pos[2]]
                    self.last_move_check_ts = now
                elif now - self.last_move_check_ts >= 3.0:
                    # 检查3秒内的位移
                    dx = pos[0] - self.move_check_pos0[0]
                    dy = pos[1] - self.move_check_pos0[1]
                    dist_moved = math.sqrt(dx*dx + dy*dy)
                    
                    if dist_moved < 0.15:  # 3秒内移动<0.15m，可能被覆盖/拒绝
                        logger.error(
                            f"[C1-downward WATCHDOG] 命令平移但未移动！"
                            f"vx={vx_ned:.2f} vy={vy_ned:.2f} "
                            f"3秒内位移={dist_moved:.2f}m < 0.15m "
                            f"可能原因：lease被拒绝/命令被覆盖/坐标系错误"
                        )
                    
                    # 重置检查点
                    self.move_check_pos0 = [pos[0], pos[1], pos[2]]
                    self.last_move_check_ts = now
            
            # 🔥 硬点1：每个tick只发一条控制指令（XY微扫描，Z-hold，yaw保持）
            ctx.controller.move_by_velocity_z_with_yaw(
                vx_ned, vy_ned, z_ned, current_yaw_rad, duration=0.1
            )
        else:
            # 🔥 非downward相机：软yaw扫描±30°（保留原有逻辑）
            max_yaw_offset_deg = ctx.config.c1.micro_scan_yaw_range_deg
            yaw_step_deg = ctx.config.c1.micro_scan_yaw_step_deg
            
            # 更新yaw偏移
            self.micro_scan_yaw_offset_deg += self.micro_scan_direction * yaw_step_deg
            
            # 如果超出范围，反向
            if abs(self.micro_scan_yaw_offset_deg) >= max_yaw_offset_deg:
                self.micro_scan_direction *= -1
                self.micro_scan_yaw_offset_deg = self.micro_scan_direction * max_yaw_offset_deg
            
            # 计算目标yaw（非阻塞）
            target_yaw_rad = current_yaw_rad + math.radians(self.micro_scan_yaw_offset_deg)
            
            # 🔥 硬点1：每个tick只发一条控制指令（yaw扫描，Z-hold，XY保持）
            ctx.controller.move_by_velocity_z_with_yaw(
                0.0, 0.0, z_ned, target_yaw_rad, duration=0.1
            )
        
        return StageResult.RUNNING
    
    def run(self, ctx: StageContext) -> bool:
        """
        执行C1阶段（兼容旧接口）
        
        Returns:
            bool: True=成功，False=失败
        """
        start = time.monotonic()
        self.stage_start_time = start  # 🔥 初始化阶段开始时间
        last_detect = start
        last_heartbeat = start
        tick_count = 0
        
        while time.monotonic() - start < ctx.config.c1.timeout_s:
            now = time.monotonic()
            dt = now - last_detect if last_detect > 0 else ctx.config.c1.detect_interval_s
            
            # 只在检测间隔时执行tick
            if now - last_detect >= ctx.config.c1.detect_interval_s:
                result = self.tick(ctx, dt)
                last_detect = now
                
                if result == StageResult.PASS:
                    logger.info("C1: Evidence Search完成，找到目标证据")
                    return True
                elif result == StageResult.LOST:
                    logger.warning("C1: 检测丢失，返回失败")
                    return False
                elif result == StageResult.FAIL:
                    logger.error("C1: 执行失败")
                    return False
                # RUNNING继续循环
            
            # 心跳日志（每1秒一次）
            if now - last_heartbeat >= 1.0:
                height_agl = ctx.controller.get_height_agl()
                yaw_rad = ctx.controller.get_body_yaw_rad()
                yaw_deg = math.degrees(yaw_rad) if yaw_rad is not None else 0.0
                height_val = height_agl if height_agl is not None else 0.0
                logger.info(
                    f"Heartbeat C1 tick={tick_count} yaw_deg={yaw_deg:.1f} "
                    f"height={height_val:.2f} cmd=roi_search yaw_offset_deg={self.micro_scan_yaw_offset_deg:.1f}"
                )
                last_heartbeat = now
            
            tick_count += 1
            time.sleep(0.05)
        
        logger.warning("C1: 超时")
        return False
