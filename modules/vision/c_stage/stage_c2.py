"""
C2阶段：Quality Gate + Visual Servoing（质量门槛 + 高频视觉伺服）

正确设计：
- 目标：把观测质量推到可拍/可检视：中心对齐 + 面积(area)合格 + 高度在安全区间
- 高频闭环（10Hz tick）由YOLO驱动，VLM只能低频裁判（>=3s一次，异步，不阻塞）
- 行为：
  - 根据target_bbox的中心偏差ex做小幅yaw修正（软实时，不用阻塞rotate）
  - 根据area_ratio调高度（太小->下降，太大->上升），且高度必须保持在[height_min,height_max]
  - 连续stable_frames_needed帧满足质量门槛 => PASS
- 输出：state.quality_ok_frames累计稳定帧，PASS后进入C3

❌ 禁止：C2不包含spiral search / active search
"""

import math
import time
from typing import Optional
from .types import StageContext, StageResult
from .utils import get_det_name  # 🔥 DetectionAdapter统一
from utils.logger import get_logger

logger = get_logger()


def compute_iou(bbox1: list, bbox2: list) -> float:
    """
    计算两个bbox的IoU（Intersection over Union）
    
    Args:
        bbox1, bbox2: [x1, y1, x2, y2]
    
    Returns:
        IoU值（0-1之间）
    """
    if not bbox1 or not bbox2 or len(bbox1) != 4 or len(bbox2) != 4:
        return 0.0
    
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # 计算交集
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    inter_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # 计算并集
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area


class C2Stage:
    """C2阶段：Quality Gate + Visual Servoing"""
    
    def __init__(self):
        self.pending_vlm = None
        self.last_vlm_time = 0.0
        # 🔥 ESCAPE状态机
        self.escape_state = "NORMAL"  # NORMAL / ESCAPE
        self.escape_start_ts = None
        self.escape_yaw_lock = None  # ESCAPE时锁定的yaw
        self.escape_action_duration = 0.6  # 每个ESCAPE动作持续时间
        self.escape_round = 0  # ESCAPE轮次
        self.iou_zero_count = 0  # iou==0连续计数
        self.last_good_evidence_ts = None  # 最后一次检测到evidence的时间戳
    
    def tick(self, ctx: StageContext, dt: float) -> StageResult:
        """
        执行C2阶段一个tick（10Hz，快速返回，不阻塞）
        
        P0-1：禁止阻塞rotate_to_yaw，使用move_by_velocity_z_with_yaw
        P0-2：高度控制必须封装NED符号（使用ascend/descend）
        P0-3：丢失硬切断
        P0-6：VLM低频异步（>=3s一次，不阻塞）
        
        Args:
            ctx: 阶段上下文
            dt: 时间步长（秒，通常0.1s）
        
        Returns:
            StageResult: RUNNING / PASS / LOST / FAIL
        """
        now = time.monotonic()
        
        # P0-3：丢失硬切断
        if ctx.state.last_detection_ts is not None:
            elapsed = now - ctx.state.last_detection_ts
            if elapsed > ctx.config.c2.detection_lost_timeout:
                logger.warning(f"C2检测丢失（{elapsed:.1f}s > {ctx.config.c2.detection_lost_timeout:.1f}s），返回LOST")
                ctx.state.quality_ok_frames = 0
                return StageResult.LOST
        
        # 检查是否有target_bbox
        if ctx.state.target_bbox is None:
            logger.warning("C2: 没有target_bbox，无法进行视觉伺服，返回LOST")
            return StageResult.LOST
        
        # P0-4修复：使用detector一次抓图+推理，禁止Stage直接get_rgb_image
        camera = ctx.state.best_camera or "front"
        # 🔥 修复：C2阶段检测目标应该是semantic_target对应的检测类别
        # 如果semantic_target是evidence_target（如"license_plate"），应该检测对应的semantic_target（如"car"）
        detection_target = ctx.semantic_target
        # 如果semantic_target看起来像是evidence_target（包含plate/license等），尝试从task_intent推断detection_target
        if ctx.task_intent == "inspect_license_plate" and "plate" in ctx.semantic_target.lower():
            # 检查车牌任务，应该检测car而不是license_plate
            detection_target = "car"
            logger.debug(f"C2: 检查车牌任务，检测目标从'{ctx.semantic_target}'调整为'{detection_target}'")

        detection = ctx.detector.detect_from_camera(ctx.controller, camera, detection_target)
        
        if detection and detection.get("confidence", 0.0) >= 0.1:
            ctx.state.last_detection_ts = now
            
            # 🔥 修复：bbox选择使用IoU跟踪（避免多目标导致z突变）
            # 如果检测到多个bbox，选择与上一帧IoU最大的
            dets = detection.get("bbox_list", [])
            if not dets:
                # 单个检测结果，包装成列表
                dets = [{
                    "bbox": detection.get("bbox", []),
                    "confidence": detection.get("confidence", 0.0)
                }]
            
            # 选择最佳bbox（使用IoU跟踪）
            best_det = None
            best_score = -1.0
            last_bbox = ctx.state.target_bbox
            
            for det in dets:
                bbox = det.get("bbox", [])
                if len(bbox) != 4:
                    continue
                
                conf = det.get("confidence", 0.0)
                # 计算IoU（如果有上一帧bbox）
                iou = compute_iou(bbox, last_bbox) if last_bbox else 0.0
                # 打分：0.6 * conf + 0.4 * IoU
                score = 0.6 * conf + 0.4 * iou
                
                if score > best_score:
                    best_score = score
                    best_det = det
            
            # 如果IoU太小（<0.2），不换框（保持上一帧或进入LOST）
            iou_value = 0.0
            if last_bbox and best_det:
                best_bbox = best_det.get("bbox", [])
                if len(best_bbox) == 4:
                    iou_value = compute_iou(best_bbox, last_bbox)
                    if iou_value < 0.2:
                        logger.warning(f"C2: IoU太小（{iou_value:.3f} < 0.2），保持上一帧bbox")
                        # 使用上一帧bbox，但更新detection的其他信息
                        best_det = detection
                        best_det["bbox"] = last_bbox
            
            # 🔥 修复：iou==0连续>=5帧时清空prev_bbox并触发ESCAPE
            if iou_value == 0.0:
                self.iou_zero_count += 1
                if self.iou_zero_count >= 5:
                    logger.warning(f"C2: IoU==0连续{self.iou_zero_count}帧，清空prev_bbox并触发ESCAPE")
                    ctx.state.target_bbox = None  # 清空prev_bbox
                    self.iou_zero_count = 0
                    # 触发ESCAPE（会在后面检查）
            else:
                self.iou_zero_count = 0  # 重置计数
            
            if best_det:
                ctx.state.target_bbox = best_det["bbox"]
                detection = best_det  # 更新detection为最佳选择
            
            # 计算质量指标
            x1, y1, x2, y2 = ctx.state.target_bbox
            # 🔥 修复：从detection获取图像，或从controller获取图像尺寸
            if detection.get("_img") is not None:
                image = detection["_img"]
                img_h, img_w = image.shape[:2]
            else:
                # 如果detection中没有图像，从controller获取图像尺寸
                image = ctx.controller.get_rgb_image(camera)
                if image is not None:
                    img_h, img_w = image.shape[:2]
                else:
                    # 如果无法获取图像，使用默认尺寸（AirSim默认640x480）
                    img_w, img_h = 640, 480
            bbox_center_x = (x1 + x2) / 2.0
            bbox_center_y = (y1 + y2) / 2.0
            img_center_x = img_w / 2.0
            img_center_y = img_h / 2.0
            
            # 中心偏差（归一化）
            ex = (bbox_center_x - img_center_x) / img_w
            ey = (bbox_center_y - img_center_y) / img_h
            ctx.state.center_error_ex = ex
            
            # area ratio
            bbox_area = (x2 - x1) * (y2 - y1)
            img_area = img_w * img_h
            area_ratio = bbox_area / img_area
            ctx.state.current_area_ratio = area_ratio
            
            # 🔥 修复：area EMA平滑（避免控高抖动）
            if ctx.state.area_ema is None:
                ctx.state.area_ema = area_ratio
            else:
                ctx.state.area_ema = 0.8 * ctx.state.area_ema + 0.2 * area_ratio
            
            # 🔥 修复：使用NED z坐标计算高度，不依赖get_height_agl()
            pos = ctx.controller.get_position_ned()
            if not pos:
                return StageResult.RUNNING
            _, _, current_z_ned = pos
            h_cur = -current_z_ned  # NED坐标系，z为负值，取负得到高度
            
            # 🔥 修复4：C2质量门槛必须是联合判定+滞回
            # 滞回区间：避免上下抖动
            area_hysteresis_low = ctx.config.c2.target_area_min * 0.9
            area_hysteresis_high = ctx.config.c2.target_area_max * 1.1
            
            center_ok = abs(ex) <= ctx.config.c2.center_deadzone
            # 🔥 修复：使用area_ema而不是area_ratio（避免抖动）
            area_ok = area_hysteresis_low <= ctx.state.area_ema <= area_hysteresis_high  # 使用滞回区间和EMA
            height_ok = ctx.config.c2.height_min_m <= h_cur <= ctx.config.c2.height_max_m
            
            # 🔥 硬点1修复：C2每个tick只能发1条控制指令
            # 🔥 send_move_once机制：确保每个tick最多1条move命令
            moved_this_tick = False
            
            def send_move_once(vx_body, vy_body, z_target_ned, yaw_target_rad, duration):
                """统一move调用函数，确保每个tick最多1条move命令"""
                nonlocal moved_this_tick
                if moved_this_tick:
                    logger.warning("C2: 已发送move，跳过第二次调用（每tick最多1条move命令）")
                    return
                # 检查lease
                if hasattr(ctx.controller, 'lease_owner') and ctx.controller.lease_owner != "CStageNew":
                    # 释放并获取lease
                    if hasattr(ctx.controller, 'release_lease'):
                        ctx.controller.release_lease()
                    if hasattr(ctx.controller, 'acquire_lease'):
                        ctx.controller.acquire_lease("CStageNew", ttl=300.0)
                # 发送move
                if hasattr(ctx.controller, 'move_by_velocity_z_body_frame'):
                    ctx.controller.move_by_velocity_z_body_frame(
                        vx_body, vy_body, z_target_ned, yaw_target_rad, duration
                    )
                else:
                    # Fallback: 使用NED转换
                    vx_ned = vx_body * math.cos(yaw_target_rad) - vy_body * math.sin(yaw_target_rad)
                    vy_ned = vx_body * math.sin(yaw_target_rad) + vy_body * math.cos(yaw_target_rad)
                    ctx.controller.move_by_velocity_z_with_yaw(
                        vx_ned, vy_ned, z_target_ned, yaw_target_rad, duration
                    )
                moved_this_tick = True
                logger.debug(f"C2: 发送move命令 (tick内第1次)")
            
            current_yaw_rad = ctx.controller.get_body_yaw_rad()
            
            # 🔥 P0修复：分阶段控制逻辑 - 大偏差也保留平移，避免锁死
            # 坐标系：使用BodyFrame（机体系），避免yaw旋转导致的坐标系转换问题
            
            # 计算BodyFrame速度（vx_body, vy_body）
            # 对于front视角：图像x偏差（ex）-> 机体系y速度（vy_body，右侧为正）
            # ex>0（目标在图像右侧）-> 需要向左平移 -> vy_body<0（理论符号）
            vx_body = 0.0  # 默认0，后面根据area和相机类型计算
            vy_body = 0.0
            yaw_correction_rad = 0.0
            
            # 🔥 P0门控：距离闭环只交给正确的目标（plate），否则别动vx
            # 🔥 最小契约接入：从C1传递的state读取任务意图（优先读state，避免硬编码）
            intent = getattr(ctx.state, "task_intent", None)
            evidence = getattr(ctx.state, "evidence_target", None)
            
            # 🔥 提前计算h_ref（用于MODE A日志）
            from .stage_unified_servo import get_recommended_height
            if ctx.state.recommended_height is not None:
                h_ref = ctx.state.recommended_height
            else:
                # 临时计算h_ref（用于日志），后续会重新计算
                if evidence in ("license_plate", "plate"):
                    h_ref, _, _ = get_recommended_height("license_plate")
                else:
                    h_ref, _, _ = get_recommended_height(ctx.semantic_target)
            
            # 判断任务是否想要plate
            want_plate = (intent == "inspect_license_plate") or (evidence in ("license_plate", "plate"))
            if not want_plate:
                # 回退：如果state没有，用semantic_target判断（兼容旧逻辑）
                # 🔥 修复：不要错误地将"检测轮胎"等任务推断为want_plate
                semantic_target_lower = ctx.semantic_target.lower()
                evidence_lower = evidence.lower() if evidence else ""
                # 只有当evidence明确是plate，或者semantic_target明确包含plate/license时，才推断为want_plate
                if "plate" in evidence_lower or "license" in evidence_lower:
                    want_plate = True
                    logger.debug(f"C2: 从evidence='{evidence}'推断任务=查看车牌")
                elif ("plate" in semantic_target_lower) or ("license" in semantic_target_lower):
                    want_plate = True
                    logger.debug(f"C2: 从semantic_target='{ctx.semantic_target}'推断任务=查看车牌")
                # 🔥 不再错误地将"car"推断为want_plate（因为可能是检测轮胎等其他任务）
            
            # 🔥 DetectionAdapter统一：使用get_det_name()获取检测语义名
            det_name = get_det_name(detection)
            detected_class = det_name  # 统一使用det_name
            
            # 判断是否检测到plate（使用统一的det_name）
            has_plate = ("plate" in det_name) or ("license" in det_name)
            
            # 🔥 判断是否检测到evidence_target
            has_evidence = False
            if evidence:
                evidence_lower = evidence.lower()
                if "plate" in evidence_lower or "license" in evidence_lower:
                    # 检查车牌任务：evidence_target是车牌，但检测目标是车
                    # 所以has_evidence应该是检测到了车（detection_target）
                    has_evidence = det_name in ["car", "truck", "bus", "motorcycle", "vehicle"]
                    logger.debug(f"C2: 检查车牌任务，has_evidence={has_evidence}（检测到{det_name}）")
                elif "tire" in evidence_lower or "wheel" in evidence_lower:
                    has_evidence = ("tire" in det_name) or ("wheel" in det_name)
                else:
                    has_evidence = evidence_lower in det_name.lower()
            
            # 更新last_good_evidence_ts
            if has_evidence:
                self.last_good_evidence_ts = now
            
            # 🔥 两模式门控：MODE A (HOLD_FOR_PLATE) vs MODE B (PLATE_SERVO)
            # MODE A: 没看到车 → vx=0，只居中+保持高度，超时回C1
            # MODE B: 看到车 → 启用area→vx闭环（然后拍照让VLM检查车牌）
            plate_servo_mode = want_plate and has_evidence  # 🔥 修复：使用has_evidence而不是has_plate

            # 记录模式（用于日志）
            servo_mode_str = "PLATE_SERVO" if plate_servo_mode else ("HOLD_FOR_PLATE" if want_plate else "OTHER")
            
            logger.debug(
                f"🔥 P0门控: intent={intent}, evidence={evidence}, want_plate={want_plate}, "
                f"det_name={det_name}, has_evidence={has_evidence}, mode={servo_mode_str}"
            )
            
            # 🔥 P0修复1：平移符号自校验（第一次进入C2时）
            if not ctx.state.trans_sign_calibrated:
                # 保存初始ex和时间戳
                ctx.state.trans_calib_ex0 = ex
                ctx.state.trans_calib_ts = now
                ctx.state.trans_sign_calibrated = True  # 标记为已开始校准
                logger.debug(f"C2: 开始平移符号校准，初始ex={ex:.3f}")
            
            # 平移符号校准（0.3秒后检查）
            if ctx.state.trans_sign_calibrated and ctx.state.trans_calib_ts and (now - ctx.state.trans_calib_ts) > 0.3:
                if ctx.state.trans_calib_ex0 is not None:
                    # 检查ex是否变小
                    if abs(ex) > abs(ctx.state.trans_calib_ex0) * 1.1:  # ex变大了10%以上
                        # 符号错了，翻转
                        ctx.state.trans_sign = -ctx.state.trans_sign
                        logger.warning(f"C2: 平移符号翻转！ex从{ctx.state.trans_calib_ex0:.3f}变为{ex:.3f}，新符号={ctx.state.trans_sign}")
                    else:
                        logger.debug(f"C2: 平移符号校验通过，ex从{ctx.state.trans_calib_ex0:.3f}变为{ex:.3f}")
                    ctx.state.trans_calib_ex0 = None  # 清除，避免重复校验
            
            # 🔥 P0修复2：yaw符号自校验（第一次进入C2时，与平移符号校准并行）
            if not ctx.state.yaw_sign_calibrated:
                # 保存初始ex和时间戳
                ctx.state.yaw_calib_ex0 = ex
                ctx.state.yaw_calib_ts = now
                ctx.state.yaw_sign_calibrated = True  # 标记为已开始校准
                logger.debug(f"C2: 开始yaw符号校准，初始ex={ex:.3f}")
            
            # yaw符号校准（0.3秒后检查）
            if ctx.state.yaw_sign_calibrated and ctx.state.yaw_calib_ts and (now - ctx.state.yaw_calib_ts) > 0.3:
                if ctx.state.yaw_calib_ex0 is not None:
                    # 检查ex是否变小（yaw调整应该让ex减小）
                    if abs(ex) > abs(ctx.state.yaw_calib_ex0) * 1.1:  # ex变大了10%以上
                        # 符号错了，翻转
                        ctx.state.yaw_sign = -ctx.state.yaw_sign
                        logger.warning(f"C2: yaw符号翻转！ex从{ctx.state.yaw_calib_ex0:.3f}变为{ex:.3f}，新符号={ctx.state.yaw_sign}")
                    else:
                        logger.debug(f"C2: yaw符号校验通过，ex从{ctx.state.yaw_calib_ex0:.3f}变为{ex:.3f}")
                    ctx.state.yaw_calib_ex0 = None  # 清除，避免重复校验
            
            # 🔥 P0门控：front相机距离闭环用vx（由area误差驱动）
            # 规则R1：front/left/right/back相机 - 距离闭环用vx，z只保持推荐高度
            # 规则R2：downward相机 - 距离闭环用z，vx/vy做平面伺服
            # 🔥 P0关键：只有plate_servo_mode=True时才启用area→vx闭环
            
            import math
            area_min_used = ctx.config.c2.target_area_min
            area_max_used = ctx.config.c2.target_area_max
            
            # 🔥 ESCAPE状态机：检查是否需要进入ESCAPE
            should_enter_escape = False
            if self.escape_state == "NORMAL":
                # 触发条件1：has_evidence==False 且 (now - last_good_evidence_ts) > 0.6s
                if evidence and not has_evidence:
                    if self.last_good_evidence_ts is None or (now - self.last_good_evidence_ts) > 0.6:
                        should_enter_escape = True
                        logger.warning(f"C2: 触发ESCAPE条件1: has_evidence=False且丢失时间>0.6s")
                # 触发条件2：iou==0 连续 >=5 帧（已在上面处理，这里检查target_bbox是否为空）
                if ctx.state.target_bbox is None:
                    should_enter_escape = True
                    logger.warning(f"C2: 触发ESCAPE条件2: target_bbox为空（iou==0连续>=5帧）")
                # 触发条件3：camera in {left,right} 且 yaw在丢证据时仍持续漂移
                if camera in ("left", "right") and evidence and not has_evidence:
                    if ctx.state.yaw_lock_rad is not None:
                        yaw_drift = abs(current_yaw_rad - ctx.state.yaw_lock_rad)
                        if yaw_drift > math.radians(20):
                            should_enter_escape = True
                            logger.warning(f"C2: 触发ESCAPE条件3: camera={camera}且yaw漂移{math.degrees(yaw_drift):.1f}°>20°")
            
            # 进入ESCAPE状态
            if should_enter_escape and self.escape_state == "NORMAL":
                self.escape_state = "ESCAPE"
                self.escape_start_ts = now
                self.escape_yaw_lock = current_yaw_rad
                ctx.state.yaw_lock_rad = current_yaw_rad  # 锁定yaw
                self.escape_round = 0
                logger.warning(f"C2: 进入ESCAPE状态，锁定yaw={math.degrees(current_yaw_rad):.1f}°")
            
            # 🔥 优先处理：如果距离太近（area太大），无论什么视角都直接后退1-2米
            a = max(ctx.state.area_ema, 1e-6) if ctx.state.area_ema is not None else 1e-6  # 防止除零
            vx_body = 0.0  # 默认值
            vy_body = 0.0  # 默认值（初始化）
            
            # ESCAPE状态：横移优先，少后退
            if self.escape_state == "ESCAPE":
                # ESCAPE期间：vx_body=0，vy_body=±0.4
                vx_body = 0.0
                if camera == "right":
                    vy_body = +0.4
                elif camera == "left":
                    vy_body = -0.4
                elif camera == "front":
                    # 若有prev_bbox且cx<0.5则vy=-0.4，否则vy=+0.4；无bbox则左右交替
                    if ctx.state.target_bbox:
                        bbox_cx = (ctx.state.target_bbox[0] + ctx.state.target_bbox[2]) / 2.0 / img_w
                        vy_body = -0.4 if bbox_cx < 0.5 else +0.4
                    else:
                        # 左右交替（根据escape_round）
                        vy_body = +0.4 if (self.escape_round % 2 == 0) else -0.4
                else:
                    vy_body = 0.0
                
                # 检查ESCAPE动作是否完成（0.6s）
                if now - self.escape_start_ts >= self.escape_action_duration:
                    # 执行quick_scan重捕获
                    evidence_for_scan = getattr(ctx.state, "evidence_target", None)
                    best_camera = self._quick_scan_reacquire(ctx, evidence_for_scan, ctx.semantic_target)
                    if best_camera:
                        # 捕获成功，退出ESCAPE
                        logger.info(f"C2: ESCAPE重捕获成功，best_camera={best_camera}，退出ESCAPE")
                        self.escape_state = "NORMAL"
                        ctx.state.best_camera = best_camera
                        ctx.state.yaw_lock_rad = None  # 解锁yaw
                        self.escape_start_ts = None
                        self.escape_yaw_lock = None
                        self.last_good_evidence_ts = now  # 更新last_good_evidence_ts
                    else:
                        # 连续3轮仍失败：允许短暂后退0.3m
                        if self.escape_round >= 3:
                            logger.warning(f"C2: ESCAPE连续{self.escape_round}轮失败，短暂后退0.3m")
                            vx_body = -0.3
                            vy_body = 0.0
                            self.escape_round = 0  # 重置轮次
                        else:
                            self.escape_round += 1
                        # 继续ESCAPE循环
                        self.escape_start_ts = now
                # ESCAPE期间不进行正常的平移和yaw伺服（已设置vx_body和vy_body）
                # 跳过后续的平移和yaw计算
                skip_normal_servo = True
            elif a > 0.15:  # area太大，距离太近
                # 直接后退，保持当前高度（不要上升，否则又看不到了）
                vx_body = -0.8  # 后退速度（1-2米/秒）
                logger.warning(
                    f"🔥 距离太近(area={a:.4f} > 0.15)，直接后退(vx_body={vx_body:.2f}m/s)，保持当前高度"
                )
                skip_normal_servo = False
            elif camera != "downward" and plate_servo_mode:
                # ✅ 真正看到plate了：才用plate阈值做距离闭环（相对误差控制）
                area_min_used = ctx.config.c2.target_area_min
                area_max_used = ctx.config.c2.target_area_max
                
                if area_min_used <= a <= area_max_used:
                    # 距离合适，不调整
                    vx_body = 0.0
                elif a < area_min_used:
                    # plate太小：太远 → 前进
                    e = math.log(area_min_used / a)
                    k_a = 0.8  # 增益
                    v_max = 0.6  # 最大前向速度（m/s）
                    vx_body = min(v_max, k_a * e)  # 前进
                else:
                    # plate太大：太近 → 后退（但不会到这里，因为a>0.15已经在上面处理了）
                    e = math.log(a / area_max_used)
                    k_a = 0.8  # 增益
                    v_max = 0.6  # 最大前向速度（m/s）
                    vx_body = -min(v_max, k_a * e)  # 后退
                
                logger.debug(
                    f"🔥 P0-PLATE_SERVO: area_ema={a:.4f}, range=[{area_min_used:.4f}, {area_max_used:.4f}], "
                    f"vx_body={vx_body:.3f}"
                )
            elif camera != "downward" and want_plate and not has_evidence:
                # 🔥 MODE A (HOLD_FOR_PLATE)：没看到plate
                # 如果area太小，允许小幅前进来改善视角
                if area_ok is False and a < 0.01:  # area太小，允许小幅前进
                    vx_body = 0.3  # 小幅前进速度
                    logger.debug(
                        f"🔥 MODE A (HOLD_FOR_PLATE): 还没看到plate，但area太小({a:.4f} < 0.01)，"
                        f"允许小幅前进(vx_body={vx_body:.2f})来改善视角"
                    )
                else:
                    vx_body = 0.0  # 禁止距离闭环
                    logger.debug(
                        f"🔥 MODE A (HOLD_FOR_PLATE): 还没看到plate，vx_body=0（禁止area→vx闭环），"
                        f"只做居中+保持高度h_ref={h_ref:.2f}m"
                    )
                area_min_used = None
                area_max_used = None
                skip_normal_servo = False
            else:
                # downward相机或其他情况，vx_body保持0（已在上面初始化为0.0）
                skip_normal_servo = False
            
            # 🔥 修复：即使center_ok=True，如果area_ok=False，也应该继续平移来调整距离
            # 规则：
            # 1. 如果center_ok=False，根据ex计算平移速度（原有逻辑）
            # 2. 如果center_ok=True但area_ok=False，继续根据ex计算平移速度（但减小增益），保持微调
            # 3. 如果center_ok=True且area_ok=True，平移速度可以减小或为0（但保持微调能力）
            
            # ESCAPE期间跳过正常的平移和yaw伺服
            if not skip_normal_servo:
                if not center_ok:
                    # 🔥 P0修复3：分阶段控制 - 大偏差也保留平移，避免锁死
                    # 理论符号：ex>0（目标在右）-> 需要向左平移 -> vy_body<0（负号）
                    # 但用trans_sign做自校验兜底
                    ex_big = 0.10   # 降低阈值：从0.18降到0.10，避免锁死
                    ex_small = 0.03
                
                    if abs(ex) > ex_big:
                        # 大偏差：yaw主导，但保留平移（0.4倍），避免锁死
                        vy_body = ctx.state.trans_sign * (-ex) * ctx.config.c2.translation_gain * 0.4
                        max_v = ctx.config.c2.max_translation_velocity_mps * 0.4
                        vy_body = max(-max_v, min(max_v, vy_body))
                        yaw_correction_rad = ctx.state.yaw_sign * ex * ctx.config.c2.yaw_correction_gain * 1.0
                    elif abs(ex) > ex_small:
                        # 中等偏差：混合（平移0.7倍，yaw 0.6倍）
                        vy_body = ctx.state.trans_sign * (-ex) * ctx.config.c2.translation_gain * 0.7
                        max_v = ctx.config.c2.max_translation_velocity_mps * 0.7
                        vy_body = max(-max_v, min(max_v, vy_body))
                        yaw_correction_rad = ctx.state.yaw_sign * ex * ctx.config.c2.yaw_correction_gain * 0.6
                    else:
                        # 小偏差：只用平移
                        vy_body = ctx.state.trans_sign * (-ex) * ctx.config.c2.translation_gain
                        max_v = ctx.config.c2.max_translation_velocity_mps
                        vy_body = max(-max_v, min(max_v, vy_body))
                        yaw_correction_rad = 0.0  # 不修正yaw
                    
                    # 限制yaw修正速度（clamp）- 🔥 P0修复4：自适应上限
                    # 大偏差时允许更大的yaw速度，小偏差时限制更严格
                    adaptive_max_yaw_rate = min(0.3 + 1.0 * abs(ex), 1.2)  # 自适应：0.3~1.2 rad/s
                    max_yaw_step_rad = adaptive_max_yaw_rate * dt
                    yaw_correction_rad = max(-max_yaw_step_rad, min(max_yaw_step_rad, yaw_correction_rad))
                    target_yaw_rad = current_yaw_rad + yaw_correction_rad
                else:
                    # center_ok=True：中心已对齐，但可能还需要微调
                    # 🔥 修复：即使center_ok=True，如果area_ok=False，也应该继续平移来调整距离
                    # 但减小增益，避免过度调整
                    if not area_ok:
                        # area不在合理区间，继续根据ex计算平移速度（但减小增益）
                        # 这样可以保持微调，同时通过高度控制来调整距离
                        vy_body = ctx.state.trans_sign * (-ex) * ctx.config.c2.translation_gain * 0.3  # 减小增益到0.3倍
                        max_v = ctx.config.c2.max_translation_velocity_mps * 0.3
                        vy_body = max(-max_v, min(max_v, vy_body))
                        yaw_correction_rad = 0.0  # center_ok=True时，不修正yaw
                        target_yaw_rad = current_yaw_rad
                    else:
                        # center_ok=True且area_ok=True：质量已达标，保持微调能力
                        # 仍然根据ex计算平移速度（但进一步减小增益），保持微调
                        vy_body = ctx.state.trans_sign * (-ex) * ctx.config.c2.translation_gain * 0.2  # 进一步减小增益到0.2倍
                        max_v = ctx.config.c2.max_translation_velocity_mps * 0.2
                        vy_body = max(-max_v, min(max_v, vy_body))
                        yaw_correction_rad = 0.0  # center_ok=True时，不修正yaw
                        target_yaw_rad = current_yaw_rad
            else:
                # ESCAPE期间：保持当前yaw和vy_body（已在上面设置）
                yaw_correction_rad = 0.0
                target_yaw_rad = current_yaw_rad if self.escape_yaw_lock is None else self.escape_yaw_lock
            
            # 🔥 BodyFrame转NED（因为AirSim没有BodyFrame API，需要手动转换）
            # 机体系速度 [vx_body, vy_body] 转 NED速度 [vx_ned, vy_ned]
            # vx_ned = vx_body * cos(yaw) - vy_body * sin(yaw)
            # vy_ned = vx_body * sin(yaw) + vy_body * cos(yaw)
            import math
            vx_ned = vx_body * math.cos(current_yaw_rad) - vy_body * math.sin(current_yaw_rad)
            vy_ned = vx_body * math.sin(current_yaw_rad) + vy_body * math.cos(current_yaw_rad)
            
            # ============================================================
            # 🔥 P0-2修复：高度保护机制（只clamp Z，不禁止XY/yaw）
            # ============================================================
            # 规则：
            # 1. 退出阈值应该在height_min附近（略低），不是略高
            # 2. height_guard只clamp Z，不应该禁掉XY/yaw
            # 3. Z控制用clamp：h_cmd = max(height_min, h_desired)
            # 4. area控制：area大=太近/太低→上升；area小=太远/太高→下降
            # ============================================================
            
            hmin = ctx.config.c2.height_min_m
            hmax = ctx.config.c2.height_max_m
            enter_eps = 0.03   # 进入保护：低于 hmin-0.03 才进
            exit_eps = 0.005   # 退出保护：达到 hmin-0.005 就退（在height_min附近）
            
            enter_thr = hmin - enter_eps  # 例如：1.0 - 0.03 = 0.97m
            exit_thr = hmin - exit_eps    # 例如：1.0 - 0.005 = 0.995m
            
            # 初始化状态（如果不存在）
            if not hasattr(ctx.state, 'height_guard_active'):
                ctx.state.height_guard_active = False
            
            # 进入保护：h_cur < enter_thr
            if (not ctx.state.height_guard_active) and (h_cur < enter_thr):
                ctx.state.height_guard_active = True
                logger.warning(
                    f"🔥 P0-2: enter height_guard (h={h_cur:.4f} < enter_thr={enter_thr:.4f}, "
                    f"height_min={hmin:.4f})"
                )
            
            # 退出保护：h_cur >= exit_thr
            if ctx.state.height_guard_active and (h_cur >= exit_thr):
                ctx.state.height_guard_active = False
                logger.info(
                    f"✓ P0-2: exit height_guard (h={h_cur:.4f} >= exit_thr={exit_thr:.4f}, "
                    f"height_min={hmin:.4f})"
                )
            
            # ============================================================
            # 计算期望高度 h_desired
            # ============================================================
            # 🔥 MVP-3：front相机z只保持推荐高度，不做距离闭环
            # 规则R1：front/left/right/back相机 - z只保持推荐高度+安全clamp
            # 规则R2：downward相机 - z由area误差驱动（距离闭环）
            
            # 🔥 最小契约接入：优先从state读取推荐高度（C1已设置）
            # 如果之前已经计算过h_ref，这里重新计算tolerance和rate
            if ctx.state.recommended_height is not None:
                h_ref = ctx.state.recommended_height  # 使用state中的值
                # 如果没有单独设置tolerance和rate，使用默认值
                _, h_tol, h_rate = get_recommended_height(evidence if evidence else ctx.semantic_target)
            elif want_plate:
                h_ref, h_tol, h_rate = get_recommended_height("license_plate")  # 2.2m
            else:
                h_ref, h_tol, h_rate = get_recommended_height(ctx.semantic_target)
            
            # 🔥 修复：使用NED z坐标进行高度控制（增量式回归到h_ref）
            tracking_band = 0.3  # 跟踪带宽
            err = h_ref - h_cur  # 高度误差
            
            if camera == "downward":
                # downward相机：距离闭环用z（由area误差驱动）
                h_desired = h_cur  # 默认保持当前高度
                if not area_ok and plate_servo_mode:
                    # area不在合理区间，且是plate伺服模式，根据area调整高度
                    if ctx.state.area_ema > area_hysteresis_high:
                        # area太大（太近/太低），需要上升（远离）
                        h_desired = h_cur + ctx.config.c2.max_height_rate_mps * dt
                        h_desired = min(hmax, h_desired)  # 不超过height_max
                    elif ctx.state.area_ema < area_hysteresis_low:
                        # area太小（太远/太高），需要下降（靠近）
                        h_desired = h_cur - ctx.config.c2.max_height_rate_mps * dt
                        # 注意：这里不clamp，后面统一clamp到height_min
                elif h_cur > hmax:
                    # 高度超过上限，需要下降
                    h_desired = hmax
                # else: h_desired = h_cur（保持当前高度）
            else:
                # front/left/right/back相机：z只保持推荐高度+安全clamp
                # 🔥 修复：增量式回归到h_ref（tracking_band保留）
                if abs(err) <= tracking_band:
                    # 已在跟踪带宽内，保持当前高度
                    h_desired = h_cur
                    logger.debug(f"C2高度: 已在跟踪带宽内（|{h_cur:.2f}-{h_ref:.2f}|={abs(err):.2f}m ≤ {tracking_band:.2f}m），保持当前高度")
                else:
                    # 偏离超过跟踪带宽，增量式回归
                    step = max(-h_rate * dt, min(h_rate * dt, err))  # clamp到[-h_rate*dt, +h_rate*dt]
                    h_desired = h_cur + step
                    logger.debug(f"C2高度: 偏离h_ref太多（|{h_cur:.2f}-{h_ref:.2f}|={abs(err):.2f}m > {tracking_band:.2f}m），回归h_ref（step={step:.3f}m）")
                
                # 如果还没看到车，只保持推荐高度（不做area控制）
                if want_plate and not has_evidence:
                    logger.debug(f"🔥 P0门控: 还没看到plate，z只保持推荐高度h_ref={h_ref:.2f}m")
            
            # ============================================================
            # Z最终命令：永远不低于hmin（这才是"高度保护"的本体）
            # ============================================================
            h_cmd = max(hmin, h_desired)
            
            # 🔥 修复：使用NED z坐标计算target_z_ned
            # h_cmd = -z_target_ned，所以 z_target_ned = -h_cmd
            z_cmd = -h_cmd
            
            # 🔥 P0验收日志（每1秒输出一次）
            if not hasattr(self, '_last_height_log_ts') or now - self._last_height_log_ts >= 1.0:
                # 打印关键信息：want_plate, det_name, area_ema, area_range, vx_body, mode
                area_full = ctx.state.area_ema  # area_ema已经是全图比例
                area_range_str = f"[{area_min_used:.4f}, {area_max_used:.4f}]" if area_min_used is not None else "N/A"
                logger.info(
                    f"🔥 P0验收: want_plate={want_plate}, det_name={det_name}, "
                    f"has_evidence={has_evidence}, mode={servo_mode_str}, camera={camera}, "
                    f"area_ema={area_full:.4f}, area_range={area_range_str}, "
                    f"vx_body={vx_body:.3f}, vy_body={vy_body:.3f}, "
                    f"h_cur={h_cur:.4f}, h_cmd={h_cmd:.4f}, h_ref={h_ref:.2f}, err={err:.3f}, "
                    f"z_cur={current_z_ned:.3f}, z_cmd={z_cmd:.3f}, tracking_band={tracking_band:.2f}, "
                    f"guard_active={ctx.state.height_guard_active}, escape_state={self.escape_state}"
                )
                self._last_height_log_ts = now
            
            # 🔥 ESCAPE状态：锁定yaw
            if self.escape_state == "ESCAPE" and self.escape_yaw_lock is not None:
                target_yaw_rad = self.escape_yaw_lock  # ESCAPE期间不允许yaw伺服
            
            # 🔥 硬点1修复：只调用一次move（通过send_move_once机制）
            # 🔥 P0修复6：使用BodyFrame API（如果可用），避免NED旋转矩阵符号坑
            send_move_once(vx_body, vy_body, z_cmd, target_yaw_rad, duration=dt)
            
            # 🔥 P0修复7：详细日志（每1秒输出一次）
            if not hasattr(self, '_last_detail_log_ts') or now - self._last_detail_log_ts >= 1.0:
                # 计算NED速度（用于日志）
                vx_ned = vx_body * math.cos(current_yaw_rad) - vy_body * math.sin(current_yaw_rad)
                vy_ned = vx_body * math.sin(current_yaw_rad) + vy_body * math.cos(current_yaw_rad)
                logger.debug(
                    f"C2详细: ex={ex:.3f} ey={ey:.3f} "
                    f"vx_body={vx_body:.3f} vy_body={vy_body:.3f} "
                    f"vx_ned={vx_ned:.3f} vy_ned={vy_ned:.3f} "
                    f"z_cmd={z_cmd:.3f} current_z_ned={current_z_ned:.3f} "
                    f"h_cur={h_cur:.2f} area_ok={area_ok} height_ok={height_ok} center_ok={center_ok} "
                    f"trans_sign={ctx.state.trans_sign} yaw_sign={ctx.state.yaw_sign} "
                    f"escape_state={self.escape_state}"
                )
                self._last_detail_log_ts = now
            
            # 🔥 拍照触发逻辑（两策略）
            # 策略1：plate出现+居中+稳定帧（降低阈值，比如5帧）→ 立刻拍一张保底
            # 策略2：高度足够低+居中 → 直接拍照（保底策略）
            
            # 策略1：plate出现+居中+稳定帧（优先）
            if plate_servo_mode and center_ok:
                # plate已出现且居中，累计稳定帧（不要求area_ok，因为可能还在调整距离）
                plate_stable_frames_needed = 5  # 降低阈值：5帧即可
                if not hasattr(ctx.state, 'plate_stable_frames'):
                    ctx.state.plate_stable_frames = 0
                
                ctx.state.plate_stable_frames += 1
                if ctx.state.plate_stable_frames >= plate_stable_frames_needed:
                    # 🔥 C2→C3传递拍照计划（不要靠C3猜）
                    ctx.state.photo_camera = camera
                    ctx.state.photo_h1 = h_cur
                    ctx.state.photo_h2 = ctx.state.photo_height or 1.2  # 从state读取，默认1.2m
                    ctx.state.photo_need_plate = want_plate  # 只有plate任务才需要下探
                    logger.info(
                        f"C2: plate出现+居中+稳定{ctx.state.plate_stable_frames}帧，"
                        f"进入C3拍照（保底策略1：让VLM尝试识别车牌），"
                        f"拍照计划：h1={ctx.state.photo_h1:.2f}m, h2={ctx.state.photo_h2:.2f}m, need_plate={ctx.state.photo_need_plate}"
                    )
                    return StageResult.PASS
            else:
                # plate未出现或未居中，重置稳定帧计数
                if hasattr(ctx.state, 'plate_stable_frames'):
                    ctx.state.plate_stable_frames = 0

            # 策略2：高度足够低+居中（保底策略2）
            if want_plate and has_evidence and h_cur < 2.0 and center_ok:
                # 🔥 C2→C3传递拍照计划（不要靠C3猜）
                ctx.state.photo_camera = camera
                ctx.state.photo_h1 = h_cur
                ctx.state.photo_h2 = ctx.state.photo_height or 1.2  # 从state读取，默认1.2m
                ctx.state.photo_need_plate = want_plate  # 只有plate任务才需要下探
                logger.info(
                    f"C2: 高度足够低（{h_cur:.2f}m < 2.0m）且中心已对齐，"
                    f"直接进入C3拍照（保底策略2：让VLM尝试识别车牌），"
                    f"拍照计划：h1={ctx.state.photo_h1:.2f}m, h2={ctx.state.photo_h2:.2f}m, need_plate={ctx.state.photo_need_plate}"
                )
                return StageResult.PASS
            
            # 🔥 消融实验：跳过质量门控
            if ctx.config.ablation_no_quality_gate:
                # 只要有target_bbox就进入C3，不检查质量
                if ctx.state.target_bbox is not None:
                    logger.info("🔥 消融实验：跳过质量门控，直接进入C3（只要有检测）")
                    ctx.state.photo_camera = camera
                    ctx.state.photo_h1 = h_cur
                    ctx.state.photo_h2 = ctx.state.photo_height or 1.2  # 从state读取，默认1.2m
                    ctx.state.photo_need_plate = want_plate  # 只有plate任务才需要下探
                    logger.info(
                        f"C2: 消融实验跳过质量门控，进入C3，"
                        f"拍照计划：h1={ctx.state.photo_h1:.2f}m, h2={ctx.state.photo_h2:.2f}m, need_plate={ctx.state.photo_need_plate}"
                    )
                    return StageResult.PASS
                else:
                    # 没有检测，继续运行
                    return StageResult.RUNNING
            
            # 🔥 修复4：stable_frames的判定条件必须是联合条件
            # 稳定帧累计只能在同时满足时+1：
            # - abs(ex) < deadzone
            # - area in [amin,amax]（或滞回区间内）
            # - height in [hmin,hmax]
            # 任何一项不满足就归零
            if center_ok and area_ok and height_ok:
                ctx.state.quality_ok_frames += 1
                if ctx.state.quality_ok_frames >= ctx.config.c2.stable_frames_needed:
                    # 🔥 C2→C3传递拍照计划（不要靠C3猜）
                    ctx.state.photo_camera = camera
                    ctx.state.photo_h1 = h_cur
                    ctx.state.photo_h2 = ctx.state.photo_height or 1.2  # 从state读取，默认1.2m
                    ctx.state.photo_need_plate = want_plate  # 只有plate任务才需要下探
                    logger.info(
                        f"C2: 质量门槛通过（稳定{ctx.state.quality_ok_frames}帧），进入C3，"
                        f"拍照计划：h1={ctx.state.photo_h1:.2f}m, h2={ctx.state.photo_h2:.2f}m, need_plate={ctx.state.photo_need_plate}"
                    )
                    return StageResult.PASS
            else:
                ctx.state.quality_ok_frames = 0  # 任何一项不满足就归零
            
            # P0-6：VLM低频异步（>=3s一次，不阻塞）
            if now - self.last_vlm_time >= ctx.config.c2.vlm_dt:
                if detection.get("_roi") is not None:
                    self.pending_vlm = ctx.detector.vlm_verify_async(
                        detection["_roi"], ctx.semantic_target
                    )
                    self.last_vlm_time = now
            
            # 处理VLM结果（异步，不阻塞）
            if self.pending_vlm and hasattr(self.pending_vlm, 'done') and self.pending_vlm.done():
                try:
                    result = self.pending_vlm.result()
                    logger.debug(f"C2: VLM验证结果={result}")
                except Exception as e:
                    logger.debug(f"C2: VLM验证异常={e}")
                self.pending_vlm = None
        else:
            # 未检测到目标
            ctx.state.quality_ok_frames = 0
        
        return StageResult.RUNNING
    
    def _quick_scan_reacquire(self, ctx: StageContext, evidence_target: Optional[str], semantic_target: str) -> Optional[str]:
        """
        ESCAPE期间的quick_scan重捕获
        
        Args:
            ctx: 阶段上下文
            evidence_target: 证据目标（如license_plate）
            semantic_target: 语义目标（如car）
        
        Returns:
            best_camera: 能检测到目标的相机，如果都失败则返回None
        """
        cameras_to_scan = ["front", "right", "left", "downward"]
        best_camera = None
        best_score = 0.0
        
        for cam in cameras_to_scan:
            try:
                detection = ctx.detector.detect_from_camera(ctx.controller, cam, semantic_target)
                if detection and detection.get("confidence", 0.0) >= 0.1:
                    # 检查是否检测到evidence_target（优先）
                    det_name = get_det_name(detection)
                    has_evidence = False
                    if evidence_target:
                        evidence_lower = evidence_target.lower()
                        if "plate" in evidence_lower or "license" in evidence_lower:
                            has_evidence = ("plate" in det_name) or ("license" in det_name)
                        elif "tire" in evidence_lower or "wheel" in evidence_lower:
                            has_evidence = ("tire" in det_name) or ("wheel" in det_name)
                        else:
                            has_evidence = evidence_lower in det_name.lower()
                    
                    # 打分：检测到evidence_target优先，否则检测到servo_target/anchor
                    score = 2.0 if has_evidence else 1.0
                    score *= detection.get("confidence", 0.0)
                    
                    if score > best_score:
                        best_score = score
                        best_camera = cam
                        logger.debug(f"C2: quick_scan在{cam}相机检测到目标，score={score:.2f}")
            except Exception as e:
                logger.debug(f"C2: quick_scan在{cam}相机检测失败: {e}")
                continue
        
        if best_camera:
            logger.info(f"C2: quick_scan重捕获成功，best_camera={best_camera}，score={best_score:.2f}")
        else:
            logger.warning(f"C2: quick_scan重捕获失败，所有相机都未检测到目标")
        
        return best_camera
    
    def run(self, ctx: StageContext) -> tuple[bool, Optional[dict]]:
        """
        执行C2阶段（兼容旧接口）
        
        Returns:
            (success, detection): success=True表示通过质量门槛
        """
        start = time.monotonic()
        last_control = start
        last_heartbeat = start
        tick_count = 0
        
        while time.monotonic() - start < ctx.config.c2.timeout_s:
            now = time.monotonic()
            dt = ctx.config.c2.control_dt  # 10Hz
            
            # 控制tick（10Hz）
            if now - last_control >= dt:
                result = self.tick(ctx, dt)
                last_control = now
                
                if result == StageResult.PASS:
                    logger.info("C2: Quality Gate通过，进入C3")
                    return True, None
                elif result == StageResult.LOST:
                    logger.warning("C2: 检测丢失，返回失败")
                    return False, None
                elif result == StageResult.FAIL:
                    logger.error("C2: 执行失败")
                    return False, None
                # RUNNING继续循环
            
            # 心跳日志（每1秒一次）
            if now - last_heartbeat >= 1.0:
                pos = ctx.controller.get_position_ned()
                h_cur = -pos[2] if pos else 0.0
                yaw_rad = ctx.controller.get_body_yaw_rad()
                yaw_deg = math.degrees(yaw_rad) if yaw_rad is not None else 0.0
                height_val = h_cur
                ex = ctx.state.center_error_ex if ctx.state.center_error_ex is not None else 0.0
                area = ctx.state.current_area_ratio if ctx.state.current_area_ratio is not None else 0.0
                stable = ctx.state.quality_ok_frames
                last_det_age = (now - ctx.state.last_detection_ts) if ctx.state.last_detection_ts else 0.0
                logger.info(
                    f"Heartbeat C2 tick={tick_count} yaw_deg={yaw_deg:.1f} "
                    f"height={height_val:.2f} ex={ex:.3f} area={area:.4f} "
                    f"stable={stable}/{ctx.config.c2.stable_frames_needed} "
                    f"last_det_age={last_det_age:.2f} cmd=servo"
                )
                last_heartbeat = now
            
            tick_count += 1
            time.sleep(0.01)
        
        # 🔥 P0修复：超时后也要进入C3拍照（不管质量门槛是否通过）
        # 只要还有检测（不是完全丢失），就拍照传给VLM尝试
        now = time.monotonic()
        if ctx.state.last_detection_ts is not None:
            last_det_age = now - ctx.state.last_detection_ts
            if last_det_age < ctx.config.c2.detection_lost_timeout:
                # 还有检测（未完全丢失），进入C3拍照
                # 🔥 C2→C3传递拍照计划（不要靠C3猜）
                camera = ctx.state.best_camera or "front"
                pos = ctx.controller.get_position_ned()
                h_cur = -pos[2] if pos else 0.0
                ctx.state.photo_camera = camera
                ctx.state.photo_h1 = h_cur
                ctx.state.photo_h2 = ctx.state.photo_height or 1.2  # 从state读取，默认1.2m
                ctx.state.photo_need_plate = getattr(ctx.state, 'task_intent', None) == "inspect_license_plate"
                logger.warning(
                    f"C2: 超时（{ctx.config.c2.timeout_s:.1f}s），但仍有检测（last_det_age={last_det_age:.2f}s），"
                    f"进入C3拍照传给VLM尝试，"
                    f"拍照计划：h1={ctx.state.photo_h1:.2f}m, h2={ctx.state.photo_h2:.2f}m, need_plate={ctx.state.photo_need_plate}"
                )
                return True, None
            else:
                # 检测已丢失，回退C1
                logger.warning(
                    f"C2: 超时且检测丢失（last_det_age={last_det_age:.2f}s > {ctx.config.c2.detection_lost_timeout:.1f}s），"
                    f"回退C1"
                )
                return False, None
        else:
            # 从未检测到，回退C1
            logger.warning("C2: 超时且从未检测到目标，回退C1")
            return False, None
