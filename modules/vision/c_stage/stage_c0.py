"""
C0阶段：Anchor Stabilize（站对边 + 把车摆稳）

正确设计：
- 目标：把CAR（车）作为稳定大参照物，并把自己移动/转向到"车牌应该出现的那一边"
- 允许动作：大角度yaw、很小orbit/横移，但高度锁住（Z-hold，不在C0乱升降）
- 输出：state.anchor_bbox（车bbox）, state.side_hint（我在车前/后/左/右）, state.best_camera（用于稳定看到车的相机）
"""

import math
import time
from typing import Optional
from .types import StageContext, StageResult
from utils.logger import get_logger

logger = get_logger()


class C0Stage:
    """C0阶段：Anchor Stabilize"""
    
    def __init__(self):
        """初始化C0阶段实例变量（用于跟踪状态）"""
        self._start_ts: Optional[float] = None
        self._seen_frames: int = 0
        self._last_log_ts: float = 0.0
        # 🔥 P0修复：阶段契约 - 记录候选anchor（即使不达strong阈值）
        self._last_anchor_bbox: Optional[list] = None
        self._last_anchor_conf: float = 0.0
        self._last_anchor_cam: Optional[str] = None
    
    def _get_desired_side(self, semantic_target: str) -> Optional[str]:
        """
        根据任务语义确定desired_side（支持中英文）
        
        Args:
            semantic_target: 语义目标（例如"license_plate", "front_plate", "rear_plate", "查看车牌"）
        
        Returns:
            desired_side: 'front'|'rear'|None（None表示不需要特定侧）
        """
        target_lower = semantic_target.lower()
        
        # 中文支持：后/后部/尾部
        if "后" in semantic_target or "rear" in target_lower or "back" in target_lower or "tail" in target_lower:
            return "rear"
        # 中文支持：前/前部/头部
        elif "前" in semantic_target or "front" in target_lower or "head" in target_lower:
            return "front"
        # 中文支持：车牌/牌照（默认rear，因为车牌通常在车后）
        elif "车牌" in semantic_target or "牌照" in semantic_target or "plate" in target_lower or "license" in target_lower:
            return "rear"  # 🔥 修复：车牌默认rear（更合理）
        return None
    
    def _align_to_side(self, ctx: StageContext, desired_side: str, dt: float):
        """
        站对边：进行大角度yaw或小orbit
        
        P0-1：C0允许低频大转向（<=0.5Hz），可以使用rotate_to_yaw（带timeout）
        高度Z-hold锁住（C0不允许上下）
        """
        current_yaw_rad = ctx.controller.get_body_yaw_rad()
        pos = ctx.controller.get_position_ned()
        if not pos:
            return
        _, _, z_ned = pos
        
        # 根据desired_side计算目标yaw
        # 简化实现：如果当前在left/right，需要转到front/rear
        if desired_side == "front" and ctx.state.side_hint in ["left", "right", "rear"]:
            # 需要转到front：根据当前yaw计算
            target_yaw_rad = current_yaw_rad + math.radians(ctx.config.c0.max_yaw_step_deg)
        elif desired_side == "rear" and ctx.state.side_hint in ["left", "right", "front"]:
            # 需要转到rear：反向旋转
            target_yaw_rad = current_yaw_rad - math.radians(ctx.config.c0.max_yaw_step_deg)
        else:
            # 已经在正确侧，不需要调整
            return
        
        # 🔥 Part 3: Z-hold：获取当前位置z，保持高度（不允许改变高度）
        # 使用move_by_velocity_z_with_yaw（非阻塞，保持高度Z-hold）
        logger.info(f"[C0] Z-hold: use z_target_ned=current_z={z_ned:.2f} (align_to_side, yaw={math.degrees(target_yaw_rad):.1f}°)")
        ctx.controller.move_by_velocity_z_with_yaw(
            0.0, 0.0, z_ned, target_yaw_rad, duration=dt
        )
    
    def tick(self, ctx: StageContext, dt: float) -> StageResult:
        """
        执行C0阶段一个tick（快速返回，不阻塞）
        
        P0-1：高频循环中禁止阻塞rotate_to_yaw，但C0允许低频大转向（<=0.5Hz）
        
        Args:
            ctx: 阶段上下文
            dt: 时间步长（秒）
        
        Returns:
            StageResult: RUNNING / PASS / LOST / FAIL
        """
        now = time.monotonic()
        
        # ✅ 初始化开始时间（第一次tick时）
        if self._start_ts is None:
            self._start_ts = now
        
        elapsed = now - self._start_ts
        max_c0_time_s = 5.0  # 🔥 硬超时：5秒
        min_anchor_frames = 3  # 🔥 最小稳定帧：3帧
        
        # P0-3：丢失硬切断
        if ctx.state.last_detection_ts is not None:
            detection_elapsed = now - ctx.state.last_detection_ts
            if detection_elapsed > ctx.config.c0.timeout_s:
                logger.warning(f"C0检测丢失（{detection_elapsed:.1f}s > {ctx.config.c0.timeout_s:.1f}s），返回LOST")
                return StageResult.LOST
        
        # 🔥 关键修复：如果initial_state已经提供了anchor_bbox，直接使用，不需要重新检测
        # 这样可以避免检测阈值过高导致失败（特别是downward视角）
        if ctx.state.anchor_bbox is not None and ctx.state.anchor_ts is not None:
            # 已经有anchor_bbox，直接使用，不需要重新检测
            camera = ctx.state.best_camera or "front"
            logger.debug(f"C0: 使用B→C转换提供的anchor_bbox（camera={camera}），跳过重新检测")
            # 🔥 P0-3：规则A-1/A-2：anchor_ts表示"最后一次在C阶段确认过anchor的时刻"，不能继承B→C快照时间
            # 强制刷新anchor_ts=now，避免"刚进C阶段就过期"的荒谬情况
            ctx.state.anchor_ts = now
            ctx.state.anchor_strength = "strong"  # 使用B→C快照的anchor，标记为strong
            logger.debug(f"🔥 P0-3: 刷新anchor_ts={now:.2f}（使用B→C快照anchor_bbox，但时间戳刷新为当前时刻）")
            
            # 判断side_hint（根据camera和bbox位置）
            img = None
            try:
                # 尝试获取当前图像（用于判断side_hint）
                anchor_detection = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.anchor_target)
                if anchor_detection and anchor_detection.get("_img") is not None:
                    img = anchor_detection["_img"]
            except:
                pass
            
            if img is not None:
                img_h, img_w = img.shape[:2]
                x1, y1, x2, y2 = ctx.state.anchor_bbox
                bbox_center_x = (x1 + x2) / 2.0
                img_center_x = img_w / 2.0
                
                if bbox_center_x < img_center_x - img_w * 0.2:
                    ctx.state.side_hint = "left"
                elif bbox_center_x > img_center_x + img_w * 0.2:
                    ctx.state.side_hint = "right"
                else:
                    # 🔥 修复：根据camera正确设置side_hint
                    if camera == "front":
                        ctx.state.side_hint = "front"
                    elif camera == "back":
                        ctx.state.side_hint = "rear"
                    elif camera == "left":
                        ctx.state.side_hint = "left"
                    elif camera == "right":
                        ctx.state.side_hint = "right"
                    elif camera == "downward":
                        ctx.state.side_hint = "unknown"  # 🔥 修复：downward必须是unknown
                    else:
                        ctx.state.side_hint = "unknown"  # 🔥 修复：默认unknown而不是front
            else:
                # 🔥 修复：无法获取图像时，根据camera正确设置side_hint
                if camera == "front":
                    ctx.state.side_hint = "front"
                elif camera == "back":
                    ctx.state.side_hint = "rear"
                elif camera == "left":
                    ctx.state.side_hint = "left"
                elif camera == "right":
                    ctx.state.side_hint = "right"
                elif camera == "downward":
                    ctx.state.side_hint = "unknown"
                else:
                    ctx.state.side_hint = "unknown"  # 🔥 修复：默认unknown
            
            # 🔥 修复2：C0必须真正"站对边"，但只在能判定front/rear时才强制对齐
            desired_side = self._get_desired_side(ctx.semantic_target)
            
            # ✅ 关键修复：站对边判断只在desired_side和side_hint都在{front,rear}时才强制对齐
            if desired_side in ("front", "rear") and ctx.state.side_hint in ("front", "rear") and ctx.state.side_hint != desired_side:
                # 需要站对边：进行大角度yaw或小orbit
                self._align_to_side(ctx, desired_side, dt)
                logger.info(f"C0: 需要站到{desired_side}侧，当前在{ctx.state.side_hint}侧，进行对齐")
                return StageResult.RUNNING
            
            # ✅ 关键修复：如果side_hint不在{front,rear}，不阻塞PASS
            # 更新稳定帧计数
            self._seen_frames += 1
            
            # ✅ 关键日志（每1秒一次）
            if now - self._last_log_ts >= 1.0:
                logger.info(
                    f"C0: anchor ok conf=N/A thr=N/A cam={camera} side_hint={ctx.state.side_hint} "
                    f"desired={desired_side} seen={self._seen_frames} elapsed={elapsed:.1f}s"
                )
                self._last_log_ts = now
            
            # ✅ PASS条件：稳定帧数>=3 或 超时
            if self._seen_frames >= min_anchor_frames or elapsed >= max_c0_time_s:
                if elapsed >= max_c0_time_s:
                    logger.info(f"C0: 使用B→C转换提供的anchor_bbox，超时后直接PASS（elapsed={elapsed:.1f}s >= {max_c0_time_s:.1f}s）")
                else:
                    logger.info(f"C0: 使用B→C转换提供的anchor_bbox，side_hint={ctx.state.side_hint}, camera={camera}，已站对边（seen={self._seen_frames} >= {min_anchor_frames}）")
                return StageResult.PASS
            
            return StageResult.RUNNING
        
        # P0-4修复：使用detector一次抓图+推理，禁止Stage直接get_rgb_image
        camera = ctx.state.best_camera or "front"
        
        # 🔥 P0修复：阶段契约 - 定义strong/weak阈值和面积下限
        # downward视角的检测置信度通常较低（0.02-0.05），而默认阈值0.3太高
        if camera == "downward":
            thr_strong = 0.02  # downward视角使用0.02阈值
            thr_weak = 0.02  # weak阈值与strong相同
        else:
            # 非downward视角：strong=0.05, weak=0.03
            thr_strong = 0.05  # strong anchor阈值
            thr_weak = 0.03  # weak anchor阈值（超时PASS时使用）
        
        min_area_ratio = 0.01  # 🔥 P0修复：面积下限，避免小噪声框
        
        anchor_detection = ctx.detector.detect_from_camera(ctx.controller, camera, ctx.anchor_target)
        confidence = anchor_detection.get("confidence", 0.0) if anchor_detection else 0.0
        
        # 🔥 P0修复：每tick更新候选anchor（即使不达strong阈值），用于超时fallback
        if anchor_detection:
            bbox = anchor_detection.get("bbox")
            if bbox and len(bbox) == 4:
                # 计算面积比例
                img = anchor_detection.get("_img")
                if img is not None:
                    img_h, img_w = img.shape[:2]
                    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    img_area = img_w * img_h
                    area_ratio = bbox_area / img_area if img_area > 0 else 0.0
                    
                    # 只有面积足够大才记录为候选（避免小噪声框）
                    if area_ratio >= min_area_ratio:
                        self._last_anchor_bbox = bbox
                        self._last_anchor_conf = confidence
                        self._last_anchor_cam = camera
        
        if anchor_detection and confidence >= thr_strong:
            # 🔥 P0修复：找到strong anchor，正常设置state
            ctx.state.anchor_bbox = anchor_detection["bbox"]
            ctx.state.best_camera = camera
            ctx.state.last_detection_ts = now
            ctx.state.anchor_strength = "strong"  # 标记为strong
            # 🔥 Anchor刷新规则升级：任何使用anchor_bbox的地方必须刷新anchor_ts=now
            ctx.state.anchor_ts = now  # 立即刷新
            
            # ✅ 更新稳定帧计数
            self._seen_frames += 1
            
            # 判断side_hint（我在车的哪一边）
            # 根据bbox位置和camera判断
            x1, y1, x2, y2 = anchor_detection["bbox"]
            img = anchor_detection.get("_img")
            if img is not None:
                img_h, img_w = img.shape[:2]
                bbox_center_x = (x1 + x2) / 2.0
                img_center_x = img_w / 2.0
                
                if bbox_center_x < img_center_x - img_w * 0.2:
                    ctx.state.side_hint = "left"
                elif bbox_center_x > img_center_x + img_w * 0.2:
                    ctx.state.side_hint = "right"
                else:
                    # 🔥 修复：根据camera正确设置side_hint
                    if camera == "front":
                        ctx.state.side_hint = "front"
                    elif camera == "back":
                        ctx.state.side_hint = "rear"
                    elif camera == "left":
                        ctx.state.side_hint = "left"
                    elif camera == "right":
                        ctx.state.side_hint = "right"
                    elif camera == "downward":
                        ctx.state.side_hint = "unknown"
                    else:
                        ctx.state.side_hint = "unknown"
            else:
                # 🔥 修复：无法获取图像时，根据camera正确设置side_hint
                if camera == "front":
                    ctx.state.side_hint = "front"
                elif camera == "back":
                    ctx.state.side_hint = "rear"
                elif camera == "left":
                    ctx.state.side_hint = "left"
                elif camera == "right":
                    ctx.state.side_hint = "right"
                elif camera == "downward":
                    ctx.state.side_hint = "unknown"
                else:
                    ctx.state.side_hint = "unknown"
            
            # 🔥 修复2：C0必须真正"站对边"，但只在能判定front/rear时才强制对齐
            # 根据任务语义确定desired_side（例如"license_plate"通常需要front或rear）
            desired_side = self._get_desired_side(ctx.semantic_target)
            
            # ✅ 关键修复：站对边判断只在desired_side和side_hint都在{front,rear}时才强制对齐
            if desired_side in ("front", "rear") and ctx.state.side_hint in ("front", "rear") and ctx.state.side_hint != desired_side:
                # 需要站对边：进行大角度yaw或小orbit
                # C0允许低频大转向（<=0.5Hz），可以使用rotate_to_yaw（带timeout）
                # 这里简化实现：进行yaw调整
                self._align_to_side(ctx, desired_side, dt)
                logger.info(f"C0: 需要站到{desired_side}侧，当前在{ctx.state.side_hint}侧，进行对齐")
                # ✅ 重置稳定帧计数（因为需要对齐，还没稳定）
                self._seen_frames = 0
                return StageResult.RUNNING
            
            # ✅ 关键日志（每1秒一次）
            if now - self._last_log_ts >= 1.0:
                logger.info(
                    f"C0: anchor ok conf={confidence:.3f} thr={thr_strong:.3f} cam={camera} "
                    f"side_hint={ctx.state.side_hint} desired={desired_side} seen={self._seen_frames} elapsed={elapsed:.1f}s"
                )
                self._last_log_ts = now
            
            # ✅ PASS条件：稳定帧数>=3 或 超时
            if self._seen_frames >= min_anchor_frames or elapsed >= max_c0_time_s:
                if elapsed >= max_c0_time_s:
                    logger.info(f"C0: 找到anchor（车），超时后直接PASS（elapsed={elapsed:.1f}s >= {max_c0_time_s:.1f}s）")
                else:
                    logger.info(f"C0: 找到anchor（车），side_hint={ctx.state.side_hint}, camera={camera}，已站对边（seen={self._seen_frames} >= {min_anchor_frames}）")
                return StageResult.PASS
            
            return StageResult.RUNNING
        else:
            # ✅ 未找到anchor或置信度不够，重置稳定帧计数
            self._seen_frames = 0
            
            # ✅ 关键日志（每1秒一次）
            if now - self._last_log_ts >= 1.0:
                if anchor_detection:
                    logger.debug(f"C0: 检测到anchor但置信度不够，conf={confidence:.3f} < thr_strong={thr_strong:.3f} cam={camera} elapsed={elapsed:.1f}s")
                else:
                    logger.debug(f"C0: 未检测到anchor，cam={camera} elapsed={elapsed:.1f}s")
                self._last_log_ts = now
            
            # 🔥 P0修复：阶段契约 - 超时逻辑：只有有weak anchor才PASS，否则LOST
            # 规则：PASS = bbox已存在（铁律），不允许空PASS
            if elapsed >= max_c0_time_s:
                if self._last_anchor_bbox is not None and self._last_anchor_conf >= thr_weak:
                    # 有weak anchor，使用它补齐state，标记为weak
                    logger.warning(
                        f"C0: 超时后使用weak anchor PASS（elapsed={elapsed:.1f}s >= {max_c0_time_s:.1f}s），"
                        f"weak_anchor conf={self._last_anchor_conf:.3f} >= thr_weak={thr_weak:.3f}"
                    )
                    # 设置anchor_bbox（使用weak anchor）
                    ctx.state.anchor_bbox = self._last_anchor_bbox
                    ctx.state.best_camera = self._last_anchor_cam or camera
                    ctx.state.last_detection_ts = now
                    ctx.state.anchor_strength = "weak"  # 标记为weak
                    # 🔥 Anchor刷新规则升级：任何使用anchor_bbox的地方必须刷新anchor_ts=now
                    ctx.state.anchor_ts = now  # 立即刷新
                    # 设置side_hint（简化处理，使用camera）
                    if camera == "front":
                        ctx.state.side_hint = "front"
                    elif camera == "back":
                        ctx.state.side_hint = "rear"
                    elif camera == "left":
                        ctx.state.side_hint = "left"
                    elif camera == "right":
                        ctx.state.side_hint = "right"
                    elif camera == "downward":
                        ctx.state.side_hint = "unknown"
                    else:
                        ctx.state.side_hint = "unknown"
                    return StageResult.PASS
                else:
                    # 🔥 P0修复：没有anchor就别PASS，直接LOST（禁止空PASS）
                    logger.warning(
                        f"C0: 超时且无可用anchor（elapsed={elapsed:.1f}s >= {max_c0_time_s:.1f}s），"
                        f"返回LOST（禁止空PASS，阶段契约）"
                    )
                    return StageResult.LOST
        
        # 未找到anchor，尝试其他视角或进行小orbit
        # 这里简化实现：继续RUNNING
        return StageResult.RUNNING
    
    def run(self, ctx: StageContext) -> bool:
        """
        执行C0阶段（兼容旧接口）
        
        Returns:
            bool: True=成功，False=失败
        """
        start = time.monotonic()
        last_detect = start
        last_heartbeat = start
        tick_count = 0
        
        while time.monotonic() - start < ctx.config.c0.timeout_s:
            now = time.monotonic()
            dt = now - last_detect if last_detect > 0 else ctx.config.c0.detect_interval_s
            
            # 只在检测间隔时执行tick
            if now - last_detect >= ctx.config.c0.detect_interval_s:
                result = self.tick(ctx, dt)
                last_detect = now
                
                if result == StageResult.PASS:
                    logger.info("C0: Anchor Stabilize完成")
                    return True
                elif result == StageResult.LOST:
                    logger.warning("C0: 检测丢失，返回失败")
                    return False
                elif result == StageResult.FAIL:
                    logger.error("C0: 执行失败")
                    return False
                # RUNNING继续循环
            
            # 心跳日志（每1秒一次）
            if now - last_heartbeat >= 1.0:
                height_agl = ctx.controller.get_height_agl()
                yaw_rad = ctx.controller.get_body_yaw_rad()
                yaw_deg = math.degrees(yaw_rad) if yaw_rad is not None else 0.0
                height_val = height_agl if height_agl is not None else 0.0
                logger.info(
                    f"Heartbeat C0 tick={tick_count} yaw_deg={yaw_deg:.1f} "
                    f"height={height_val:.2f} cmd=anchor_stabilize"
                )
                last_heartbeat = now
            
            tick_count += 1
            time.sleep(0.05)
        
        logger.warning("C0: 超时")
        return False
