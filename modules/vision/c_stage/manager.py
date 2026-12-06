"""
C阶段管理器

正确设计：
- C0 = Anchor Stabilize（站对边 + 把车摆稳）
- C1 = Evidence Search in Anchor ROI（ROI证据搜索）
- C2 = Quality Gate + Visual Servoing（质量门槛 + 高频视觉伺服）
- C3 = Execute（执行与拍照）

状态机：
- start C0 -> C1 -> C2 -> C3
- 任一阶段返回LOST：优先回退到C1；若C1超时或无法恢复anchor，则回退C0
- total_timeout到 => FAIL

❌ 禁止：
- 禁止把C1定义成"仅front视角yaw对齐"
- 禁止把C2定义成"主动搜索spiral/yaw+高度扫描找目标"
- 禁止使用best_camera==front才进入C1的状态机
"""

import time
from typing import Optional, Tuple
from .types import CStageState, CStageConfig, StageContext, StageResult
from .stage_c0 import C0Stage
from .stage_c1 import C1Stage
from .stage_c2 import C2Stage
from .stage_c3 import C3Stage
from utils.logger import get_logger

logger = get_logger()


class CStageManager:
    """C阶段管理器（状态机）"""
    
    def __init__(self, controller, detector, config: Optional[CStageConfig] = None):
        """
        Args:
            controller: CStageController实例
            detector: Detector实例
            config: CStageConfig配置（可选）
        """
        self.controller = controller
        self.detector = detector
        self.config = config or CStageConfig()
    
    def _is_anchor_valid(self, state: CStageState, now: float) -> bool:
        """
        判断anchor是否有效
        
        🔥 P0修复：阶段契约 - 允许weak anchor，但TTL更短
        
        Args:
            state: C阶段状态
            now: 当前时间戳
        
        Returns:
            bool: anchor是否有效
        """
        if state.anchor_bbox is None or state.anchor_ts is None:
            return False
        
        # 🔥 P0修复：weak anchor的TTL更短（3秒），strong anchor的TTL更长（30秒）
        elapsed = now - state.anchor_ts
        if state.anchor_strength == "weak":
            T_anchor_lost = 3.0  # weak anchor只给3秒窗口
        else:
            T_anchor_lost = 30.0  # strong anchor给30秒窗口（默认值）
        
        if elapsed > T_anchor_lost:
            logger.warning(f"anchor失效（{elapsed:.1f}s > {T_anchor_lost:.1f}s, strength={state.anchor_strength}）")
            return False
        
        return True
    
    def run(self, semantic_target: str, b_phase_target_pos: Optional[Tuple] = None, initial_state: Optional[CStageState] = None, **kwargs) -> bool:
        """
        执行C阶段完整流程
        
        正确状态机：
        - start C0 -> C1 -> C2 -> C3
        - 任一阶段返回LOST：优先回退到C1；若C1超时或无法恢复anchor，则回退C0
        - total_timeout到 => FAIL
        
        Args:
            semantic_target: B阶段目标（目标整体，例如"red_car"）
            b_phase_target_pos: B阶段估计的目标位置（可选）
            initial_state: 初始状态（可选，从B→C转换来）
            evidence_target: 🔥 C阶段目标（局部，例如"license_plate"）
            task_intent: 🔥 任务意图（例如"inspect_license_plate"）
            expected_value: 🔥 期望值（例如"123456"用于车牌验证）
        
        Returns:
            success: bool - 是否成功完成
        """
        # 使用初始状态（如果提供）或创建新状态
        state = initial_state if initial_state is not None else CStageState()
        
        # 🔥 保存initial_state引用（用于消融实验）
        _initial_state_for_ablation = initial_state
        
        # 🔥 Part 4: 提取VLM参数（从kwargs）
        vlm_question = kwargs.get("vlm_question")
        expected_value = kwargs.get("expected_value")
        task_intent = kwargs.get("task_intent")
        answer_type = kwargs.get("answer_type")
        evidence_target = kwargs.get("evidence_target")
        
        # 🔥 日志：记录VLM参数设置情况
        has_q = "Y" if vlm_question else "N"
        logger.info(f"[C:ctx] vlm: has_q={has_q}, expected={expected_value}, intent={task_intent}, answer_type={answer_type}")
        
        ctx = StageContext(
            controller=self.controller,
            detector=self.detector,
            state=state,
            config=self.config,
            semantic_target=semantic_target,
            vlm_question=vlm_question,
            expected_value=expected_value,
            task_intent=task_intent,
            answer_type=answer_type,
            evidence_target=evidence_target
        )
        
        # 🔥 P0-1：高度初始化（一次性，开环高度复位）
        # 规则H-1：C阶段开始前，先把高度拉到"工作高度"
        from .stage_unified_servo import get_recommended_height
        height_target, height_tolerance, height_rate = get_recommended_height(semantic_target)
        
        # 🔥 Part 3: 使用get_height_agl_safe()，不依赖takeoff_pos
        pos = self.controller.get_position_ned()
        if pos:
            current_z_ned = pos[2]
            current_height_agl = self.controller.get_height_agl_safe()  # 使用安全高度计算
            if current_height_agl is not None:
                height_error = abs(current_height_agl - height_target)
                if height_error > height_tolerance:
                    # 🔥 Part 3: 直接计算target_z_ned = -height_target（不依赖takeoff_pos）
                    target_z_ned = -height_target
                    logger.info(f"[C:P0-1] height_init: z_cur={current_z_ned:.2f}, h_cur={current_height_agl:.2f}m, h_tgt={height_target:.2f}m, z_tgt={target_z_ned:.2f} (expect z_tgt≈-h_tgt)")
                else:
                    logger.info(f"🔥 P0-1: 当前高度{current_height_agl:.2f}m已在到位范围内（目标{height_target:.2f}m，阈值{height_tolerance:.2f}m），无需调整")
                    target_z_ned = None
            else:
                logger.warning("🔥 P0-1: 无法获取当前高度，跳过高度初始化")
                target_z_ned = None
        else:
            logger.warning("🔥 P0-1: 无法获取当前位置，跳过高度初始化")
            target_z_ned = None
                
        if target_z_ned is not None:
            # 移动到目标高度（使用速度控制，非阻塞）
            # 计算需要的上升/下降速度
            height_diff = height_target - current_height_agl
            vz = height_rate if height_diff > 0 else -height_rate
            
            # 持续发送速度命令直到到位
            max_height_adjust_time = abs(height_diff) / height_rate + 2.0  # 额外2秒缓冲
            height_adjust_start = time.monotonic()
            
            while time.monotonic() - height_adjust_start < max_height_adjust_time:
                current_height_check = self.controller.get_height_agl_safe()  # 🔥 Part 3: 使用安全高度检查
                if current_height_check is not None:
                    height_error_check = abs(current_height_check - height_target)
                    if height_error_check <= height_tolerance:
                        logger.info(f"🔥 P0-1: 高度初始化完成：当前{current_height_check:.2f}m，误差{height_error_check:.2f}m <= 阈值{height_tolerance:.2f}m")
                        break
                
                # 发送垂直速度命令
                current_yaw_rad = self.controller.get_body_yaw_rad()
                self.controller.move_by_velocity_z_with_yaw(
                    vx=0.0, vy=0.0, z_target_ned=target_z_ned, yaw_rad=current_yaw_rad, duration=0.2
                )
                time.sleep(0.2)
            else:
                logger.warning(f"🔥 P0-1: 高度初始化超时（{max_height_adjust_time:.1f}s），继续执行C阶段")
        
        start = time.monotonic()
        last_renew = start
        
        # P0-6：进入C阶段时获取lease（如果还没有的话）
        from modules.control.control_lease import get_current_lease_owner, release_lease
        current_owner = get_current_lease_owner()
        lease_acquired_by_manager = False  # 记录是否由manager获取的租约
        
        # 🔥 修复：如果当前租约被其他模块占用（如BC_Test），先释放它
        if current_owner is not None and current_owner != self.controller.owner:
            logger.warning(f"⚠️ 检测到租约被{current_owner}占用，先释放它以便C阶段获取")
            release_lease(current_owner)
            # 等待一小段时间，确保租约释放完成
            time.sleep(0.1)
            # 重新检查当前owner（可能已经变为None）
            current_owner = get_current_lease_owner()
        
        # 现在尝试获取租约（如果当前owner不是C阶段owner）
        if current_owner != self.controller.owner:
            success = self.controller.acquire_lease()
            if success:
                lease_acquired_by_manager = True  # 标记为manager获取的
            else:
                logger.error(f"❌ C阶段无法获取租约（owner={self.controller.owner}），退出")
                return False
        
        # 记录起飞点位置（用于get_height_agl计算）
        if not self.controller.takeoff_pos:
            self.controller.record_takeoff_position()
        
        try:
            while time.monotonic() - start < self.config.max_total_timeout:
                now = time.monotonic()
                
                # 续租心跳（每30s renew）
                if now - last_renew >= 30.0:
                    self.controller.renew_lease()
                    last_renew = now
                
                # 🔥 修复6：LOST回退逻辑：anchor失效直接回C0
                # 判断anchor是否有效
                anchor_valid = self._is_anchor_valid(state, now)
                
                # 根据当前阶段执行
                if state.current_stage == "C0":
                    # 🔥 消融实验：跳过C0阶段
                    if self.config.ablation_no_c0:
                        logger.info("🔥 消融实验：跳过C0阶段，直接进入C1")
                        # 使用B→C转换提供的anchor_bbox（如果有）
                        if _initial_state_for_ablation and _initial_state_for_ablation.anchor_bbox:
                            state.anchor_bbox = _initial_state_for_ablation.anchor_bbox
                            state.best_camera = getattr(_initial_state_for_ablation, 'best_view', None) or "front"
                            state.anchor_ts = now
                            state.anchor_strength = "strong"
                            logger.info(f"  使用B→C转换提供的anchor_bbox（camera={state.best_camera}）")
                        else:
                            # 如果没有初始状态，尝试快速检测anchor
                            logger.warning("  消融实验：无初始anchor_bbox，尝试快速检测")
                            camera = "front"
                            anchor_detection = self.detector.detect_from_camera(self.controller, camera, semantic_target)
                            if anchor_detection and anchor_detection.get("confidence", 0.0) >= 0.1:
                                state.anchor_bbox = anchor_detection.get("bbox")
                                state.best_camera = camera
                                state.anchor_ts = now
                                state.anchor_strength = "weak"
                                logger.info(f"  快速检测到anchor（camera={camera}）")
                            else:
                                logger.warning("  消融实验：无法检测到anchor，可能影响后续阶段")
                        state.current_stage = "C1"
                        continue
                    
                    # 正常执行C0
                    result = C0Stage().run(ctx)
                    if result:
                        logger.info("C0: Anchor Stabilize完成，进入C1")
                        state.current_stage = "C1"
                    else:
                        logger.warning("C0: 失败，返回LOST")
                        # C0失败，回退到C0（重新开始）
                        state.current_stage = "C0"
                        time.sleep(0.5)  # 短暂等待后重试
                
                elif state.current_stage == "C1":
                    # 🔥 修复6：如果anchor失效，直接回C0
                    if not anchor_valid:
                        logger.warning("C1: anchor失效，直接回C0（重新站对边）")
                        state.current_stage = "C0"
                        time.sleep(0.5)
                        continue
                    
                    result = C1Stage().run(ctx)
                    if result:
                        logger.info("C1: Evidence Search完成，找到目标证据，进入C2")
                        state.current_stage = "C2"
                    else:
                        logger.warning("C1: 失败，回退到C1（重新搜索）")
                        # C1失败，回退到C1（重新搜索）
                        state.current_stage = "C1"
                        time.sleep(0.5)  # 短暂等待后重试
                
                elif state.current_stage == "C2":
                    # 🔥 修复6：如果anchor失效，直接回C0
                    if not anchor_valid:
                        logger.warning("C2: anchor失效，直接回C0（重新站对边）")
                        state.current_stage = "C0"
                        state.quality_ok_frames = 0
                        time.sleep(0.5)
                        continue
                    
                    success, _ = C2Stage().run(ctx)
                    if success:
                        logger.info("C2: Quality Gate通过，进入C3")
                        state.current_stage = "C3"
                    else:
                        logger.warning("C2: 失败，回退到C1")
                        # C2失败，回退到C1（重新搜索证据）
                        state.current_stage = "C1"
                        state.quality_ok_frames = 0
                        time.sleep(0.5)  # 短暂等待后重试
                
                elif state.current_stage == "C3":
                    # 🔥 修复6：如果anchor失效，直接回C0
                    if not anchor_valid:
                        logger.warning("C3: anchor失效，直接回C0（重新站对边）")
                        state.current_stage = "C0"
                        time.sleep(0.5)
                        continue
                    
                    result = C3Stage().run(ctx)
                    if result:
                        # 🔥 输出最终结果：照片路径和任务结果
                        photo_path = state.final_photo_path
                        task_result = state.final_task_result
                        if photo_path:
                            logger.info(f"✅ C阶段完成：最终照片路径={photo_path}")
                            print(f"✅ C阶段完成：最终照片路径={photo_path}")
                        if task_result:
                            logger.info(f"✅ C阶段完成：任务结果={task_result}")
                            print(f"✅ C阶段完成：任务结果={task_result}")
                        if not photo_path and not task_result:
                            logger.info("C3: Execute完成，任务成功")
                            print("C3: Execute完成，任务成功")
                        
                        # 🔥 简化方案：C阶段完成后悬停，等待用户输入后再降落
                        logger.info("🛬 C阶段完成，悬停等待用户输入（输入1后降落）...")
                        print("🛬 C阶段完成，悬停等待用户输入（输入1后降落）...")
                        # 悬停（零速度）
                        try:
                            self.controller.hover(duration=0.1)
                            logger.info("✓ 已悬停，等待用户输入")
                            print("✓ 已悬停，等待用户输入")
                        except Exception as hover_err:
                            logger.warning(f"⚠️ 悬停失败: {hover_err}，继续执行")
                        
                        return True  # 成功完成
                    else:
                        logger.warning("C3: 失败，回退到C1")
                        # C3失败，回退到C1（重新搜索证据）
                        state.current_stage = "C1"
                        time.sleep(0.5)  # 短暂等待后重试
                
                else:
                    logger.error(f"Unknown stage {state.current_stage}")
                    return False
                
                # 短暂sleep，避免CPU占用过高
                time.sleep(0.1)
            
            logger.warning("C阶段总超时")
            return False
        
        finally:
            # 🔥 修复：只释放manager自己获取的租约，不释放外部传入的租约
            # 如果租约是HierarchicalNavigator获取的（外部传入），不应该释放
            if lease_acquired_by_manager:
                from modules.control.control_lease import get_current_lease_owner
                current_owner = get_current_lease_owner()
                if current_owner == self.controller.owner:
                    self.controller.release_lease()
                else:
                    logger.debug(f"C阶段lease由{current_owner}持有，不释放（manager已获取但被其他模块接管）")
            else:
                logger.debug(f"C阶段lease由外部持有（owner={self.controller.owner}），manager不释放")
