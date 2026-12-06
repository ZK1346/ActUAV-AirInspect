"""
三阶段分层导航控制器：

A. 高空巡航（25m，无避障，快速）
B. 中距离避障导航（15-20m，APF避障）
C. 近距离精准靠近（5-10m，慢速下降）
"""

import numpy as np
import time
import math
# 🔥 修复：保存time模块引用，避免嵌套函数作用域问题
_time_module = time
from typing import Tuple, Optional
from api.airsim_api import AirSimAPI, safe_wait_future
from modules.avoidance.minimal_avoidance import MinimalAvoidance
from modules.avoidance.b_to_c_transition import prepare_b_to_c_transition, BToCTransitionState
from modules.control.control_lock import CONTROL_LOCK
from modules.avoidance.ab_transition import ABTransitionState
from utils.logger import get_logger

logger = get_logger()


class HierarchicalNavigator:
    """三阶段分层导航控制器"""
    
    def __init__(self, api: AirSimAPI, avoidance: MinimalAvoidance, config: dict = None):
        self.api = api
        self.avoidance = avoidance
        self.config = config or {}
        
        # 阶段参数
        self.phase_a_cruise_altitude = float(self.config.get('phase_a_cruise_altitude', 25.0))
        self.phase_b_altitude = float(self.config.get('phase_b_altitude', 15.0))
        self.phase_c_start_distance = float(self.config.get('phase_c_start_distance', 10.0))
        self.phase_c_final_altitude = float(self.config.get('phase_c_final_altitude', 5.0))
        self.phase_a_speed = float(self.config.get('phase_a_speed', 5.0))  # 🔥 降低到5.0m/s（从7.0m/s）
        self.phase_b_speed_base = float(self.config.get('phase_b_speed_base', 2.0))  # 🔥 B阶段基础速度2.0m/s
        self.phase_b_speed_range = (1.5, 2.5)  # 🔥 B阶段速度区间：1.5-2.5m/s
        self.phase_c_speed = float(self.config.get('phase_c_speed', 1.5))  # 提高到1.5m/s，提高效率
        
        # 🔥 A/B切换状态机（基于可观测性的动态切换）
        self.ab_state = ABTransitionState()
    
    def _update_ab_state_from_detection(self, 
                                       detector_facade,
                                       semantic_target: str,
                                       custom_texts: Optional[list],
                                       goal: np.ndarray,
                                       cur: np.ndarray) -> bool:
        """
        从检测结果更新A/B切换状态
        
        Returns:
            bool: 是否检测到目标
        """
        if not detector_facade or not semantic_target:
            return False
        
        try:
            # 获取前视图像
            image = self.api.get_front_rgb()
            if image is None:
                return False
            
            # 检测目标
            result = detector_facade.detect(
                image, semantic_target, task="coarse", mode="yolo_only", custom_texts=custom_texts
            )
            
            if not result or not result.get('bbox_list') or len(result['bbox_list']) == 0:
                # 未检测到目标
                self.ab_state.update_observation(0.0, float('inf'), False)
                return False
            
            # 选择最大的bbox（最可能是目标）
            best_det = max(result['bbox_list'], 
                          key=lambda d: (d['bbox'][2]-d['bbox'][0])*(d['bbox'][3]-d['bbox'][1]) 
                          if d.get('bbox') else 0)
            
            bbox = best_det.get('bbox')
            if not bbox:
                self.ab_state.update_observation(0.0, float('inf'), False)
                return False
            
            # 计算area_ratio
            h, w = image.shape[:2]
            image_area = h * w
            bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            area_ratio = bbox_area / image_area
            
            # 估算距离（基于area_ratio，粗略）
            # 假设目标尺寸约2m，使用简单的反比关系
            if area_ratio > 0.001:
                estimated_distance = 10.0 / (area_ratio * 1000)  # 粗略估算
            elif area_ratio > 0.0003:
                estimated_distance = 20.0
            elif area_ratio > 0.0001:
                estimated_distance = 30.0
            else:
                estimated_distance = 40.0
            
            # 或者使用实际距离（如果可用）
            horizontal_dist = np.linalg.norm((goal[:2] - cur[:2]))
            if horizontal_dist < 50.0:  # 如果距离估计合理，使用实际距离
                estimated_distance = horizontal_dist
            
            # 更新状态
            self.ab_state.update_observation(area_ratio, estimated_distance, True)
            return True
            
        except Exception as e:
            logger = get_logger()
            logger.debug(f"更新A/B状态失败: {e}")
            return False
    
    def _update_ab_platform_state(self, cur: np.ndarray):
        """更新平台状态（避障、yaw_rate、高度）"""
        try:
            # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
            state = self.api.get_state_safe(max_age_s=0.5)
            kinematics = state.kinematics_estimated
            
            # 获取高度
            height = -cur[2] if cur[2] < 0 else cur[2]
            
            # 获取yaw_rate（需要从角速度计算）
            angular_velocity = kinematics.angular_velocity
            yaw_rate_rad = angular_velocity.z_val
            yaw_rate_deg = math.degrees(yaw_rate_rad)
            
            # 判断是否在避障（简化：检查速度是否异常）
            linear_velocity = kinematics.linear_velocity
            speed = np.linalg.norm([linear_velocity.x_val, linear_velocity.y_val, linear_velocity.z_val])
            avoiding = speed > 3.0  # 速度>3m/s可能是在避障
            
            self.ab_state.update_platform_state(avoiding, yaw_rate_deg, height)
            
        except Exception as e:
            pass  # 忽略错误，不影响主流程
    
    def fly_to(self, goal: Tuple[float, float, float],
               mode: str = "auto",
               skip_phase_c: bool = False,
               overall_timeout: Optional[float] = None,
               detector_facade=None,
               semantic_target: Optional[str] = None,
               custom_texts: Optional[list] = None,
               task_description: str = "inspect",
               allow_c_stage: bool = True,  # 🔥 Part 1: 是否允许进入C阶段（Search阶段设为False）
               **kwargs) -> bool:  # 🔥 接受额外的关键字参数，忽略不支持的参数（如evidence_target）
        """
        分阶段分层导航（增强版）
        mode: "normal" | "auto"
          - normal: 经典三阶段逻辑（A->B->C，按距离决定是否跳过A阶段）
          - auto: 根据距离自动选择（建议默认，所有流程都会进入C阶段）
        overall_timeout: 最大允许时间（秒），超时后返回 False
        
        🔥 P0-1修复：统一控制租约管理
        - HierarchicalNavigator在fly_to开始时获取lease，贯穿整个A→B→C流程
        - 子模块（TransitionController/AvoidancePlanner）不再获取/释放lease，只使用owner参数
        """
        from modules.control.control_lease import acquire_lease, release_lease, get_current_lease_owner
        
        # 🔥 P0-1修复：在fly_to开始时获取lease，贯穿整个流程
        lease_owner = "HierarchicalNavigator"
        lease_ttl = 300.0  # 长TTL，确保整个导航过程有控制权
        lease_acquired_by_self = False
        if get_current_lease_owner() != lease_owner:
            lease_acquired_by_self = acquire_lease(lease_owner, ttl=lease_ttl)
            if not lease_acquired_by_self:
                logger.warning(f"  ⚠️ 无法获取控制租约（owner={lease_owner}），导航可能失败")
                # 不直接返回False，继续尝试（可能已经有lease）
        else:
            logger.debug(f"  ✓ 控制租约已由{lease_owner}持有，跳过获取")
        
        try:
            goal = np.array(goal, dtype=float)

            # 时间控制
            start_time = _time_module.time()
            def timed_out():
                return overall_timeout is not None and (_time_module.time() - start_time) > overall_timeout

            # 获取当前 position
            try:
                # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                state = self.api.get_state_safe(max_age_s=0.5)
                pos = state.kinematics_estimated.position
                cur = np.array([pos.x_val, pos.y_val, pos.z_val])
            except Exception as e:
                logger.error(f"  ⚠️ 无法获取当前位置: {e}")
                return False

            # 水平距离（m）
            horizontal_dist = np.linalg.norm((goal[:2] - cur[:2]))

            # 🔥 策略决策：根据距离灵活选择阶段组合
            # 设计：
            # - 远距离（>30m）：A阶段（25m高度，5.0m/s）→ B阶段（15m高度，2.0m/s）→ C阶段
            # - 中距离（8-30m）：跳过A阶段，直接B阶段（15m高度，2.0m/s）→ C阶段
            # - 近距离（<8m）：跳过A/B阶段，直接C阶段（视觉伺服）
            #   * 注意：C阶段触发条件基于B→C转换准备的结果（area_ratio > 0.0003），不是固定的10m
            if mode == "auto":
                if horizontal_dist > 30.0:
                    chosen_mode = "normal"   # 远距离：A阶段 → B阶段 → C阶段
                    skip_phase_a = False     # 需要A阶段
                    logger.debug(f"🔍 距离判断: {horizontal_dist:.1f}m > 30.0m，需要A阶段")
                elif horizontal_dist > 8.0:
                    chosen_mode = "normal"   # 中距离：跳过A阶段，直接B阶段 → C阶段
                    skip_phase_a = True      # 跳过A阶段
                    logger.debug(f"🔍 距离判断: 8.0m < {horizontal_dist:.1f}m <= 30.0m，跳过A阶段")
                else:
                    chosen_mode = "normal"   # 近距离（<8m）：跳过A/B阶段，直接C阶段（视觉伺服）
                    skip_phase_a = True      # 跳过A阶段
                    logger.debug(f"🔍 距离判断: {horizontal_dist:.1f}m <= 8.0m，跳过A阶段")
            else:
                chosen_mode = mode
                # normal模式下，根据距离决定是否跳过A阶段
                if horizontal_dist < 15.0:
                    skip_phase_a = True
                    logger.debug(f"🔍 距离判断: {horizontal_dist:.1f}m < 15.0m，跳过A阶段")
                else:
                    skip_phase_a = False
                    logger.debug(f"🔍 距离判断: {horizontal_dist:.1f}m >= 15.0m，需要A阶段")
            
            logger.info(f"🔍 阶段决策: 距离={horizontal_dist:.1f}m, skip_phase_a={skip_phase_a}, chosen_mode={chosen_mode}")

            # 记录原始参数，便于恢复
            original_max_speed = self.avoidance.max_speed
            original_safe_height = self.avoidance.safe_height

            # ---------- normal 模式（保持原有三阶段，但按距离动态跳过） ----------
            # 🔥 修复：不在fly_to开始时初始化状态机，而是在真正进入A阶段时初始化
            # 这样可以避免phase_start_time过早设置，导致A阶段时间检查失败
            
            # Phase A: 高空巡航（full模式）- 支持动态切换到B
            # 🔥 关键修复：在A阶段开始前，再次检查距离，如果距离<=30m，直接跳过A阶段（避免中近距离进入A阶段）
            if not skip_phase_a and horizontal_dist > 30.0 and chosen_mode == "normal":
                # 🔥 关键修复：只有距离>30m才进入A阶段，否则跳过A阶段
                print(f"\n🌤  Phase A: 高空巡航 ({self.phase_a_cruise_altitude}m)")
                print(f"   当前距离目标: {horizontal_dist:.1f}m, 巡航速度: {self.phase_a_speed}m/s")
                
                # 🔥 修复：在A阶段真正开始时才初始化状态机，确保phase_start_time正确
                if detector_facade and semantic_target:
                    self.ab_state = ABTransitionState()
                    self.ab_state.switch_to_phase("A")  # 此时设置phase_start_time为当前时间
                    logger.info("🔄 初始化A/B切换状态机（基于可观测性）")
                
                # 🔥 修复：在try块之前初始化switched_to_b，避免在异常处理中访问未初始化的变量
                import threading
                switched_to_b = threading.Event()
                check_thread = None
                
                try:
                    # 步骤1: 先上升到25m
                    current_height = -cur[2] if cur[2] < 0 else cur[2]
                    if current_height < (self.phase_a_cruise_altitude - 1.0):
                        print(f"  ⬆️  步骤1: 先上升到 {self.phase_a_cruise_altitude}m（当前高度: {current_height:.1f}m）")
                        ascent_goal = np.array([cur[0], cur[1], -self.phase_a_cruise_altitude])
                        future = self.api.move_to_position(float(ascent_goal[0]), float(ascent_goal[1]), float(ascent_goal[2]), velocity=2.0, owner="HierarchicalNavigator")
                        try:
                            if future:
                                safe_wait_future(future, timeout_sec=10.0)
                                print(f"  ✓ 已到达 {self.phase_a_cruise_altitude}m 高度")
                            else:
                                logger.warning("  ⚠️ move_to_position返回None（可能被拒绝），跳过join")
                        except Exception as e:
                            print(f"  ⚠️  上升时出错: {e}，继续执行...")
                        _time_module.sleep(0.5)
                        # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                        state = self.api.get_state_safe(max_age_s=0.5)
                        pos = state.kinematics_estimated.position
                        cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                        current_height = -cur[2] if cur[2] < 0 else cur[2]
                        print(f"  📍 当前高度: {current_height:.1f}m")
                    
                    # 步骤2: 水平移动到目标上空（支持动态切换到B）
                    cruise_goal = np.array([goal[0], goal[1], -self.phase_a_cruise_altitude])
                    print(f"  🚀 步骤2: 水平移动到目标上空 {self.phase_a_cruise_altitude}m")
                    # 计算朝向目标的yaw角度（度）
                    to_goal_xy = cruise_goal[:2] - cur[:2]
                    if np.linalg.norm(to_goal_xy) > 0.1:
                        target_yaw_deg = math.degrees(math.atan2(to_goal_xy[1], to_goal_xy[0]))
                    else:
                        target_yaw_deg = None
                    # 🔥 A阶段执行过程中，定期检查是否应该切换到B阶段
                    # 使用线程在后台检查，避免阻塞move_to_position
                    # 注意：switched_to_b已在try块之前初始化
                    
                    if detector_facade and semantic_target:
                        def check_switch_condition():
                            """后台线程：定期检查A→B切换条件"""
                            check_interval = 1.0
                            last_check_time = _time_module.time()
                            
                            while not switched_to_b.is_set():
                                if timed_out():
                                    break
                                
                                current_time = _time_module.time()
                                if current_time - last_check_time >= check_interval:
                                    last_check_time = current_time
                                    
                                    try:
                                        # 更新平台状态
                                        # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                                        state = self.api.get_state_safe(max_age_s=0.5)
                                        pos = state.kinematics_estimated.position
                                        cur_check = np.array([pos.x_val, pos.y_val, pos.z_val])
                                        self._update_ab_platform_state(cur_check)
                                        
                                        # 更新检测状态
                                        self._update_ab_state_from_detection(
                                            detector_facade, semantic_target, custom_texts, goal, cur_check
                                        )
                                        
                                        # 检查是否应该切换到B阶段
                                        if self.ab_state.should_enter_B():
                                            logger.info("  ✅ A→B切换条件满足，立即切换到B阶段")
                                            switched_to_b.set()
                                            break
                                    except Exception as e:
                                        logger.debug(f"A→B切换检查异常: {e}")
                                
                                _time_module.sleep(0.5)  # 每0.5秒检查一次
                        
                        # 启动检查线程
                        check_thread = threading.Thread(target=check_switch_condition, daemon=True)
                        check_thread.start()
                    
                    # 执行A阶段移动（带超时，以便定期检查切换条件）
                    future = self.api.move_to_position(float(cruise_goal[0]), float(cruise_goal[1]), float(cruise_goal[2]), velocity=self.phase_a_speed, yaw=target_yaw_deg, owner="HierarchicalNavigator")
                    
                    # 等待完成，但定期检查切换条件
                    if future:
                        try:
                            # 使用超时等待，以便定期检查切换条件
                            max_wait_time = 30.0  # 最多等待30秒
                            start_wait = _time_module.time()
                            while _time_module.time() - start_wait < max_wait_time:
                                if switched_to_b.is_set():
                                    logger.info("  🔄 A阶段提前结束，切换到B阶段")
                                    break
                                try:
                                    # Future.join()不支持timeout参数，使用普通join
                                    safe_wait_future(future, timeout_sec=10.0)
                                    break  # 完成
                                except Exception as e:
                                    logger.warning(f"  ⚠️ A阶段move_to_position等待异常: {e}")
                                    break
                                except:
                                    # 其他异常，继续等待
                                    _time_module.sleep(1.0)
                        except Exception as e:
                            logger.warning(f"  ⚠️ A阶段移动等待异常: {e}")
                    else:
                        logger.warning("  ⚠️ move_to_position返回None（可能被拒绝），跳过等待")
                        
                    if not switched_to_b.is_set():
                        print(f"  ✓ moveToPositionAsync 完成")
                except Exception as e:
                    if not switched_to_b.is_set():
                        print(f"  ⚠️  等待moveToPositionAsync时出错: {e}，继续执行...")
                    
                    # 如果切换到B阶段，执行A→B高度切换（带避障）
                    if switched_to_b.is_set():
                        logger.info("  🔄 A阶段提前结束，切换到B阶段")
                        print("  🔄 A阶段提前结束，切换到B阶段")
                        
                        # 🔥 关键修复：A→B高度切换时，使用MinimalAvoidance进行安全下降，而不是直接moveToZAsync
                        # 原因：直接降低高度可能撞到障碍物（如建筑物、树木等）
                        try:
                            # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                            state = self.api.get_state_safe(max_age_s=0.5)
                            pos = state.kinematics_estimated.position
                            cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                            current_height = -cur[2] if cur[2] < 0 else abs(cur[2])
                            target_height = self.phase_b_altitude
                            
                            if current_height > target_height + 1.0:  # 高度差>1m才需要下降
                                logger.info(f"  ⬇️  A→B高度切换：从 {current_height:.1f}m 安全下降到 {target_height:.1f}m（使用避障）")
                                print(f"  ⬇️  A→B高度切换：从 {current_height:.1f}m 安全下降到 {target_height:.1f}m（使用避障）")
                                
                                # 使用MinimalAvoidance进行安全下降（带避障）
                                b_goal = np.array([cur[0], cur[1], -target_height])
                                
                                # 临时调整avoidance参数，用于安全下降
                                original_max_speed = self.avoidance.max_speed
                                original_safe_height = self.avoidance.safe_height
                                
                                try:
                                    # 下降时使用较慢的速度和更严格的安全高度
                                    self.avoidance.max_speed = min(self.avoidance.max_speed, 2.0)  # 下降速度限制在2.0m/s
                                    self.avoidance.safe_height = target_height  # 安全高度为目标高度
                                    
                                    # 使用MinimalAvoidance移动到B阶段高度（会使用点云和下视图避障）
                                    descent_success = self.avoidance.move_to_goal(
                                        tuple(b_goal),
                                        max_iterations=int(20.0 * self.avoidance.control_freq)  # 最多20秒
                                    )
                                    
                                    if descent_success:
                                        logger.info(f"  ✓ A→B高度切换完成（安全下降到 {target_height:.1f}m）")
                                        print(f"  ✓ A→B高度切换完成（安全下降到 {target_height:.1f}m）")
                                    else:
                                        logger.warning(f"  ⚠️ A→B高度切换失败（避障下降未完成），但继续执行B阶段")
                                        print(f"  ⚠️ A→B高度切换失败（避障下降未完成），但继续执行B阶段")
                                finally:
                                    # 恢复原始参数
                                    self.avoidance.max_speed = original_max_speed
                                    self.avoidance.safe_height = original_safe_height
                            else:
                                logger.info(f"  ✓ A→B高度切换：当前高度 {current_height:.1f}m 已接近B阶段高度 {target_height:.1f}m，无需调整")
                                print(f"  ✓ A→B高度切换：当前高度 {current_height:.1f}m 已接近B阶段高度 {target_height:.1f}m，无需调整")
                        except Exception as e:
                            logger.warning(f"  ⚠️ A→B高度切换异常: {e}，继续执行B阶段")
                            print(f"  ⚠️ A→B高度切换异常: {e}，继续执行B阶段")
                        
                        skip_phase_a = True  # 标记已切换到B，跳过后续A阶段逻辑
                    
                    try:
                        # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                        state = self.api.get_state_safe(max_age_s=0.5)
                        pos = state.kinematics_estimated.position
                        cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                        dist_to_cruise = np.linalg.norm(cur - cruise_goal)
                        current_height = -cur[2] if cur[2] < 0 else cur[2]
                        print(f"  📍 当前位置: ({cur[0]:.2f}, {cur[1]:.2f}, {cur[2]:.2f}), 高度: {current_height:.1f}m, 距离目标: {dist_to_cruise:.2f}m")
                        
                        # 如果高度偏差较大（>1m），进行精确调整
                        height_error = abs(current_height - self.phase_a_cruise_altitude)
                        if height_error > 1.0:
                            print(f"  🔧 高度偏差 {height_error:.1f}m，进行精确调整...")
                            adjust_goal = np.array([cur[0], cur[1], -self.phase_a_cruise_altitude])
                            future = self.api.move_to_position(float(adjust_goal[0]), float(adjust_goal[1]), float(adjust_goal[2]), velocity=1.0, owner="HierarchicalNavigator")
                            try:
                                if future:
                                    safe_wait_future(future, timeout_sec=8.0)
                            except:
                                pass
                    except:
                        pass
                    
                    _time_module.sleep(0.5)
                    print("  ✓ Phase A 完成")
                except Exception as e:
                    print(f"  ⚠️  Phase A 异常: {e}，继续执行...")
        
            # Phase B：中距离 APF 避障（目标上方）
            # 🔥 关键修复：根据距离决定是否进入B阶段
            # - 如果距离 < 15m，跳过B阶段，直接进入C阶段
            try:
                # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                state = self.api.get_state_safe(max_age_s=0.5)
                pos = state.kinematics_estimated.position
                cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                horizontal_dist_to_goal = np.linalg.norm((goal[:2] - cur[:2]))
                
                # 🔥 关键修复：如果跳过A阶段，直接进入B阶段（不初始化A阶段状态机）
                # 原因：如果距离<=30m，应该跳过A阶段，直接进入B阶段，不需要检查A→B切换条件
                if detector_facade and semantic_target:
                    if not hasattr(self, 'ab_state') or self.ab_state is None:
                        # 🔥 修复：如果跳过A阶段，直接设置为B阶段，而不是A阶段
                        self.ab_state = ABTransitionState()
                        if skip_phase_a:
                            # 跳过A阶段，直接进入B阶段
                            self.ab_state.switch_to_phase("B")
                            logger.info(f"🔄 初始化A/B切换状态机（跳过A阶段，直接进入B阶段，距离: {horizontal_dist_to_goal:.1f}m）")
                        else:
                            # 没有跳过A阶段，设置为A阶段（这种情况不应该发生，因为如果进入B阶段，说明A阶段已经完成或被跳过）
                            self.ab_state.switch_to_phase("A")
                            logger.info(f"🔄 初始化A/B切换状态机（当前阶段: A，距离: {horizontal_dist_to_goal:.1f}m）")
                    
                    # 如果当前阶段是A，才检查A→B切换条件
                    if self.ab_state.current_phase == "A":
                        # 更新A/B状态机的观测状态和平台状态
                        try:
                            self._update_ab_platform_state(cur)
                            self._update_ab_state_from_detection(detector_facade, semantic_target, custom_texts, goal, cur)
                            
                            # 检查是否应该切换到B阶段
                            if self.ab_state.should_enter_B():
                                logger.info(f"  ✅ A→B切换条件满足（距离: {horizontal_dist_to_goal:.1f}m），切换到B阶段")
                                self.ab_state.switch_to_phase("B")
                            else:
                                logger.debug(f"  A→B切换条件未满足（当前阶段: {self.ab_state.current_phase}，距离: {horizontal_dist_to_goal:.1f}m）")
                        except Exception as e:
                            logger.debug(f"A/B状态更新失败: {e}")
                    elif self.ab_state.current_phase == "B":
                        # 已经在B阶段，直接更新状态
                        try:
                            self._update_ab_platform_state(cur)
                            self._update_ab_state_from_detection(detector_facade, semantic_target, custom_texts, goal, cur)
                        except Exception as e:
                            logger.debug(f"A/B状态更新失败: {e}")
                
                # 🔥 关键修复：移除过早的B阶段跳过判断
                # 原因：距离估计可能不准确（bbox面积估计在远距离时误差大），不应该在Phase B开始前就跳过B阶段
                # 改为：在B阶段执行过程中，根据实际距离和视觉条件判断是否进入C阶段
                # 只有在距离非常近（<5m）且视觉条件满足时，才跳过B阶段
                should_skip_b_phase = False
                if horizontal_dist_to_goal < 5.0:  # 🔥 只有距离非常近（<5m）才考虑跳过B阶段
                    logger.info(f"  ⚡ 距离目标 {horizontal_dist_to_goal:.1f}m < 5m，检查是否跳过B阶段")
                    # 还需要检查视觉条件：area_ratio必须足够大
                    if detector_facade and semantic_target and hasattr(self, 'ab_state') and self.ab_state:
                        area_ratio_ok = hasattr(self.ab_state, 'area_ratio_big') and self.ab_state.area_ratio_big >= 5e-4
                        if area_ratio_ok:
                            should_skip_b_phase = True
                            logger.info(f"  ⚡ 距离近且视觉条件满足（area_ratio={self.ab_state.area_ratio_big:.6f} >= 5e-4），跳过B阶段，直接进行B→C转换")
                            print(f"  ⚡ 距离目标 {horizontal_dist_to_goal:.1f}m < 5m 且 area_ratio={self.ab_state.area_ratio_big:.6f} >= 5e-4，跳过B阶段，直接进行B→C转换")
                            if self.ab_state.current_phase == "A":
                                self.ab_state.switch_to_phase("B")  # 逻辑上进入B阶段，但立即进行B→C转换
                            self.ab_state.switch_to_phase("C")  # 标记进入C阶段
                        else:
                            logger.info(f"  ⚡ 距离近但视觉条件不满足（area_ratio={self.ab_state.area_ratio_big:.6f if hasattr(self.ab_state, 'area_ratio_big') else 'N/A'} < 5e-4），执行B阶段")
                
                if should_skip_b_phase and not skip_phase_c:
                    # 🔥 Step 3回退：使用prepare_b_to_c_transition，而不是TransitionController
                    if detector_facade and semantic_target:
                        transition_state = prepare_b_to_c_transition(
                            api=self.api,
                            detector_facade=detector_facade,
                            semantic_target=semantic_target,
                            target_position_estimate=tuple(goal),
                            custom_texts=custom_texts,
                            task_description=task_description,
                                )
                        if transition_state:
                            logger.info(f"✅ B→C转换准备成功，进入C阶段：最佳视角={transition_state.best_view}")
                            return self._execute_phase_c(
                                goal, overall_timeout, start_time,
                                transition_state=transition_state,
                                detector_facade=detector_facade,
                                semantic_target=semantic_target,
                                custom_texts=custom_texts,
                                task_description=task_description
                            )
                        else:
                            logger.warning("⚠️ B→C转换准备失败，继续B阶段")
                    else:
                        # 没有检测器参数，使用距离判断（向后兼容）
                        return self._execute_phase_c(
                            goal, overall_timeout, start_time, 
                            transition_state=None
                        )
                
                # 🔥 关键修复：如果should_skip_b_phase为False，继续执行Phase B逻辑
                # 距离 >= 5m 或视觉条件不满足，进入B阶段
                mid_goal = np.array([goal[0], goal[1], -self.phase_b_altitude])
                horizontal_dist_to_mid = np.linalg.norm((mid_goal[:2] - cur[:2]))
                
                # 🔥 关键修复：B阶段速度动态调整（根据距离目标的位置）
                # 距离较远（10-15m）：2.5m/s
                # 距离中等（5-10m）：2.0m/s
                # 距离较近（3-5m）：1.5m/s
                if horizontal_dist_to_mid > 10.0:
                    phase_b_speed = self.phase_b_speed_range[1]  # 2.5m/s
                elif horizontal_dist_to_mid > 5.0:
                    phase_b_speed = self.phase_b_speed_base  # 2.0m/s
                else:
                    phase_b_speed = self.phase_b_speed_range[0]  # 1.5m/s
                
                print(f"  🎯 Phase B: 中距离避障导航 ({self.phase_b_altitude}m)")
                print(f"    当前距离目标: {horizontal_dist_to_goal:.1f}m, 距离B阶段目标: {horizontal_dist_to_mid:.1f}m, B阶段速度: {phase_b_speed:.1f}m/s")
                
                # 🔥 初始化B阶段状态
                switched_to_a = False
                if detector_facade and semantic_target:
                    self.ab_state.switch_to_phase("B")
                
                # 🔥 修复：初始化switched_to_a_event，避免未初始化错误
                import threading
                switched_to_a_event = threading.Event()
                check_thread = None
                
                # 🔥 P1修复：B阶段全程使用避障（移除5m距离判断）
                # 根据距离调整超时和速度，但始终使用避障
                
                # 🔥 已禁用：B阶段执行过程中，定期检查是否应该回退到A阶段
                # 原因：在IOLoop死锁时频繁调用API导致卡顿，且距离<30m时已禁用回退，此检查意义不大
                # if detector_facade and semantic_target:
                #     def check_exit_condition():
                #         """后台线程：定期检查B→A回退条件"""
                #         check_interval = 1.0
                #         last_check_time = _time_module.time()
                #         
                #         while not switched_to_a_event.is_set():
                #             if timed_out():
                #                 break
                #             
                #             # 🔥 关键修复：如果IOLoop死锁，完全跳过B→A回退检查（避免频繁调用不可靠的API）
                #             ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False)
                #             if ioloop_deadlocked:
                #                 logger.debug(f"  ⚠️ [检查线程] IOLoop死锁，跳过B→A回退检查（避免频繁调用不可靠的API）")
                #                 _time_module.sleep(0.5)
                #                 continue
                #             
                #             current_time = _time_module.time()
                #             if current_time - last_check_time >= check_interval:
                #                 last_check_time = current_time
                #                 
                #                 try:
                #                     state = self.api.getMultirotorState()
                #                     if state is None:
                #                         continue
                #                     pos = state.kinematics_estimated.position
                #                     cur_check = np.array([pos.x_val, pos.y_val, pos.z_val])
                #                     self._update_ab_platform_state(cur_check)
                #                     self._update_ab_state_from_detection(
                #                         detector_facade, semantic_target, custom_texts, goal, cur_check
                #                     )
                #                     
                #                     # 🔥 关键修复：实时计算当前距离，使用最新位置（不使用stale cache）
                #                     # 🔥 如果get_cached_pose失败，不直接信任cur_check，而是尝试刷新
                #                     current_dist_to_goal_check = None
                #                     try:
                #                         # 尝试使用get_cached_pose获取最新位置（更可靠）
                #                         pose_fresh = self.api.get_cached_pose(max_age_s=1.0)
                #                         if pose_fresh is not None:
                #                             cur_fresh = np.array([pose_fresh[0], pose_fresh[1], pose_fresh[2]])
                #                             current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_fresh[:2]))
                #                             logger.debug(f"  🔄 [检查线程] 使用实时位置计算距离: {current_dist_to_goal_check:.1f}m")
                #                         else:
                #                             # 🔥 简化：get_cached_pose失败时，直接使用cur_check，不尝试刷新
                #                             # StatePoller已经在后台定期更新缓存，不需要手动刷新
                #                             logger.debug(f"  ⚠️ [检查线程] get_cached_pose返回None，使用cur_check（StatePoller会自动更新缓存）")
                #                             current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_check[:2]))
                #                     except Exception as e:
                #                         logger.debug(f"  ⚠️ [检查线程] 获取实时位置失败: {e}，使用cur_check（StatePoller会自动更新缓存）")
                #                         current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_check[:2]))
                #                     
                #                     # 🔥 验证距离合理性：如果距离明显不合理（<0.5m或>1000m），进入保守模式而不是强行替换
                #                     if current_dist_to_goal_check is not None:
                #                         if current_dist_to_goal_check < 0.5 or current_dist_to_goal_check > 1000.0:
                #                             # 🔥 简化：异常距离直接使用cur_check，不尝试刷新
                #                             # StatePoller已经在后台定期更新缓存，不需要手动刷新
                #                             logger.warning(f"  ⚠️ [检查线程] 距离计算异常（{current_dist_to_goal_check:.2f}m），使用cur_check（StatePoller会自动更新缓存）")
                #                             current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_check[:2]))
                #                     
                #                     if current_dist_to_goal_check is not None:
                #                         if self.ab_state.should_exit_B_to_A(current_distance=current_dist_to_goal_check):
                #                             logger.info(f"  ✅ B→A回退条件满足，回退到A阶段（当前距离={current_dist_to_goal_check:.1f}m）")
                #                             switched_to_a_event.set()
                #                             break
                #                 except Exception as e:
                #                     logger.debug(f"B→A回退检查异常: {e}")
                #             
                #             _time_module.sleep(0.5)
                #     
                #     check_thread = threading.Thread(target=check_exit_condition, daemon=True)
                #     check_thread.start()
                
                # 🔥 P1修复：B阶段始终使用避障（移除距离判断）
                # 根据距离调整超时和速度
                original_max_speed = self.avoidance.max_speed
                
                try:
                    # 🔥 B-2保险丝：只在局部修改max_speed，确保finally恢复
                    self.avoidance.max_speed = phase_b_speed
                    
                    # 🔥 B-4保险丝：检查点云数据是否足够
                    # 如果点云不足，直接fallback到move_to_position
                    pc_check = self.avoidance.get_pointcloud_local(max_range=10.0)
                    if pc_check is None or len(pc_check) < 10:
                        logger.warning("  ⚠️ B阶段：点云数据不足，fallback到move_to_position")
                        
                        # 🔥 关键修复：检查IOLoop是否死锁，如果死锁则使用非阻塞方式
                        # 但首先尝试使用缓存获取位置，避免完全无法移动
                        ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False)
                        if ioloop_deadlocked:
                            logger.warning("  ⚠️ IOLoop已死锁，使用move_by_velocity非阻塞方式移动")
                            try:
                                # 🔥 关键修复：优先使用缓存获取位置，避免完全无法移动
                                pose = self.api.get_cached_pose(max_age_s=2.0)
                                if pose is None:
                                    # 缓存为空，等待StatePoller更新（不手动刷新，避免共享内存错误）
                                    logger.debug(f"  ⚠️ B阶段：缓存为空，等待StatePoller更新（不手动刷新）")
                                    _time_module.sleep(0.2)  # 短暂等待StatePoller更新
                                    pose = self.api.get_cached_pose(max_age_s=2.0)
                                
                                if pose:
                                    cur = np.array(pose)
                                else:
                                    # 缓存也失败，尝试get_state_safe（可能返回stale cache）
                                    state = self.api.get_state_safe(max_age_s=5.0)  # 放宽到5秒
                                    if state:
                                        pos = state.kinematics_estimated.position
                                        cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                                    else:
                                        logger.warning("  ⚠️ 无法获取任何位置信息（缓存和state都失败），跳过此航点")
                                        success = False
                                        # 无法获取位置，无法计算方向，直接退出try块
                                        raise Exception("无法获取位置信息")
                                
                                direction = mid_goal[:2] - cur[:2]
                                dist = np.linalg.norm(direction)
                                if dist > 0.1:
                                    direction_norm = direction / dist
                                    # 使用move_by_velocity非阻塞移动
                                    vx = float(direction_norm[0] * phase_b_speed)
                                    vy = float(direction_norm[1] * phase_b_speed)
                                    # 🔥 关键修复：B阶段应该保持在phase_b_altitude高度，不应该主动调整高度
                                    # 只在高度偏差较大时（>2m）才调整，且调整速度要慢
                                    height_error = abs(mid_goal[2] - cur[2])
                                    if height_error > 2.0:
                                        # 高度偏差较大，缓慢调整（速度限制在0.5m/s以内）
                                        vz = float(np.clip((mid_goal[2] - cur[2]) * 0.3, -0.5, 0.5))
                                    else:
                                        # 高度偏差较小，保持当前高度（vz=0）
                                        vz = 0.0
                                    # 估算到达时间
                                    estimated_time = dist / phase_b_speed
                                    estimated_time = min(estimated_time, 5.0)
                                    
                                    # 🔥 关键修复：IOLoop死锁时，先检查缓存年龄
                                    # 如果缓存太旧（>10s），说明StatePoller也无法工作
                                    # 注意：time模块已在文件顶部导入，不要在这里再次import
                                    cache_age = _time_module.time() - self.api._state_cache_ts if hasattr(self.api, '_state_cache_ts') and self.api._state_cache_ts > 0 else 999.0
                                    recovery_success = True  # 默认假设不需要恢复
                                    
                                    if cache_age > 10.0:
                                        logger.warning(f"  ⚠️ IOLoop死锁且缓存太旧（{cache_age:.1f}s > 10s），StatePoller也无法工作")
                                        # 🔥 尝试恢复：停止并重启StatePoller（可能有助于恢复IOLoop）
                                        recovery_success = False
                                        try:
                                            if hasattr(self.api, 'stop_state_poller'):
                                                logger.info("  🔄 尝试重启StatePoller以恢复IOLoop...")
                                                self.api.stop_state_poller()
                                                _time_module.sleep(0.5)  # 等待停止
                                                if hasattr(self.api, 'start_state_poller'):
                                                    self.api.start_state_poller(5.0)  # 🔥 P0-3修复：使用5Hz而不是20Hz，避免死锁
                                                    _time_module.sleep(0.5)  # 等待启动
                                                    logger.info("  ✓ StatePoller已重启，等待恢复...")
                                                    # 等待一小段时间，看是否能恢复
                                                    _time_module.sleep(1.0)
                                                    # 再次检查缓存年龄
                                                    cache_age_after = _time_module.time() - self.api._state_cache_ts if hasattr(self.api, '_state_cache_ts') and self.api._state_cache_ts > 0 else 999.0
                                                    if cache_age_after > 15.0:
                                                        logger.warning(f"  ⚠️ StatePoller重启后缓存仍太旧（{cache_age_after:.1f}s > 15s），放弃当前航点")
                                                        recovery_success = False
                                                    else:
                                                        logger.info(f"  ✓ StatePoller重启成功，缓存年龄={cache_age_after:.1f}s，继续尝试移动")
                                                        recovery_success = True
                                                else:
                                                    logger.warning("  ⚠️ 无法重启StatePoller（方法不存在），放弃当前航点")
                                                    recovery_success = False
                                            else:
                                                logger.warning("  ⚠️ 无法停止StatePoller（方法不存在），放弃当前航点")
                                                recovery_success = False
                                        except Exception as e:
                                            logger.warning(f"  ⚠️ 重启StatePoller失败: {e}，放弃当前航点")
                                            recovery_success = False
                                    
                                    # 🔥 关键修复：IOLoop死锁时，尝试使用非阻塞方式移动（如果恢复成功或缓存不太旧）
                                    if recovery_success:
                                        # 缓存不太旧，或者恢复成功，继续尝试移动
                                        # 🔥 关键修复：IOLoop死锁时，尝试使用非阻塞方式移动
                                        # 但需要验证命令是否真正执行
                                        logger.info(f"  🔥 IOLoop死锁时使用move_by_velocity（通过_rpc包装）: vx={vx:.2f}, vy={vy:.2f}, vz={vz:.2f}, duration={estimated_time:.2f}")
                                        
                                        # 🔥 关键修复：IOLoop死锁时，直接调用底层API可能也无法工作
                                        # 因为底层还是需要IOLoop。我们需要更激进的方法：使用线程+超时
                                        import threading
                                        move_success = [False]  # 使用列表以便在线程中修改
                                        move_error = [None]
                                        move_future = [None]  # 存储Future对象
                                        
                                        def try_move():
                                            """在单独线程中尝试发送移动命令"""
                                            try:
                                                # 🔥 关键修复：使用api.move_by_velocity方法，它会：
                                                # 1. 检查控制租约
                                                # 2. 使用_rpc包装（避免IOLoop死锁）
                                                # 3. 处理Z冻结等特殊情况
                                                fut = self.api.move_by_velocity(
                                                    vx, vy, vz, 
                                                    duration=estimated_time,
                                                    owner="HierarchicalNavigator"
                                                )
                                                move_future[0] = fut
                                                if fut is not None:
                                                    move_success[0] = True
                                                    logger.info(f"  ✓ move_by_velocity命令已发送（Future={fut}）")
                                                else:
                                                    move_error[0] = "move_by_velocity返回None（可能没有控制租约）"
                                                    logger.warning("  ⚠️ move_by_velocity返回None（可能没有控制租约），命令可能未发送")
                                            except Exception as e:
                                                move_error[0] = str(e)
                                                error_str = str(e)
                                                if "IOLoop" in error_str or "already running" in error_str:
                                                    logger.warning(f"  ⚠️ move_by_velocity失败（IOLoop死锁）: {e}")
                                                else:
                                                    logger.warning(f"  ⚠️ move_by_velocity失败（其他错误）: {e}")
                                        
                                        # 在单独线程中尝试发送命令（超时1秒）
                                        move_thread = threading.Thread(target=try_move, daemon=True)
                                        move_thread.start()
                                        move_thread.join(timeout=1.0)
                                        
                                        if move_success[0] and move_future[0] is not None:
                                            # 命令已发送，等待执行
                                            logger.info(f"  ✓ IOLoop死锁时移动命令已发送（Future={move_future[0]}），等待{estimated_time:.2f}秒")
                                            # 🔥 关键修复：即使命令发送成功，在IOLoop死锁时也可能无法执行
                                            # 所以我们需要验证：等待后检查位置是否变化
                                            _time_module.sleep(estimated_time)
                                            # 🔥 验证：尝试获取当前位置，检查是否真的移动了
                                            try:
                                                # 尝试从缓存获取位置（不触发IOLoop）
                                                pose_after = self.api.get_cached_pose(max_age_s=10.0)  # 放宽到10秒，因为IOLoop死锁时缓存可能很旧
                                                if pose_after:
                                                    logger.info(f"  ✓ 移动后位置: {pose_after[:3]}")
                                                    # 🔥 关键修复：再次检查缓存年龄，如果太旧（>15s），说明移动后StatePoller仍无法工作，放弃当前航点
                                                    cache_age_after = _time_module.time() - self.api._state_cache_ts if hasattr(self.api, '_state_cache_ts') and self.api._state_cache_ts > 0 else 0
                                                    if cache_age_after > 15.0:
                                                        logger.warning(f"  ⚠️ IOLoop死锁且缓存太旧（{cache_age_after:.1f}s > 15s），StatePoller仍无法工作，放弃当前航点")
                                                        success = False  # 返回False，让搜索继续下一个航点
                                                    else:
                                                        success = True
                                                else:
                                                    logger.warning("  ⚠️ 无法获取移动后位置，假设移动失败")
                                                    success = False
                                            except Exception as e:
                                                logger.warning(f"  ⚠️ 验证移动位置失败: {e}，假设移动失败")
                                                success = False
                                            if success:
                                                logger.info(f"  ✓ IOLoop死锁时移动命令已发送，等待{estimated_time:.2f}秒完成")
                                        else:
                                            # 命令发送失败
                                            error_msg = move_error[0] if move_error[0] else "超时或返回None"
                                            logger.warning(f"  ⚠️ IOLoop死锁时移动命令发送失败: {error_msg}，无法移动")
                                            # 🔥 关键修复：IOLoop死锁时无法移动，返回False，让系统使用其他策略（如继续搜索航点）
                                            success = False
                                else:
                                    success = True  # 已经到达
                            except Exception as e:
                                logger.warning(f"  ⚠️ IOLoop死锁时非阻塞移动失败: {e}")
                                success = False
                        else:
                            # IOLoop正常，使用正常的move_to_position
                            future = self.api.move_to_position(
                                float(mid_goal[0]), 
                                float(mid_goal[1]), 
                                float(mid_goal[2]), 
                                velocity=phase_b_speed, 
                                owner="HierarchicalNavigator"
                            )
                            # 🔥 B-1保险丝：future判空再join
                            if future is not None:
                                try:
                                    # Future.join()不支持timeout参数，使用普通join
                                    safe_wait_future(future, timeout_sec=12.0)
                                    success = True  # 只有join成功才认为成功
                                except Exception as e:
                                    logger.warning(f"  ⚠️ B阶段move_to_position等待异常: {e}")
                                    # 🔥 修复：IOLoop死锁时不应该假设成功，应该返回失败
                                    if "IOLoop" in str(e) or "already running" in str(e):
                                        logger.error(f"  ❌ B阶段move_to_position失败（IOLoop死锁），返回失败")
                                        success = False
                                        # 不能使用break（不在循环中），设置success=False让外层处理
                                    else:
                                        success = True  # 其他异常，假设成功（向后兼容）
                            else:
                                # future为None，说明move_to_position被拒绝（可能是IOLoop死锁）
                                logger.error(f"  ❌ B阶段move_to_position返回None（可能IOLoop死锁），返回失败")
                                success = False
                    else:
                        # 点云足够，使用避障
                        # 🔥 B-3保险丝：根据距离调整超时，近距离用更短超时
                        if horizontal_dist_to_mid < 5.0:
                            # 近距离：最多6秒（60次迭代，10Hz控制频率）
                            max_iterations = int(6.0 * self.avoidance.control_freq)
                            # 降低速度，更谨慎
                            self.avoidance.max_speed = min(phase_b_speed, 1.5)  # 限制在1.5m/s
                        else:
                            # 远距离：正常超时
                            max_iterations = int(30.0 * self.avoidance.control_freq)
                        
                        # 🔥 关键修复：B阶段执行过程中，定期检查是否应该回退到A阶段
                        # 🔥 同时增加实时距离检测频率，及时响应目标停止
                        # MinimalAvoidance是循环执行的，我们需要在循环中检查
                        # 但由于MinimalAvoidance是黑盒，我们只能在外层循环检查
                        check_interval = 0.5  # 🔥 从1.0秒降低到0.5秒，提高响应频率
                        distance_update_interval = 1.0  # 🔥 每1秒重新估计一次距离
                        last_check_time = _time_module.time()
                        last_distance_update_time = _time_module.time()
                        switched_to_a = False
                        last_goal_position = goal.copy()  # 记录上次目标位置，用于检测目标是否移动
                        
                        # 🔥 修复：B阶段应该先执行移动，在移动过程中再检查是否进入B→C转换
                        # 而不是在开始时就检查，导致没有实际移动
                        success = False
                        max_attempts = 3
                        for attempt in range(max_attempts):
                            if timed_out():
                                break
                            
                            # 🔥 关键修复：在B阶段飞行过程中，定期重新估计目标位置
                            # 如果目标停止移动，应该及时更新目标位置并调整飞行方向
                            current_time = _time_module.time()
                            if detector_facade and semantic_target and (current_time - last_distance_update_time >= distance_update_interval):
                                try:
                                    # 获取最新检测，重新估计目标位置
                                    all_images = self.api.get_all_rgb_images()
                                    if all_images:
                                        front_image = all_images.get('front')
                                        if front_image is not None:
                                            detection_result = detector_facade.detect(
                                                image=front_image,
                                                semantic_target=semantic_target,
                                                custom_texts=custom_texts,
                                                task="coarse",
                                                mode="yolo_only"
                                            )
                                            detections = detection_result.get('bbox_list', []) if detection_result else []
                                            if detections:
                                                best_det = max(detections, key=lambda d: d.get('confidence', 0))
                                                from modules.vision.target_state_estimator import TargetStateEstimator
                                                estimator = TargetStateEstimator(self.api)
                                                from utils.quaternion_utils import quaternion_to_yaw
                                                ori = self.api.get_orientation()
                                                if ori:
                                                    yaw_rad = quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=False)
                                                    state = self.api.get_state_safe(max_age_s=0.5)
                                                    if state:
                                                        pos = state.kinematics_estimated.position
                                                        cur_pos = (pos.x_val, pos.y_val, pos.z_val)
                                                        target_state = estimator.estimate(best_det, cur_pos, yaw_rad)
                                                        if target_state and target_state.position is not None:
                                                            # 计算新估计的目标位置
                                                            new_goal_estimate = target_state.position
                                                            # 检查目标位置是否变化（目标是否移动）
                                                            goal_position_change = np.linalg.norm(np.array(new_goal_estimate[:2]) - np.array(last_goal_position[:2]))
                                                            if goal_position_change > 2.0:  # 目标移动超过2m
                                                                logger.info(f"  📍 检测到目标位置变化（{goal_position_change:.1f}m），更新目标位置")
                                                                goal = np.array([new_goal_estimate[0], new_goal_estimate[1], goal[2]])  # 保持原高度
                                                                last_goal_position = goal.copy()
                                                                # 更新mid_goal
                                                                mid_goal = np.array([goal[0], goal[1], -self.phase_b_altitude])
                                                                logger.info(f"  ✓ 目标位置已更新: ({goal[0]:.2f}, {goal[1]:.2f})")
                                                            elif goal_position_change < 0.5:  # 目标基本停止
                                                                logger.debug(f"  ⚠️ 目标基本停止（位置变化{goal_position_change:.1f}m < 0.5m），准备进入C阶段")
                                                last_distance_update_time = current_time
                                except Exception as e:
                                    logger.debug(f"  B阶段实时距离更新失败: {e}")
                            
                            # 🔥 修复：先执行移动，在移动过程中再检查B→C转换条件
                            # 使用MinimalAvoidance的move_to_goal，它会循环执行直到到达目标
                            # 🔥 关键修复：临时修改MinimalAvoidanceOptimized的owner为HierarchicalNavigator，确保命令不被拒绝
                            original_owner = getattr(self.avoidance, 'owner', None)
                            
                            # 🔥 关键修复：根据任务类型调整B阶段停止阈值，避免飞过目标
                            # tire/wheel任务需要更精确的停止（0.8m），其他任务使用默认1.5m
                            original_arrival_threshold = self.avoidance.config.get('arrival_threshold', 1.5)
                            try:
                                # 检查是否是tire/wheel任务
                                task_lower = (task_description or "").lower()
                                
                                if "tire" in task_lower or "wheel" in task_lower:
                                    # tire/wheel任务：使用更小的停止阈值（0.8m），避免飞过
                                    self.avoidance.config['arrival_threshold'] = 0.8
                                    logger.info(f"  🔧 B阶段：tire/wheel任务，使用更小的停止阈值0.8m（避免飞过）")
                                else:
                                    # 其他任务：使用默认阈值1.5m
                                    self.avoidance.config['arrival_threshold'] = 1.5
                                
                                self.avoidance.owner = "HierarchicalNavigator"  # 临时修改owner
                                success = self.avoidance.move_to_goal(
                                    tuple(mid_goal),
                                    max_iterations=max_iterations  # 使用动态计算的超时
                                )
                            finally:
                                # 恢复原始owner和arrival_threshold
                                if original_owner:
                                    self.avoidance.owner = original_owner
                                self.avoidance.config['arrival_threshold'] = original_arrival_threshold
                            
                            # 🔥 B-3保险丝：如果已经接近目标（<1m），直接break成功
                            if success:
                                try:
                                    state_check = self.api.get_state_safe(max_age_s=0.5)
                                    pos_check = state_check.kinematics_estimated.position
                                    cur_check = np.array([pos_check.x_val, pos_check.y_val, pos_check.z_val])
                                    horizontal_dist_check = np.linalg.norm((mid_goal[:2] - cur_check[:2]))
                                    
                                    if horizontal_dist_check < 1.0:
                                        logger.info(f"  ✓ Phase B 已接近目标（{horizontal_dist_check:.2f}m < 1m），直接成功")
                                        break
                                except:
                                    pass
                            
                            # 在执行后检查（移动过程中或移动完成后）
                            if detector_facade and semantic_target:
                                try:
                                    # 🔥 关键修复：优先使用get_cached_pose获取实时位置，避免使用stale cache
                                    # 🔥 如果get_cached_pose失败，不直接信任cur_check，而是尝试刷新
                                    cur_check = None
                                    try:
                                        pose_fresh = self.api.get_cached_pose(max_age_s=1.0)
                                        if pose_fresh is not None:
                                            cur_check = np.array([pose_fresh[0], pose_fresh[1], pose_fresh[2]])
                                            logger.debug(f"  🔄 B阶段：使用实时位置 (get_cached_pose): {cur_check[:2]}")
                                        else:
                                            # 🔥 简化：get_cached_pose失败时，直接fallback到getMultirotorState，不尝试刷新
                                            # StatePoller已经在后台定期更新缓存，不需要手动刷新
                                            logger.debug(f"  ⚠️ B阶段：get_cached_pose返回None，fallback到getMultirotorState（StatePoller会自动更新缓存）")
                                            state = self.api.getMultirotorState()
                                            if state is None:
                                                continue  # 跳过此次循环
                                            pos = state.kinematics_estimated.position
                                            cur_check = np.array([pos.x_val, pos.y_val, pos.z_val])
                                    except Exception as e:
                                        logger.debug(f"  ⚠️ B阶段：获取实时位置失败: {e}，fallback到getMultirotorState（StatePoller会自动更新缓存）")
                                        state = self.api.getMultirotorState()
                                        if state is None:
                                            continue
                                        pos = state.kinematics_estimated.position
                                        cur_check = np.array([pos.x_val, pos.y_val, pos.z_val])
                                    
                                    if cur_check is None:
                                        continue  # 跳过此次循环
                                    
                                    current_dist_to_goal = np.linalg.norm((goal[:2] - cur_check[:2]))
                                    
                                    self._update_ab_platform_state(cur_check)
                                    self._update_ab_state_from_detection(
                                        detector_facade, semantic_target, custom_texts, goal, cur_check
                                    )
                                    
                                    # 🔥 关键修复：优化B→C切换条件
                                    # 1. 降低距离阈值：从10m降低到8m，提高切换精度
                                    # 2. 增加实时距离估计：在B阶段飞行过程中定期重新估计距离
                                    # 3. 如果目标停止移动，应该更快响应
                                    
                                    # 🔥 实时重新估计距离（使用最新检测）
                                    real_time_distance = current_dist_to_goal
                                    if detector_facade and semantic_target:
                                        try:
                                            # 获取最新检测结果，重新估计距离
                                            all_images = self.api.get_all_rgb_images()
                                            if all_images:
                                                # 使用front视角重新检测并估计距离
                                                front_image = all_images.get('front')
                                                if front_image is not None:
                                                    detection_result = detector_facade.detect(
                                                        image=front_image,
                                                        semantic_target=semantic_target,
                                                        custom_texts=custom_texts,
                                                        task="coarse",
                                                        mode="yolo_only"
                                                    )
                                                    detections = detection_result.get('bbox_list', []) if detection_result else []
                                                    if detections:
                                                        # 使用最佳检测重新估计距离
                                                        best_det = max(detections, key=lambda d: d.get('confidence', 0))
                                                        from modules.vision.target_state_estimator import TargetStateEstimator
                                                        estimator = TargetStateEstimator(self.api)
                                                        # 🔥 关键修复：使用get_state_safe获取yaw，避免IOLoop死锁
                                                        try:
                                                            state_for_yaw = self.api.get_state_safe(max_age_s=0.5)
                                                            if state_for_yaw:
                                                                import airsim
                                                                orientation = state_for_yaw.kinematics_estimated.orientation
                                                                _, _, yaw_rad = airsim.to_eularian_angles(orientation)
                                                                target_state = estimator.estimate(best_det, tuple(cur_check), yaw_rad)
                                                                if target_state and target_state.distance is not None:
                                                                    # 使用重新估计的距离
                                                                    real_time_distance = target_state.distance
                                                                    logger.debug(f"  🔄 实时距离重新估计: {current_dist_to_goal:.1f}m → {real_time_distance:.1f}m")
                                                        except Exception as yaw_err:
                                                            logger.debug(f"  获取yaw失败（用于距离估计）: {yaw_err}，跳过实时距离估计")
                                        except Exception as e:
                                            logger.debug(f"  实时距离估计失败: {e}，使用原距离")
                                    
                                    # 条件1：area_ratio必须足够大（>= 3e-4，更严格）
                                    # 条件2：距离必须足够近（<8m，从10m降低以提高精度）
                                    # 🔥 关键修复：使用更可靠的距离估计，避免因距离估计错误导致过早进入C阶段
                                    area_ratio_ok = hasattr(self.ab_state, 'area_ratio_big') and self.ab_state.area_ratio_big >= 3e-4
                                    
                                    # 使用更保守的距离判断：同时检查real_time_distance和current_dist_to_goal
                                    # 只有当两者都<8m时才认为距离足够近
                                    dist_ok_realtime = real_time_distance < 8.0
                                    dist_ok_geometric = current_dist_to_goal < 8.0
                                    dist_ok = dist_ok_realtime and dist_ok_geometric
                                    
                                    # 如果距离估计不一致，记录警告
                                    if abs(real_time_distance - current_dist_to_goal) > 2.0:
                                        logger.warning(f"  ⚠️ 距离估计不一致：实时估计={real_time_distance:.1f}m，几何距离={current_dist_to_goal:.1f}m，差异={abs(real_time_distance - current_dist_to_goal):.1f}m，使用更保守的估计")
                                        # 使用更大的距离值，更保守
                                        dist_ok = min(real_time_distance, current_dist_to_goal) < 8.0
                                    
                                    # 🔥 Step 3回退：B阶段循环中不提前进入B→C过渡，等循环结束后再判断
                                    # 继续B阶段循环，不在这里提前进入C阶段
                                    
                                    # 🔥 已禁用：B阶段主循环中的B→A回退检查
                                    # 原因：在IOLoop死锁时频繁调用API导致卡顿，且距离<30m时已禁用回退，此检查意义不大
                                    # ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False)
                                    # if not ioloop_deadlocked:
                                    #     # 🔥 关键修复：实时计算当前距离，使用最新位置（不使用stale cache）
                                    #     # 优先使用get_cached_pose获取最新位置，如果失败则使用cur_check
                                    #     current_dist_to_goal_check = None
                                    #     try:
                                    #         # 尝试使用get_cached_pose获取最新位置（更可靠）
                                    #         pose_fresh = self.api.get_cached_pose(max_age_s=1.0)
                                    #         if pose_fresh is not None:
                                    #             cur_fresh = np.array([pose_fresh[0], pose_fresh[1], pose_fresh[2]])
                                    #             current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_fresh[:2]))
                                    #             logger.debug(f"  🔄 使用实时位置计算距离: {current_dist_to_goal_check:.1f}m (位置: {cur_fresh[:2]})")
                                    #         else:
                                    #             # fallback到cur_check
                                    #             current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_check[:2]))
                                    #             logger.debug(f"  ⚠️ 使用cur_check计算距离: {current_dist_to_goal_check:.1f}m (可能stale)")
                                    #     except Exception as e:
                                    #         logger.debug(f"  ⚠️ 获取实时位置失败: {e}，使用cur_check")
                                    #         current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_check[:2]))
                                    #     
                                    #     # 🔥 验证距离合理性：如果距离明显不合理（<0.5m或>1000m），进入保守模式而不是强行替换
                                    #     if current_dist_to_goal_check is not None:
                                    #         if current_dist_to_goal_check < 0.5 or current_dist_to_goal_check > 1000.0:
                                    #             # 🔥 关键修复：异常距离 → 不要"强行修正"，而是"进入保守模式/等待刷新"
                                    #             logger.warning(f"  ⚠️ 距离计算异常（{current_dist_to_goal_check:.2f}m），使用cur_check（StatePoller会自动更新缓存）")
                                    #             current_dist_to_goal_check = np.linalg.norm((goal[:2] - cur_check[:2]))
                                    #     
                                    #     if current_dist_to_goal_check is not None:
                                    #         if self.ab_state.should_exit_B_to_A(current_distance=current_dist_to_goal_check):
                                    #             logger.info(f"  ✅ B→A回退条件满足，回退到A阶段（当前距离={current_dist_to_goal_check:.1f}m）")
                                    #             switched_to_a = True
                                    #             skip_phase_a = False
                                    #             break
                                    # else:
                                    #     logger.debug(f"  ⚠️ IOLoop死锁，跳过B→A回退检查（避免频繁调用不可靠的API）")
                                except Exception as e:
                                    logger.debug(f"B阶段检查异常: {e}")
                                    pass
                            
                            # 🔥 修复：移动已经在上面执行了，这里只需要检查结果
                            if success:
                                logger.info(f"  ✓ Phase B 移动成功（尝试 {attempt + 1}/{max_attempts}）")
                                break
                            else:
                                logger.debug(f"  ⚠️ Phase B 移动失败（尝试 {attempt + 1}/{max_attempts}），继续尝试")
                            
                            _time_module.sleep(0.5)  # 短暂等待后重试
                        
                        if switched_to_a:
                            # 已回退到A阶段，跳过后续B阶段逻辑
                            pass
                        elif not success:
                            # 🔥 B-1保险丝：如果避障失败且距离很近（<3m），fallback到move_to_position
                            if horizontal_dist_to_mid < 3.0:
                                logger.warning("  ⚠️ Phase B: avoidance 失败，尝试 move_to_position 作为回退")
                                fut = self.api.move_to_position(float(mid_goal[0]), float(mid_goal[1]), float(mid_goal[2]), velocity=phase_b_speed, owner="HierarchicalNavigator")
                                # 🔥 B-1保险丝：future判空再join
                                if fut is not None:
                                    try:
                                        safe_wait_future(fut, timeout_sec=10.0)
                                        success = True
                                    except Exception as e:
                                        logger.warning(f"  ⚠️ B阶段fallback move_to_position等待异常: {e}")
                                        success = False
                                else:
                                    logger.warning("  ⚠️ B阶段fallback move_to_position返回None")
                                    success = False
                finally:
                    # 恢复原始速度
                    self.avoidance.max_speed = original_max_speed
                
                # 🔥 修复：如果B阶段fallback move_to_position失败（IOLoop死锁），直接返回False
                # 这样可以让搜索继续到下一个航点，而不是卡在原地
                if pc_check is None or len(pc_check) < 10:
                    # 这是fallback分支，检查success
                    if not success:
                        logger.error(f"  ❌ B阶段fallback move_to_position失败，返回False，继续搜索下一个航点")
                        return False
                    
                # 如果回退到A阶段，恢复到A阶段参数并重新执行A阶段逻辑
                if switched_to_a:
                    print("  🔄 B阶段提前结束，回退到A阶段")
                    # 恢复到A阶段高度和速度
                    a_params = self.ab_state.get_A_phase_params()
                    self.phase_a_cruise_altitude = a_params['altitude']
                    self.phase_a_speed = a_params['speed']
                    
                    # 重新执行A阶段移动（简化：直接移动到目标上空A阶段高度）
                    try:
                        # 🔥 修复：使用_rpc包装的getMultirotorState()方法，避免IOLoop死锁
                        state = self.api.getMultirotorState()
                        if state is None:
                            raise Exception("无法获取状态")
                        pos = state.kinematics_estimated.position
                        cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                        a_goal = np.array([goal[0], goal[1], -self.phase_a_cruise_altitude])
                        print(f"  🔄 重新执行A阶段：移动到目标上空 {self.phase_a_cruise_altitude}m")
                        fut = self.api.move_to_position(float(a_goal[0]), float(a_goal[1]), float(a_goal[2]), velocity=self.phase_a_speed, owner="HierarchicalNavigator")
                        # 🔥 B-1保险丝：future判空再join
                        if fut is not None:
                            try:
                                safe_wait_future(fut, timeout_sec=30.0)
                            except Exception as e:
                                logger.warning(f"  ⚠️ B→A回退后A阶段move_to_position等待异常: {e}")
                        else:
                            logger.warning("  ⚠️ B→A回退后A阶段move_to_position返回None")
                        # 重新设置skip_phase_a=False，让后续逻辑知道需要重新进入A阶段
                        skip_phase_a = False
                    except Exception as e:
                        logger.warning(f"B→A回退后重新执行A阶段失败: {e}")
                        # 如果失败，继续执行后续逻辑
            
                # 🔥 关键修复：B阶段完成后，检查距离，如果 < 3m 进入C阶段
                # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                state = self.api.get_state_safe(max_age_s=0.5)
                pos = state.kinematics_estimated.position
                cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                horizontal_dist_to_goal_after_b = np.linalg.norm((goal[:2] - cur[:2]))
                
                # 🔥 Part 1: 门控：如果allow_c_stage=False，直接返回成功（Search阶段不进入C阶段）
                if not allow_c_stage:
                    logger.info(f"[NAV] allow_c_stage=False -> skip B→C and C-stage (search waypoint nav), dist={horizontal_dist_to_goal_after_b:.2f}m")
                    return True
                
                if horizontal_dist_to_goal_after_b < 3.0:
                    print(f"  ⚡ B阶段完成后，距离目标 {horizontal_dist_to_goal_after_b:.1f}m < 3m，准备进入C阶段")
                    if not skip_phase_c:
                        # 🔥 Step 3回退：使用prepare_b_to_c_transition，而不是TransitionController
                        if detector_facade and semantic_target:
                            try:
                                transition_state = prepare_b_to_c_transition(
                                    api=self.api,
                                    detector_facade=detector_facade,
                                    semantic_target=semantic_target,
                                    target_position_estimate=tuple(goal),
                                    custom_texts=custom_texts,
                                    task_description=task_description
                                )
                                if transition_state:
                                    logger.info(f"✅ B→C转换准备成功，进入C阶段：最佳视角={transition_state.best_view}")
                                    return self._execute_phase_c(
                                        goal, overall_timeout, start_time,
                                        transition_state=transition_state,
                                        detector_facade=detector_facade,
                                        semantic_target=semantic_target,
                                        custom_texts=custom_texts,
                                        task_description=task_description,
                                        **kwargs  # 🔥 Part 4: 透传VLM参数
                                    )
                                else:
                                    logger.warning("⚠️ B→C转换准备失败，返回False")
                                    return False
                            except Exception as e:
                                logger.error(f"⚠️ B→C转换准备异常: {e}")
                                return False
                        else:
                            # 没有检测器参数，使用距离判断（向后兼容）
                            return self._execute_phase_c(goal, overall_timeout, start_time, **kwargs)  # 🔥 Part 4: 透传VLM参数
                    else:
                        return True
            except Exception as e:
                print(f"  ⚠️ Phase B 异常（忽略继续）：{e}")

            # Phase C：精确靠近（除非 skip_phase_c）
            if not skip_phase_c:
                # 🔥 Step 3回退：使用prepare_b_to_c_transition，而不是TransitionController
                if detector_facade and semantic_target:
                    try:
                        transition_state = prepare_b_to_c_transition(
                            api=self.api,
                            detector_facade=detector_facade,
                            semantic_target=semantic_target,
                            target_position_estimate=tuple(goal),
                            custom_texts=custom_texts,
                            task_description=task_description
                        )
                        if transition_state:
                            logger.info(f"✅ B→C转换准备成功，进入C阶段：最佳视角={transition_state.best_view}")
                            return self._execute_phase_c(
                                goal, overall_timeout, start_time,
                                transition_state=transition_state,
                                detector_facade=detector_facade,
                                semantic_target=semantic_target,
                                custom_texts=custom_texts,
                                task_description=task_description
                            )
                        else:
                            # 🔥 修复：即使prepare失败，如果detector_facade和semantic_target存在，仍然尝试使用新C阶段
                            # 新C阶段可以处理"没有检测到目标"的情况（使用weak_fullframe或micro-scan）
                            if detector_facade and semantic_target:
                                logger.warning("⚠️ B→C转换准备失败，但detector_facade和semantic_target存在，尝试使用新C阶段（无transition_state）")
                                return self._execute_phase_c(
                                    goal, overall_timeout, start_time,
                                    transition_state=None,  # 没有transition_state，新C阶段会处理
                                    detector_facade=detector_facade,
                                    semantic_target=semantic_target,
                                    custom_texts=custom_texts,
                                    task_description=task_description,
                                    **kwargs  # 🔥 Part 4: 透传VLM参数
                                )
                            else:
                                logger.warning("⚠️ B→C转换准备失败，且detector_facade或semantic_target为None，返回False")
                                return False
                    except Exception as e:
                        logger.error(f"⚠️ B→C转换准备异常: {e}")
                        import traceback
                        logger.exception("详细错误信息")
                        return False
            else:
                # 没有检测器参数，使用距离判断（向后兼容）
                try:
                    # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                    state = self.api.get_state_safe(max_age_s=0.5)
                    pos = state.kinematics_estimated.position
                    cur = np.array([pos.x_val, pos.y_val, pos.z_val])
                    horizontal_dist = np.linalg.norm((goal[:2] - cur[:2]))
                    if horizontal_dist < 10.0:
                        return self._execute_phase_c(
                            goal, overall_timeout, start_time, 
                            transition_state=None,
                            **kwargs  # 🔥 Part 4: 透传VLM参数
                        )
                    else:
                        return False
                except:
                    return self._execute_phase_c(
                        goal, overall_timeout, start_time, 
                        transition_state=None,
                        **kwargs  # 🔥 Part 4: 透传VLM参数
                    )
        finally:
            # 🔥 P0-1修复：在fly_to结束时释放lease（只有自己获取的lease才释放）
            if lease_acquired_by_self:
                release_lease(lease_owner)
    
    def _get_recommended_height_for_transition(self, 
                                               semantic_target: Optional[str] = None) -> float:
        """
        根据目标类型推荐B→C过渡高度
        
        Args:
            semantic_target: 语义目标（如"red_car"）
        
        Returns:
            推荐高度（米）
        """
        if semantic_target:
            target_lower = semantic_target.lower()
            if any(keyword in target_lower for keyword in ["wheel", "tire"]):
                return 1.0
            elif any(keyword in target_lower for keyword in ["plate", "license", "trash", "bin", "can", "sign", "marker"]):
                return 1.5
            elif any(keyword in target_lower for keyword in ["car", "vehicle", "person", "bench", "chair"]):
                return 2.5
            # 大目标（3.0m）：建筑物、大型车辆等
            elif any(keyword in target_lower for keyword in ["building", "house", "truck", "bus"]):
                logger.info(f"  📏 根据semantic_target='{semantic_target}'推荐高度: 3.0m（大目标）")
                return 3.0
        
        # 🔥 默认：2.0m
        logger.info(f"  📏 使用默认推荐高度: 2.0m")
        return 2.0
    
    def _execute_phase_c(self,
                         goal: np.ndarray,
                         overall_timeout: Optional[float],
                         start_time: float,
                         transition_state: Optional[BToCTransitionState] = None,
                         detector_facade=None,
                         semantic_target: Optional[str] = None,
                         custom_texts: Optional[list] = None,
                         task_description: str = "inspect",
                         c0_retry_count: int = 0,
                         max_c0_retries: int = 2,
                         use_new_c_stage: bool = True,
                         **kwargs) -> bool:  # 🔥 Part 4: 接收VLM参数
        """
        Phase C：精确靠近阶段
        逐级下降到目标高度，并验证每个阶段的高度误差和水平误差。

        Args:
            c0_retry_count: C0阶段重试次数（用于递归调用）
            max_c0_retries: C0阶段最大重试次数（默认2次）
        """
        # 🔥 关键修复：在C阶段入口处添加超时保护，避免深度图卡死影响整个导航流程
        import threading
        c_stage_result = [None]  # 用于存储结果
        c_stage_exception = [None]  # 用于存储异常

        def run_c_stage():
            try:
                c_stage_result[0] = self._execute_phase_c_impl(
                    goal, overall_timeout, start_time, transition_state,
                    detector_facade, semantic_target, custom_texts, task_description,
                    c0_retry_count, max_c0_retries, use_new_c_stage, **kwargs
                )
            except Exception as e:
                c_stage_exception[0] = e

        # 创建线程运行C阶段，设置超时
        c_stage_thread = threading.Thread(target=run_c_stage, daemon=True)
        c_stage_thread.start()
        c_stage_thread.join(timeout=30.0)  # C阶段最多运行30秒

        if c_stage_thread.is_alive():
            logger.warning("⚠️ C阶段超时（30秒，可能深度图卡死），强制终止并返回失败")
            print("⚠️ C阶段超时（30秒，可能深度图卡死），强制终止并返回失败")
            return False

        if c_stage_exception[0]:
            logger.error(f"⚠️ C阶段异常: {c_stage_exception[0]}")
            print(f"⚠️ C阶段异常: {c_stage_exception[0]}")
            return False

        return c_stage_result[0]

    def _execute_phase_c_impl(self,
                         goal: np.ndarray,
                         overall_timeout: Optional[float],
                         start_time: float,
                         transition_state: Optional[BToCTransitionState] = None,
                         detector_facade=None,
                         semantic_target: Optional[str] = None,
                         custom_texts: Optional[list] = None,
                         task_description: str = "inspect",
                         c0_retry_count: int = 0,
                         max_c0_retries: int = 2,
                         use_new_c_stage: bool = True,
                         **kwargs) -> bool:  # 🔥 Part 4: 接收VLM参数
        """
        Phase C：精确靠近阶段（实际实现）
        """
        logger.info("  🎯 Phase C：精确靠近阶段开始（视觉伺服）")
        print("  🎯 Phase C：精确靠近阶段开始（视觉伺服）")
        if transition_state:
            logger.info(f"    转换状态：最佳视角={transition_state.best_view}, area_ratio={transition_state.area_ratio:.6f}, 当前高度={transition_state.current_height:.2f}m")
            print(f"    转换状态：最佳视角={transition_state.best_view}, area_ratio={transition_state.area_ratio:.6f}, 当前高度={transition_state.current_height:.2f}m")
        
        # 🔥 Feature Flag分流：使用新的C阶段模块（C0/C1/C2/C3）或legacy
        use_new = self.config.get('use_new_c_stage', True)  # 从配置读取，默认True
        c_stage_version = self.config.get('c_stage_version', 'new_modular')  # 默认new_modular
        
        # 🔥 关键修复：即使detector_facade或semantic_target为None，也尝试使用新C阶段（如果配置允许）
        # 因为新C阶段有更好的视觉伺服逻辑，即使没有检测器也能进行基本的视觉伺服
        if use_new and c_stage_version == "new_modular":
            # 如果detector_facade或semantic_target为None，记录警告但继续尝试
            if not detector_facade:
                logger.warning("  ⚠️ detector_facade为None，新C阶段可能无法正常工作")
            if not semantic_target:
                logger.warning("  ⚠️ semantic_target为None，新C阶段可能无法正常工作")
            
            # 🔥 修复：即使detector_facade或semantic_target为None，也尝试使用新C阶段
            # 因为新C阶段有P0-1高度初始化，可以正确下降，而legacy C阶段下降速度太慢且容易卡死
            # 如果参数不完整，新C阶段会记录警告但继续执行
            if True:  # 总是尝试使用新C阶段（即使参数不完整）
                try:
                    from modules.vision.c_stage import CStageController, CStageConfig
                    # 🔥 使用完整版C阶段（C0/C1/C2/C3）
                    from modules.vision.c_stage.manager import CStageManager
                    from modules.vision.c_stage.detector_adapter import DetectorFacadeAdapter
                    
                    logger.info(f"CStage selected: new_modular (C0/C1/C2/C3)")
                    print(f"CStage selected: new_modular (C0/C1/C2/C3)")
                    
                    # 创建C阶段控制器
                    # 🔥 修复：C阶段模块不获取lease，使用HierarchicalNavigator已有的lease
                    # 因为HierarchicalNavigator在fly_to开始时已经获取了lease
                    controller = CStageController(
                        api=self.api,
                        owner="HierarchicalNavigator",
                        lease_ttl_s=300.0
                    )
                    # 🔥 修复：不调用acquire_lease，因为HierarchicalNavigator已经持有lease
                    # controller.acquire_lease()  # 注释掉，使用已有的lease
                    
                    # 🔥 修复：即使detector_facade或semantic_target为None，也创建detector_adapter
                    # 如果detector_facade为None，创建一个空的detector_adapter（会记录警告但继续执行）
                    if not detector_facade:
                        logger.warning("  ⚠️ detector_facade为None，创建空的DetectorAdapter（新C阶段可能无法正常检测）")
                        # 创建一个空的detector_adapter（所有方法返回None或空列表）
                        class EmptyDetectorAdapter:
                            def detect_from_camera(self, controller, camera, target):
                                return None
                            def detect(self, image, semantic_target=None, custom_texts=None, task="coarse", mode="yolo_only"):
                                return {"bbox_list": []}
                        detector_adapter = EmptyDetectorAdapter()
                    else:
                        # 创建检测器适配器
                        detector_adapter = DetectorFacadeAdapter(
                            detector_facade=detector_facade,
                            semantic_target=semantic_target,
                            custom_texts=custom_texts
                        )
                    
                    # 🔥 修复：如果semantic_target为None，使用默认值
                    if not semantic_target:
                        logger.warning("  ⚠️ semantic_target为None，使用默认值'unknown'（新C阶段可能无法正常工作）")
                        semantic_target = "unknown"
                    
                    # 创建C阶段配置
                    config = CStageConfig()
                    if overall_timeout:
                        remaining_time = overall_timeout - (_time_module.time() - start_time)
                        if remaining_time > 0:
                            config.max_total_timeout = min(remaining_time, 120.0)
                    
                    # 如果transition_state提供了best_view，初始化C0状态
                    initial_state = None
                    if transition_state and transition_state.best_view:
                        from modules.vision.c_stage.types import CStageState
                        from modules.vision.c_stage.utils import calculate_yaw_for_view
                        import airsim
                        
                        initial_state = CStageState()
                        initial_state.best_camera = transition_state.best_view
                        initial_state.current_stage = "C0"
                        
                        # 🔥 关键修复：如果B→C转换提供了target_bbox，直接使用作为anchor_bbox
                        # 这样C0阶段就不需要重新检测，避免检测阈值过高导致失败
                        if transition_state.target_bbox:
                            initial_state.anchor_bbox = transition_state.target_bbox
                            initial_state.anchor_ts = time.monotonic()  # 记录anchor时间戳
                            initial_state.last_good_bbox = transition_state.target_bbox
                            logger.info(f"  ✓ C0初始状态：使用B→C转换提供的anchor_bbox（best_camera={transition_state.best_view}）")
                        
                        # 🔥 传递目标位置估计，用于C1阶段主动靠近
                        if transition_state.target_position_estimate:
                            initial_state.target_position_estimate = transition_state.target_position_estimate
                            logger.info(f"  ✓ C0初始状态：使用B→C转换提供的target_position_estimate={transition_state.target_position_estimate}")
                        
                        # 计算best_yaw_rad
                        try:
                            api_state = self.api.get_state_safe(max_age_s=0.5)
                            orientation = api_state.kinematics_estimated.orientation
                            _, _, current_yaw_rad = airsim.to_eularian_angles(orientation)
                            initial_state.best_yaw_rad = calculate_yaw_for_view(
                                transition_state.best_view,
                                current_yaw_rad
                            )
                        except:
                            initial_state.best_yaw_rad = 0.0
                        
                        # 初始化其他状态
                        initial_state.last_detection_ts = time.monotonic()
                    
                    # 🔥 Part 4: 提取VLM参数（从kwargs）
                    vlm_question = kwargs.get("vlm_question")
                    expected_value = kwargs.get("expected_value")
                    task_intent = kwargs.get("task_intent")
                    answer_type = kwargs.get("answer_type")
                    evidence_target = kwargs.get("evidence_target")
                    
                    # 🔥 日志：记录参数传递情况
                    has_vlm_q = "Y" if vlm_question else "N"
                    logger.info(f"[C:enter] passthrough: task_intent={task_intent}, evidence_target={evidence_target}, answer_type={answer_type}, has_vlm_q={has_vlm_q}")
                    
                    # 🔥 修复：即使detector_facade或semantic_target为None，也创建detector_adapter
                    # 如果detector_facade为None，创建一个空的detector_adapter（会记录警告但继续执行）
                    if not detector_facade:
                        logger.warning("  ⚠️ detector_facade为None，创建空的DetectorAdapter（新C阶段可能无法正常检测）")
                        # 创建一个空的detector_adapter（所有方法返回None或空列表）
                        class EmptyDetectorAdapter:
                            def detect_from_camera(self, controller, camera, target):
                                return None
                            def detect(self, image, semantic_target=None, custom_texts=None, task="coarse", mode="yolo_only"):
                                return {"bbox_list": []}
                        detector_adapter = EmptyDetectorAdapter()
                    else:
                        detector_adapter = DetectorFacadeAdapter(
                            detector_facade=detector_facade,
                            semantic_target=semantic_target,
                            custom_texts=custom_texts
                        )
                    
                    # 🔥 修复：如果semantic_target为None，使用默认值
                    if not semantic_target:
                        logger.warning("  ⚠️ semantic_target为None，使用默认值'unknown'（新C阶段可能无法正常工作）")
                        semantic_target = "unknown"
                    
                    # 创建manager
                    manager = CStageManager(controller, detector_adapter, config)
                    
                    # 执行C阶段流程（传递VLM参数）
                    success = manager.run(
                        semantic_target=semantic_target, 
                        initial_state=initial_state,
                        vlm_question=vlm_question,
                        expected_value=expected_value,
                        task_intent=task_intent,
                        answer_type=answer_type,
                        evidence_target=evidence_target
                    )
                    
                    if success:
                        # 🔥 输出最终结果：照片路径和任务结果（只记录日志，不强制输出）
                        if initial_state:
                            photo_path = initial_state.final_photo_path
                            task_result = initial_state.final_task_result
                            if photo_path:
                                logger.info(f"  ✅ Phase C 完成：最终照片路径={photo_path}")
                            if task_result:
                                logger.info(f"  ✅ Phase C 完成：任务结果={task_result}")
                        else:
                            logger.info("  ✅ Phase C 完成（new_modular）")
                        
                        # 🔥 简化方案：C阶段完成后悬停，等待用户输入后再降落（不恢复高度，不自动降落）
                        logger.info("  🛬 C阶段完成，悬停等待用户输入（输入1后降落）...")
                        print("  🛬 C阶段完成，悬停等待用户输入（输入1后降落）...")
                        # 悬停（零速度）
                        try:
                            # 确保HierarchicalNavigator持有控制租约
                            from modules.control.control_lease import acquire_lease, get_current_lease_owner
                            current_owner = get_current_lease_owner()
                            if current_owner != "HierarchicalNavigator":
                                logger.info(f"  🔄 C阶段完成后，重新获取控制租约（当前owner={current_owner}）")
                                acquire_lease("HierarchicalNavigator", ttl=60.0)
                            
                            # 悬停
                            hover_future = self.api.hover(owner="HierarchicalNavigator")
                            if hover_future:
                                try:
                                    safe_wait_future(hover_future, timeout_sec=1.0)
                                except:
                                    pass
                            logger.info("  ✓ 已悬停，等待用户输入")
                            print("  ✓ 已悬停，等待用户输入")
                        except Exception as hover_err:
                            logger.warning(f"  ⚠️ 悬停失败: {hover_err}，继续执行")
                        
                        return True
                    else:
                        logger.warning("  ⚠️ Phase C 失败（new_modular），回退到legacy")
                        print("  ⚠️ Phase C 失败（new_modular），回退到legacy")
                        # 继续执行legacy实现
                except Exception as e:
                    logger.warning(f"  ⚠️ 新C阶段模块异常: {e}，回退到legacy")
                    print(f"  ⚠️ 新C阶段模块异常: {e}，回退到legacy")
                    import traceback
                    logger.debug(traceback.format_exc())
                    # 继续执行legacy实现
        
        # 🔥 Legacy实现（回退或use_new_c_stage=false）：根据best_view旋转yaw，让前视图对准目标（简化版C0实现）
        logger.info("CStage selected: legacy")
        print("CStage selected: legacy")
        if transition_state and transition_state.best_view:
            try:
                # 获取当前yaw
                # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                state = self.api.get_state_safe(max_age_s=0.5)
                orientation = state.kinematics_estimated.orientation
                import airsim
                _, _, current_yaw_rad = airsim.to_eularian_angles(orientation)
                current_yaw_deg = np.degrees(current_yaw_rad)
                
                # 根据best_view计算目标yaw偏移
                # AirSim坐标系：yaw=0表示正东（X轴正方向）
                # 相机视角偏移（相对于机头方向）：
                view_yaw_offsets = {
                    'front': 0.0,      # 前视：0°偏移
                    'left': -90.0,     # 左视：向左转90°（相对于机头）
                    'right': 90.0,     # 右视：向右转90°（相对于机头）
                    'back': 180.0,     # 后视：向后转180°（相对于机头）
                }
                
                best_view = transition_state.best_view.lower()
                if best_view in view_yaw_offsets:
                    yaw_offset_deg = view_yaw_offsets[best_view]
                    target_yaw_deg = current_yaw_deg + yaw_offset_deg
                    # 归一化到[-180, 180]
                    target_yaw_deg = ((target_yaw_deg + 180) % 360) - 180
                    
                    logger.info(f"  🔄 Phase C: 根据best_view={best_view}旋转yaw（当前={current_yaw_deg:.1f}°, 目标={target_yaw_deg:.1f}°, 偏移={yaw_offset_deg:.1f}°）")
                    print(f"  🔄 Phase C: 根据best_view={best_view}旋转yaw（当前={current_yaw_deg:.1f}°, 目标={target_yaw_deg:.1f}°）")
                    
                    # 如果偏移较大（>5°），执行旋转
                    if abs(yaw_offset_deg) > 5.0:
                            try:
                                # 使用rotate_to_yaw旋转到目标yaw（注意：rotate_to_yaw的参数是yaw_rad，不是yaw_deg）
                                import math
                                target_yaw_rad = math.radians(target_yaw_deg)
                                self.api.rotate_to_yaw(
                                    target_yaw_rad,
                                    timeout_sec=10.0,
                                    margin_deg=5.0,
                                    owner="HierarchicalNavigator"
                                )
                                
                                # 验证旋转结果
                                _time_module.sleep(0.5)  # 等待旋转完成
                                # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                                state_after = self.api.get_state_safe(max_age_s=0.5)
                                orientation_after = state_after.kinematics_estimated.orientation
                                _, _, yaw_after_rad = airsim.to_eularian_angles(orientation_after)
                                yaw_after_deg = np.degrees(yaw_after_rad)
                                yaw_error_deg = abs(((yaw_after_deg - target_yaw_deg + 180) % 360) - 180)
                                
                                if yaw_error_deg < 5.0:
                                    logger.info(f"  ✓ Phase C: Yaw对齐成功（误差={yaw_error_deg:.1f}° < 5°）")
                                    print(f"  ✓ Phase C: Yaw对齐成功（误差={yaw_error_deg:.1f}°）")
                                else:
                                    logger.warning(f"  ⚠️ Phase C: Yaw对齐误差较大（误差={yaw_error_deg:.1f}°），但继续执行")
                                    print(f"  ⚠️ Phase C: Yaw对齐误差较大（误差={yaw_error_deg:.1f}°），但继续执行")
                            except Exception as e:
                                logger.warning(f"  ⚠️ Phase C: Yaw旋转失败: {e}")
                                print(f"  ⚠️ Phase C: Yaw旋转失败: {e}")
                                
                                # 🔥 C0失败处理：如果C0阶段失败（yaw对齐失败），尝试重新触发B→C转换
                                if c0_retry_count < max_c0_retries and detector_facade and semantic_target:
                                    logger.info(f"  🔄 C0阶段失败（yaw对齐失败），尝试重新触发B→C转换（重试 {c0_retry_count + 1}/{max_c0_retries}）")
                                    print(f"  🔄 C0阶段失败（yaw对齐失败），尝试重新触发B→C转换（重试 {c0_retry_count + 1}/{max_c0_retries}）")
                                    
                                    try:
                                        # 🔥 Step 3回退：使用prepare_b_to_c_transition，而不是TransitionController
                                        new_transition_state = prepare_b_to_c_transition(
                                            api=self.api,
                                            detector_facade=detector_facade,
                                            semantic_target=semantic_target,
                                            target_position_estimate=tuple(goal),
                                            custom_texts=custom_texts,
                                            task_description=task_description,
                                )
                                        
                                        if new_transition_state:
                                            logger.info(f"  ✅ 重新触发B→C转换成功，重新进入C0阶段：最佳视角={new_transition_state.best_view}")
                                            print(f"  ✅ 重新触发B→C转换成功，重新进入C0阶段：最佳视角={new_transition_state.best_view}")
                                            return self._execute_phase_c(
                                                goal, overall_timeout, start_time,
                                                transition_state=new_transition_state,
                                                detector_facade=detector_facade,
                                                semantic_target=semantic_target,
                                                custom_texts=custom_texts,
                                                task_description=task_description,
                                                c0_retry_count=c0_retry_count + 1,
                                                max_c0_retries=max_c0_retries
                                            )
                                        else:
                                            # 重新触发B→C转换失败，回退到B阶段
                                            logger.warning(f"  ⚠️ 重新触发B→C转换失败，回退到B阶段")
                                            print(f"  ⚠️ 重新触发B→C转换失败（Gate未通过），回退到B阶段")
                                            return False
                                    except Exception as e2:
                                        logger.error(f"  ⚠️ 重新触发B→C转换异常: {e2}，回退到B阶段")
                                        print(f"  ⚠️ 重新触发B→C转换异常: {e2}，回退到B阶段")
                                        return False
                                else:
                                    # 已达到最大重试次数，回退到B阶段
                                    if c0_retry_count >= max_c0_retries:
                                        logger.warning(f"  ⚠️ C0阶段失败且已达到最大重试次数（{max_c0_retries}），回退到B阶段")
                                        print(f"  ⚠️ C0阶段失败且已达到最大重试次数（{max_c0_retries}），回退到B阶段")
                                        return False
                                    else:
                                        # 没有检测器参数，无法重新触发B→C转换，继续执行
                                        logger.warning(f"  ⚠️ Phase C: Yaw旋转失败，但无法重新触发B→C转换（缺少检测器参数），继续执行")
                                        print(f"  ⚠️ Phase C: Yaw旋转失败，但无法重新触发B→C转换（缺少检测器参数），继续执行")
                    else:
                        logger.info(f"  ✓ Phase C: Yaw已对齐（偏移={yaw_offset_deg:.1f}° < 5°），无需旋转")
                        print(f"  ✓ Phase C: Yaw已对齐（偏移={yaw_offset_deg:.1f}°），无需旋转")
                else:
                    logger.warning(f"  ⚠️ Phase C: 未知的best_view={best_view}，跳过yaw对齐")
            except Exception as e:
                logger.warning(f"  ⚠️ Phase C: Yaw对齐过程异常: {e}，继续执行")
                print(f"  ⚠️ Phase C: Yaw对齐过程异常: {e}，继续执行")
        
        # 🔥 关键修复：在C阶段使用MinimalAvoidance前，更新其owner为HierarchicalNavigator
        # 这样MinimalAvoidance的API调用才能通过租约检查
        if hasattr(self.avoidance, 'owner'):
            original_owner = self.avoidance.owner
            self.avoidance.owner = "HierarchicalNavigator"
            logger.debug(f"  ✓ 更新MinimalAvoidance.owner: {original_owner} → HierarchicalNavigator")
        
        try:
            gx, gy, gz = goal
        except Exception:
            logger.error("  ⚠️ Phase C: goal 非法")
            print("  ⚠️ Phase C: goal 非法")
            return False

        # 🔥 关键修复：如果距离和高度都合适，直接进行视觉伺服，而不是反复上升下降
        try:
            # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
            state = self.api.get_state_safe(max_age_s=0.5)
            pos = state.kinematics_estimated.position
            current_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
            current_z = pos.z_val
            # NED坐标系：z向下为正，高度 = -z
            current_height = -current_z if current_z < 0 else abs(current_z)
            target_height = -gz if gz < 0 else abs(gz)
            height_diff = abs(current_height - target_height)
            
            # 计算水平距离
            horizontal_dist = np.linalg.norm(current_pos[:2] - goal[:2])
            
            print(f"  🔍 Phase C 检查: 当前高度={current_height:.2f}m, 目标高度={target_height:.2f}m, 高度差={height_diff:.2f}m, 水平距离={horizontal_dist:.2f}m")
            
            # 🔥 优化：如果距离<3m且高度在合理范围（1.5-3.5m），直接进行视觉伺服，不执行分步下降
            if horizontal_dist < 3.0 and 1.5 <= current_height <= 3.5:
                logger.info(f"  ✓ 距离合适（{horizontal_dist:.1f}m < 3m）且高度合适（{current_height:.1f}m在1.5-3.5m），直接进行视觉伺服（旋转平移微调）")
                print(f"  ✓ 距离合适（{horizontal_dist:.1f}m < 3m）且高度合适（{current_height:.1f}m在1.5-3.5m），直接进行视觉伺服（旋转平移微调）")
                
                # 🔥 如果有detector_facade和semantic_target，尝试使用新C阶段进行视觉伺服
                if detector_facade and semantic_target:
                    logger.info("  🔄 尝试使用新C阶段进行视觉伺服...")
                    try:
                        from modules.vision.c_stage import CStageController, CStageConfig
                        from modules.vision.c_stage.manager import CStageManager
                        from modules.vision.c_stage.detector_adapter import DetectorFacadeAdapter
                        
                        controller = CStageController(
                            api=self.api,
                            owner="HierarchicalNavigator",
                            lease_ttl_s=300.0
                        )
                        detector_adapter = DetectorFacadeAdapter(
                            detector_facade=detector_facade,
                            semantic_target=semantic_target,
                            custom_texts=custom_texts
                        )
                        config = CStageConfig()
                        if overall_timeout:
                            remaining_time = overall_timeout - (_time_module.time() - start_time)
                            if remaining_time > 0:
                                config.max_total_timeout = min(remaining_time, 120.0)
                        
                        manager = CStageManager(controller, detector_adapter, config)
                        success = manager.run(semantic_target=semantic_target, initial_state=None)
                        
                        if success:
                            logger.info("  ✅ Phase C 完成（视觉伺服）")
                            # C阶段完成后直接返回，不处理降落（由外层处理）
                            if initial_state is None:
                                # 只执行拍照和VLM，不处理降落
                                self._execute_c_stage_post_actions(
                                    detector_facade=detector_facade,
                                    semantic_target=semantic_target
                                )
                            return True
                    except Exception as e:
                        logger.warning(f"  ⚠️ 新C阶段视觉伺服失败: {e}，继续使用legacy逻辑")
                
                # 🔥 如果没有新C阶段，使用legacy逻辑：只进行旋转平移微调，不上升下降
                logger.info("  🔄 使用legacy逻辑进行旋转平移微调...")
                # 只进行yaw旋转和水平微调，不改变高度
                if transition_state and transition_state.best_view:
                    # 已经在上面的代码中处理了yaw旋转
                    pass
                
                # 使用MinimalAvoidance进行水平微调（不改变高度）
                original_phase = getattr(self.avoidance, "phase", "SEARCH")
                original_forbid = getattr(self.avoidance, "forbid_descend", True)
                original_arrival_threshold = self.avoidance.config.get('arrival_threshold', 1.5)
                try:
                    self.avoidance.phase = "C"
                    self.avoidance.forbid_descend = True  # 禁止下降，只进行水平微调
                    self.avoidance.safe_height = current_height  # 保持当前高度
                    # 🔥 修复：C阶段微调时，使用更严格的到达阈值（0.3m），确保进行平移和旋转微调
                    self.avoidance.config['arrival_threshold'] = 0.3
                    
                    # 目标位置（保持当前高度，只改变水平位置）
                    goal_with_current_height = np.array([gx, gy, current_pos[2]])
                    success = self.avoidance.move_to_goal(
                        tuple(goal_with_current_height),
                        max_iterations=int(10.0 * self.avoidance.control_freq)  # 10秒超时
                    )
                finally:
                    self.avoidance.phase = original_phase
                    self.avoidance.forbid_descend = original_forbid
                    self.avoidance.config['arrival_threshold'] = original_arrival_threshold
                
                if success:
                    logger.info("  ✅ Phase C 完成（旋转平移微调）")
                    # C阶段完成后直接返回，不处理降落（由外层处理）
                    self._execute_c_stage_post_actions(
                        detector_facade=detector_facade,
                        semantic_target=semantic_target
                    )
                else:
                    logger.warning("  ⚠️ 旋转平移微调失败，继续执行分步下降")
        except Exception as e:
            print(f"  ⚠️ Phase C 检查失败: {e}")
            height_diff = 999.0  # 无法获取，执行分步下降
        
        # 如果高度差 < 3m，直接移动到目标位置，不执行分步下降
        if height_diff < 3.0:
            print(f"  ➤ Phase C: 高度差较小({height_diff:.2f}m < 3.0m)，直接移动到目标位置，跳过分步下降")
            # 🔥 关键修复：如果目标高度接近地面（gz >= -2.0），使用安全高度（-2.0m）而不是地面
            if gz >= -2.0:  # 目标高度在地面或接近地面
                safe_gz = -2.0  # 使用安全高度2.0m
                logger.info(f"  🔧 Phase C: 目标高度接近地面（gz={gz:.2f}），使用安全高度 {safe_gz:.2f}m（直接移动）")
                print(f"  🔧 Phase C: 目标高度接近地面（gz={gz:.2f}），使用安全高度 {safe_gz:.2f}m（直接移动）")
                goal_with_alt = np.array([gx, gy, safe_gz])
            else:
                goal_with_alt = np.array([gx, gy, gz])
            
            # 🔥 C阶段避障优化：减小避障参数，允许更接近目标
            original_phase = getattr(self.avoidance, "phase", "SEARCH")
            original_repulsive_range = getattr(self.avoidance, "apf_repulsive_range", 4.0)
            original_arrival_threshold = self.avoidance.config.get('arrival_threshold', 1.5)
            
            try:
                # C阶段特殊设置
                self.avoidance.phase = "C"
                self.avoidance.apf_repulsive_range = 2.0  # 减小斥力范围（从4.0m减到2.0m）
                self.avoidance.config['arrival_threshold'] = 0.8  # 减小到达阈值（从1.5m减到0.8m）
                
                success = self.avoidance.move_to_goal(
                    tuple(goal_with_alt),
                    max_iterations=int(15.0 * self.avoidance.control_freq)  # 增加超时时间
                )
            finally:
                # 恢复参数
                self.avoidance.phase = original_phase
                self.avoidance.apf_repulsive_range = original_repulsive_range
                self.avoidance.config['arrival_threshold'] = original_arrival_threshold
            
            if success:
                logger.info("  ✔ Phase C 完成（直接移动）")
                # C阶段完成后直接返回，不处理降落（由外层处理）
                self._execute_c_stage_post_actions(
                    detector_facade=detector_facade,
                    semantic_target=semantic_target
                )
            else:
                print(f"  ⚠️ Phase C 直接移动失败，回退到分步下降")
        
        # 目标高度（最终高度）
        # 🔥 关键修复：如果目标高度接近地面（gz >= -2.0），使用安全高度（-2.0m）而不是地面
        # 这样可以避免无人机下降到地面，保持合理的观察高度
        if gz >= -2.0:  # 目标高度在地面或接近地面
            final_alt = -2.0  # 使用安全高度2.0m
            logger.info(f"  🔧 Phase C: 目标高度接近地面（gz={gz:.2f}），使用安全高度 {final_alt:.2f}m")
            print(f"  🔧 Phase C: 目标高度接近地面（gz={gz:.2f}），使用安全高度 {final_alt:.2f}m")
        else:
            final_alt = gz  # 使用目标高度

        # 逐级下降高度列表（只在需要下降时使用）
        step_alt_list = [
            -10.0,          # 中高空
            -7.0,           # 过渡
            final_alt        # 最终（使用目标高度或安全高度）
        ]

        for target_alt in step_alt_list:
            # 超时检查
            if overall_timeout is not None and (_time_module.time() - start_time) > overall_timeout:
                print("  ⚠️ Phase C 超时")
                return False

            print(f"  ➤ Phase C: 下降到高度 {target_alt:.2f}")

            # 🔥 关键修复：使用 MinimalAvoidance 进行安全下降（带避障）
            try:
                # 获取当前位置
                # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                state = self.api.get_state_safe(max_age_s=0.5)
                pos = state.kinematics_estimated.position
                cur = np.array([pos.x_val, pos.y_val, pos.z_val])
            except Exception:
                cur = np.array([gx, gy, -10.0])  # 默认值
            
            # 目标位置
            goal_with_alt = np.array([gx, gy, target_alt])
            
            # 使用 MinimalAvoidance 安全下降（会使用点云和下视图避障）
            # 🔥 P0修复：使用显式phase/forbid_descend标志，不再用safe_height推断阶段
            # 🔥 C阶段避障优化：保存原始参数，C阶段使用更小的避障参数
            original_phase = getattr(self.avoidance, "phase", "SEARCH")
            original_forbid = getattr(self.avoidance, "forbid_descend", True)
            original_floor = getattr(self.avoidance, "min_safe_height", 3.0)
            original_safe_height = self.avoidance.safe_height
            original_max_speed = self.avoidance.max_speed
            original_repulsive_range = getattr(self.avoidance, "apf_repulsive_range", 4.0)
            original_arrival_threshold = self.avoidance.config.get('arrival_threshold', 1.5)
            
            try:
                target_height_abs = abs(target_alt)
                
                # ✅ C阶段：允许下降，设置真实安全底线
                # 🔥 C阶段避障优化：减小斥力范围，允许更接近目标
                
                # C阶段特殊设置
                self.avoidance.phase = "C"
                self.avoidance.forbid_descend = False  # C阶段允许下降
                self.avoidance.min_safe_height = 3.0  # 真实地面保护底线
                self.avoidance.safe_height = max(target_height_abs, 3.0)  # 至少3m安全高度
                self.avoidance.max_speed = min(self.avoidance.max_speed, 2.0)  # 下降时限制速度
                
                # 🔥 C阶段避障优化：减小斥力范围（从4.0m减到2.0m），允许更接近目标
                # 这样可以避免目标被误判为障碍物，同时仍然检测目标外的障碍物
                self.avoidance.apf_repulsive_range = 2.0
                
                # 🔥 C阶段避障优化：减小到达阈值（从1.5m减到0.8m），允许更精确接近
                self.avoidance.config['arrival_threshold'] = 0.8
                
                # 使用 MinimalAvoidance 移动到目标高度
                success = self.avoidance.move_to_goal(
                    tuple(goal_with_alt),
                    max_iterations=int(15.0 * self.avoidance.control_freq)  # 15秒超时
                )
                
                # 恢复参数
                self.avoidance.phase = original_phase
                self.avoidance.forbid_descend = original_forbid
                self.avoidance.min_safe_height = original_floor
                self.avoidance.safe_height = original_safe_height
                self.avoidance.max_speed = original_max_speed
                self.avoidance.apf_repulsive_range = original_repulsive_range
                self.avoidance.config['arrival_threshold'] = original_arrival_threshold
                
                if not success:
                    print(f"    ⚠️ Phase C: 使用避障下降失败，尝试直接下降")
                    # 回退：直接下降（但速度更慢）
                    try:
                        future = self.api.move_to_position(
                            float(gx),
                            float(gy),
                            float(target_alt),
                            velocity=1.0,  # 更慢的速度
                            owner="HierarchicalNavigator"
                        )
                        try:
                            if future:
                                safe_wait_future(future, timeout_sec=10.0)
                            else:
                                logger.warning("    ⚠️ move_to_position返回None（可能被拒绝），跳过join")
                        except Exception as e:
                            logger.warning(f"    ⚠️ join异常: {e}，继续验证位置")
                    except Exception as e:
                        print(f"    ⚠️ Phase C 移动异常: {e}")
                        continue
            except Exception as e:
                print(f"    ⚠️ Phase C 避障下降异常: {e}，回退到直接下降")
                # 回退：直接下降
                try:
                    future = self.api.move_to_position(
                        float(gx),
                        float(gy),
                        float(target_alt),
                        velocity=1.0,
                        owner="HierarchicalNavigator"
                    )
                    try:
                        if future:
                            safe_wait_future(future, timeout_sec=10.0)
                        else:
                            logger.warning("    ⚠️ move_to_position返回None（可能被拒绝），跳过join")
                    except Exception:
                        print("    ⚠️ join 超时，继续验证位置")
                except Exception as e2:
                    print(f"    ⚠️ Phase C 移动异常: {e2}")
                    continue

            # 等效"位置验证"步骤
            t0 = _time_module.time()
            valid = False
            while _time_module.time() - t0 < 8.0:
                try:
                    # 🔥 P0-2修复：使用get_state_safe()，确保状态永不返回None
                    state = self.api.get_state_safe(max_age_s=0.5)
                    pos = state.kinematics_estimated.position
                    cx, cy, cz = pos.x_val, pos.y_val, pos.z_val
                except Exception:
                    _time_module.sleep(0.2)
                    continue

                alt_err = abs(cz - target_alt)
                horiz_err = np.linalg.norm([gx - cx, gy - cy])

                if alt_err < 1.0 and horiz_err < 2.0:
                    valid = True
                    break

                _time_module.sleep(0.25)

            if not valid:
                print("    ⚠️ Phase C: 高度或水平位置偏差过大，但继续下降流程")

        # 全部下降完成后悬停
        try:
            safe_wait_future(self.api.client.hoverAsync(), timeout_sec=2.0)
        except:
            pass

        logger.info("  ✔ Phase C 完成")
        # C阶段完成后直接返回，不处理降落（由外层处理）
        self._execute_c_stage_post_actions(
            detector_facade=detector_facade,
            semantic_target=semantic_target
        )
    
    def _execute_c_stage_post_actions(self,
                                      detector_facade=None,
                                      semantic_target: Optional[str] = None) -> None:
        """
        C阶段完成后的后处理：拍照（不处理降落，由外层处理）
        
        Args:
            detector_facade: 检测器facade
            semantic_target: 语义目标
        """
        photo_path = None
        task_result = None
        
        try:
            # 1. 拍照
            if detector_facade:
                logger.info("📸 C阶段完成，开始拍照...")
                try:
                    # 获取最佳相机（优先front，fallback到downward）
                    best_camera = "front"
                    try:
                        img = self.api.get_front_rgb()
                        if img is None:
                            best_camera = "downward"
                            # 🔥 修复：使用get_all_rgb_images获取downward图像
                            all_images = self.api.get_all_rgb_images()
                            if all_images:
                                img = all_images.get('downward')
                    except Exception as e:
                        logger.warning(f"⚠️ 获取front图像失败: {e}，尝试downward")
                        best_camera = "downward"
                        # 🔥 修复：使用get_all_rgb_images获取downward图像
                        try:
                            all_images = self.api.get_all_rgb_images()
                            if all_images:
                                img = all_images.get('downward')
                        except Exception as e2:
                            logger.warning(f"⚠️ 获取downward图像也失败: {e2}")
                            img = None
                    
                    if img is not None:
                        # 保存照片
                        from pathlib import Path
                        import numpy as np
                        import cv2
                        from datetime import datetime
                        
                        output_dir = Path("output")
                        output_dir.mkdir(exist_ok=True)
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        photo_filename = f"c_stage_{timestamp}_{best_camera}.jpg"
                        photo_path = str(output_dir / photo_filename)
                        
                        # 保存为JPG
                        cv2.imwrite(photo_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                        logger.info(f"✅ 照片已保存: {photo_path}")
                    else:
                        logger.warning("⚠️ 无法获取图像，跳过拍照")
                except Exception as e:
                    logger.warning(f"⚠️ 拍照失败: {e}")
            
            
            # C阶段完成后直接返回，不处理降落（由外层处理）
            return True
        
        except Exception as e:
            logger.warning(f"⚠️ C阶段后处理异常: {e}，继续执行")
            import traceback
            logger.debug(traceback.format_exc())
        
        return True

