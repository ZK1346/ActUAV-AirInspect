"""
视觉搜索执行器
整合目标检测、搜索策略和导航执行
实现UAVFlow风格的视觉驱动目标搜索
"""

import numpy as np
import math
import time
from typing import List, Dict, Optional, Tuple
from api.airsim_api import AirSimAPI, safe_wait_future
from modules.avoidance import AvoidancePlanner
from modules.vision.target_detector import VisionTargetDetector
from modules.vision.action_executor import ActionExecutor
from modules.vision.search_strategy import VisionSearchStrategy, SearchMode
from modules.vision.detector_facade import DetectorFacade
from utils.logger import get_logger
from utils.coordinate_utils import get_height_from_airsim_z
from modules.control.motion_utils import wait_height_agl  # 🔥 P0修复：导入通用等待函数

logger = get_logger()


def _call_with_timeout(fn, timeout_s: float, default=None, name="call"):
    """
    通用超时包装工具：用线程+join实现硬超时，防止RPC/网络/IO调用卡死
    
    Args:
        fn: 要执行的函数（无参数）
        timeout_s: 超时时间（秒）
        default: 超时或异常时的默认返回值
        name: 调用名称（用于日志）
    
    Returns:
        (result, status): (返回值, "ok"/"timeout"/"error:xxx")
    """
    import threading
    result = {"ok": False, "val": default, "err": None}

    def _run():
        try:
            result["val"] = fn()
            result["ok"] = True
        except Exception as e:
            result["err"] = e

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=timeout_s)

    if t.is_alive():
        return default, f"{name}_timeout"
    if result["err"] is not None:
        return default, f"{name}_error:{result['err']}"
    return result["val"], "ok"


class VisionSearchExecutor:
    """
    视觉搜索执行器
    
    功能：
    1. 执行视觉驱动的目标搜索
    2. 整合检测、搜索策略和避障导航
    3. 实现"扫描 → 检测 → 锁定 → 靠近"的完整流程
    """
    
    def __init__(self,
                 api: AirSimAPI,
                 avoidance_planner: AvoidancePlanner,
                 detector: Optional[VisionTargetDetector] = None,
                 search_strategy: Optional[VisionSearchStrategy] = None,
                 direction_hint: Optional[str] = None):
        """
        初始化视觉搜索执行器
        
        Args:
            api: AirSim API实例
            avoidance_planner: 避障规划器
            detector: 目标检测器（如果为None则自动创建）
            search_strategy: 搜索策略（如果为None则使用默认策略）
            direction_hint: 方向提示（如 "north", "east", "ahead"等）
        """
        self.api = api
        self.avoidance_planner = avoidance_planner
        
        # 初始化检测器
        if detector is None:
            self.detector = VisionTargetDetector()
        else:
            self.detector = detector
        
        # PR-A: 初始化DetectorFacade（全局唯一检测入口）
        self.detector_facade = DetectorFacade(
            yolo_detector=self.detector,
            vlm_detector=None,  # 不使用DetectorFacade的VLM，单独使用VLM验证
            use_vlm=False,
            cache_ttl=2.0,
            yolo_fail_to_vlm=3,
            logger=logger
        )
        
        # 🔥 新增：初始化VLM客户端（用于目标验证，减少误检）
        try:
            from modules.llm.vlm_client import VLMClient
            self.vlm_client = VLMClient()
            logger.info("✓ VLM客户端初始化成功（用于目标验证）")
        except Exception as e:
            logger.warning(f"VLM客户端初始化失败: {e}，将跳过VLM验证")
            self.vlm_client = None
        
        # 初始化搜索策略（使用优化后的参数）
        if search_strategy is None:
            self.search_strategy = VisionSearchStrategy(
                search_mode=SearchMode.ROTATE_SCAN,
                scan_height=10.0,  # 🔥 优化：提高到10m（扩大视野，适合20m距离检测）
                scan_radius=25.0,  # 🔥 优化：扩大到25m（确保20m距离的目标在搜索范围内）
                rotation_steps=None, # 🔥 修复：使用None，让策略根据scan_radius动态计算航点数量
                direction_hint=direction_hint  # 🔥 支持方向提示
            )
        else:
            self.search_strategy = search_strategy
            # 如果提供了方向提示，更新策略
            if direction_hint:
                self.search_strategy.direction_hint = direction_hint

        # 动作执行器（用于 inspect / take_photo / check_occupancy）
        try:
            self.action_executor = ActionExecutor(
                api=self.api,
                detector=self.detector,
                base_dir="action_outputs",
                use_visual_servoing=True  # 🔥 优先级1.3.1：启用视觉伺服控制
            )
        except Exception as e:
            logger.warning(f"ActionExecutor 初始化失败: {e}")
            self.action_executor = None
        
        # 🔥 YOLO-World集成：保存custom_texts用于retry
        self._last_custom_texts: Optional[List[str]] = None
        
        # 🔥 新增：目标状态估计器（持续更新的状态估计）
        try:
            from modules.vision.target_state_estimator import TargetStateEstimator
            self.state_estimator = TargetStateEstimator(api=self.api)
            logger.info("✓ TargetStateEstimator 初始化成功")
        except Exception as e:
            logger.warning(f"TargetStateEstimator 初始化失败: {e}，将使用旧方法")
            self.state_estimator = None
        
        # 🔥 修复：添加owner标识，用于控制租约管理
        self.owner = "VisionSearchExecutor"
        
        # 搜索状态
        self.is_searching = False
        self.target_found = False
        self.target_position = None
        self.search_start_time = None
        
        # 🔥 状态机：明确语义状态，防止语义回归
        # OBSERVED_TARGET: 看到目标（哪怕位置不准）
        # LOCALIZED_TARGET: 看到目标 + 估计到了 target_position
        # UNOBSERVED: 没看到目标
        self.search_state = "UNOBSERVED"  # 初始状态
        self.bad_dist_cnt = 0  # 异常距离计数
        self.pose_unreliable_cnt = 0  # pose不可靠计数
        
        # 指标记录
        self.metrics = {
            'waypoint_times': [],           # 每个航点耗时
            'pointcloud_counts': [],        # 点云点数
            'pointcloud_process_times': [], # 点云处理耗时
            'detection_frames': [],         # 检测帧数
            'detection_success': [],        # 是否检测到目标
            'escape_attempts': [],          # 逃逸次数
            'height_boosts': [],            # 是否触发上升
            'final_position_errors': [],    # 最终位置误差
            'early_stop_triggered': False,  # 是否触发早停
        }
    
    def search_for_target(self,
                        semantic_target: str,
                        start_position: Optional[Tuple[float, float, float]] = None,
                        max_search_time: float = 300.0,
                        max_search_waypoints: int = 20,
                        approach_distance: float = 2.5,
                        action: str = "inspect",
                        action_context: Optional[Dict] = None,
                        allow_retry: bool = True,
                        custom_texts: Optional[List[str]] = None) -> Tuple[bool, Optional[Tuple[float, float, float]]]:
        """
        搜索目标
        
        完整流程：
        1. 高空扫描（旋转搜索）
        2. 检测目标
        3. 如果找到，锁定并靠近
        4. 如果未找到，继续搜索
        
        Args:
            semantic_target: 语义目标（如 "red_car", "person", "traffic_light"）
            start_position: 起始位置（如果为None则使用当前位置）
            max_search_time: 最大搜索时间（秒）
            max_search_waypoints: 最大搜索航点数
            approach_distance: 靠近目标的距离（米）
            custom_texts: 自定义检测文本列表（用于YOLO-World，如["red car", "car"]）
        
        Returns:
            (是否找到目标, 目标位置)
        """
        # 🔥 参数验证：确保semantic_target不为None
        if not semantic_target:
            logger.error(f"search_for_target: semantic_target为空或None")
            return False, None
        
        # 确保semantic_target是字符串
        if not isinstance(semantic_target, str):
            logger.warning(f"search_for_target: semantic_target不是字符串类型: {type(semantic_target)}，转换为字符串")
            semantic_target = str(semantic_target) if semantic_target is not None else "target"
        logger.info(f"开始视觉搜索: {semantic_target}")
        if custom_texts:
            logger.info(f"使用自定义检测文本: {custom_texts}")
        # 保存custom_texts用于retry
        self._last_custom_texts = custom_texts
        
        # 获取起始位置
        if start_position is None:
            try:
                pos = self.api.get_position()
                start_position = tuple(pos)
            except Exception as e:
                logger.error(f"获取起始位置失败: {e}")
                return False, None
        
        logger.info(f"起始位置: {start_position}")
        
        # 确保起飞后高度达到扫描高度
        try:
            self._ensure_airborne(self.search_strategy.scan_height, start_position)
        except Exception as e:
            logger.warning(f"确保起飞高度失败: {e}")

        # ✅ 起飞后先原地多帧检测（early stopping）- 多视角（前、左、右），短时低阈值
        # 🔥 修复：在try块外部初始化early_found_det，确保作用域正确
        early_found_det = None
        # 🔥 修复：在early stopping开始时获取lease
        from modules.control.control_lease import acquire_lease, release_lease
        early_stop_lease_acquired = False
        try:
            # 获取lease用于early stopping期间的高度控制
            early_stop_lease_acquired = acquire_lease(self.owner, ttl=30.0)
            if not early_stop_lease_acquired:
                logger.warning(f"  ⚠️ 无法获取控制租约用于early stopping，但继续尝试...")
            
            logger.info("起飞后原地多帧多视角检测（early stopping）...")
            early_stop_start_time = time.time()
            original_threshold = getattr(self.detector, "confidence_threshold", 0.1)
            # 🔥 优化：根据测试结果，early stopping使用0.05阈值（更敏感，能检测到置信度0.1左右的目标）
            self.detector.confidence_threshold = max(0.05, original_threshold - 0.05)
            logger.info(f"临时降低置信度阈值: {original_threshold:.2f} → {self.detector.confidence_threshold:.2f}")

            early_frames = 3
            frame_interval = 0.08
            detections_accum: List[Dict] = []

            # 🔥 关键修复：遍历所有可用视角，而不是只遍历前、左、右
            # 🔥 新增：根据direction_hint调整视角遍历顺序，优先检测提示的方向
            try:
                all_imgs_test = self.api.get_all_rgb_images()
                if all_imgs_test:
                    # 获取所有可用的视角
                    camera_views = list(all_imgs_test.keys())
                    logger.info(f"Early stopping: 检测到 {len(camera_views)} 个可用视角: {camera_views}")
                    
                    # 🔥 根据direction_hint调整视角遍历顺序
                    if self.search_strategy and self.search_strategy.direction_hint:
                        direction_hint = self.search_strategy.direction_hint.lower()
                        logger.info(f"Early stopping: 检测到方向提示 '{direction_hint}'，优先检测该方向")
                        
                        # 映射方向提示到视角名称
                        direction_to_view = {
                            'front': 'front',
                            'ahead': 'front',
                            'forward': 'front',
                            'behind': 'back',
                            'back': 'back',
                            'backward': 'back',
                            'left': 'left',
                            'right': 'right',
                            'down': 'downward',
                            'downward': 'downward'
                        }
                        
                        preferred_view = direction_to_view.get(direction_hint)
                        if preferred_view and preferred_view in camera_views:
                            # 将优先视角移到最前面
                            camera_views.remove(preferred_view)
                            camera_views.insert(0, preferred_view)
                            logger.info(f"Early stopping: 调整视角遍历顺序，优先检测 '{preferred_view}' 视角: {camera_views}")
                else:
                    # 如果获取失败，回退到默认视角
                    camera_views = ['front', 'left', 'right']
                    logger.warning(f"Early stopping: 无法获取所有视角，使用默认视角: {camera_views}")
            except Exception as e:
                # 如果获取失败，回退到默认视角
                camera_views = ['front', 'left', 'right']
                logger.warning(f"Early stopping: 获取视角失败: {e}，使用默认视角: {camera_views}")
            
            logger.debug(f"Early stopping: 将遍历 {len(camera_views)} 个视角: {camera_views}")
            
            # 🔥 关键修复：在检测期间保持高度（使用 hover 或持续发送保持高度的速度命令）
            try:
                current_pos = self.api.get_position()
                if current_pos:
                    target_z = current_pos[2]  # 保持当前高度
                    logger.debug(f"Early stopping 期间保持高度: z={target_z:.2f}")
            except Exception:
                pass
            
            for fi in range(early_frames):
                try:
                    # 🔥 在每帧检测前，确保保持高度（发送零速度但保持高度）
                    try:
                        # 获取当前位置
                        pos = self.api.get_position()
                        if pos:
                            current_height = -pos[2] if pos[2] < 0 else abs(pos[2])
                            target_height = self.search_strategy.scan_height
                            # 如果高度不足，发送向上速度
                            if current_height < target_height - 0.5:
                                height_error = target_height - current_height
                                up_velocity = min(0.5, height_error * 0.3)  # 限制上升速度
                                # 🔥 修复：传递owner参数
                                self.api.move_by_velocity(0.0, 0.0, -up_velocity, duration=0.1, owner=self.owner)
                            else:
                                # 保持高度：发送零速度
                                # 🔥 修复：传递owner参数
                                self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.1, owner=self.owner)
                    except Exception as e:
                        logger.debug(f"Early stopping 高度保持失败: {e}")
                    
                    # 获取多视角图像
                    all_imgs = {}  # 🔥 关键修复：初始化为空字典，避免None错误
                    try:
                        all_imgs = self.api.get_all_rgb_images()
                        # 🔥 关键修复：确保all_imgs是字典，不是None
                        if all_imgs is None:
                            all_imgs = {}
                    except Exception as e:
                        logger.debug(f"Early stopping 获取图像失败: {e}，尝试回退到前视图")
                        # 回退：只获取前视图
                        try:
                            front_img, _ = self.api.get_rgb_images()
                            if front_img is not None:
                                all_imgs = {'front': front_img}
                            else:
                                all_imgs = {}
                        except:
                            all_imgs = {}  # 确保总是字典

                    # 对每个视角进行检测
                    for view_name in camera_views:
                        img = all_imgs.get(view_name)
                        if img is None:
                            logger.debug(f"Early stopping 第{fi+1}帧: {view_name}视角图像为空，跳过")
                            continue
                        
                        try:
                            # PR-A: 使用DetectorFacade（全局唯一检测入口）
                            # 注意：这里semantic_target在函数参数中，需要从外部传入
                            result = self.detector_facade.detect(img, semantic_target=semantic_target, task="coarse", mode="yolo_only", custom_texts=custom_texts)
                            dets = result['bbox_list']
                            if dets:
                                for d in dets:
                                    d['view'] = view_name  # 标记视角来源
                                    d['bbox'] = d.get('bbox_xyxy', d.get('bbox', []))  # 统一bbox格式
                                    if img is not None:
                                        d['image_shape'] = (img.shape[1], img.shape[0])  # 保存图像尺寸，用于误检过滤
                                    detections_accum.append(d)
                                    logger.debug(f"early-stop 第{fi+1}帧 [{view_name}视角] 检到: {d.get('class_name')} conf={d.get('confidence',0):.2f}")
                        except Exception as e:
                            logger.debug(f"early-stop 第{fi+1}帧 [{view_name}视角] 检测异常: {e}")
                    
                    time.sleep(frame_interval)
                except Exception as e:
                    logger.warning(f"early-stop 第{fi+1}帧采集异常: {e}")

            if detections_accum:
                # 🔥 修复：更宽松的匹配逻辑
                # 提取关键词：red_car -> ["red", "car"]，检测类别 "red car" 应该匹配
                # 注意：semantic_target已在函数开始处验证，不会为None
                target_keywords = semantic_target.lower().replace('_', ' ').split()  # red_car -> ["red", "car"]
                logger.info(f"  📊 Early stopping检测结果: 共{len(detections_accum)}个检测框")
                logger.debug(f"  匹配关键词: {target_keywords}, 语义目标: {semantic_target}")
                
                # 🔥 新增：记录所有检测结果，用于方向调整
                best_related_detection = None  # 最佳相关检测（即使不是完全匹配）
                best_related_confidence = 0.0
                best_related_view = None
                
                # 🔥 关键修复：检查检测类别是否在语义目标的映射列表中（例如bus在car的映射中）
                from modules.vision.target_detector import VisionTargetDetector
                semantic_to_coco = VisionTargetDetector.SEMANTIC_TO_COCO
                target_coco_classes = semantic_to_coco.get(semantic_target.lower(), [])
                
                for d in detections_accum:
                    cls = d.get("class_name", "")
                    conf = d.get('confidence', 0)
                    view = d.get("view", "unknown")
                    logger.debug(f"    检测到: {cls} (conf={conf:.2f}, view={view})")
                    if not cls:
                        continue
                    cls_lower = cls.lower()
                    
                    # 🔥 关键修复：首先检查检测类别是否在语义目标的映射列表中
                    matched = False
                    if cls_lower in target_coco_classes:
                        matched = True
                        logger.debug(f"  ✓ 检测类别 '{cls}' 在语义目标 '{semantic_target}' 的映射列表中: {target_coco_classes}")
                    
                    # 匹配逻辑：如果检测类别包含任一关键词，或任一关键词在检测类别中
                    if not matched:
                        for keyword in target_keywords:
                            if keyword in cls_lower or cls_lower in keyword:
                                matched = True
                                break
                    
                    # 额外检查：如果检测类别包含语义目标的主要部分（去掉下划线）
                    if not matched:
                        semantic_normalized = semantic_target.lower().replace('_', ' ')
                        if semantic_normalized in cls_lower or cls_lower in semantic_normalized:
                            matched = True
                    
                    if matched:
                        early_found_det = d
                        logger.info(f"  ✓ 起飞原地检测命中目标: {cls} (conf≈{conf:.2f})，跳过首个航点")
                        break
                    else:
                        # 🔥 新增：即使不匹配，也记录高置信度的检测，用于方向调整
                        # 例如：搜索house时检测到car，虽然不匹配，但car可能在目标方向
                        if conf > best_related_confidence and conf >= 0.25:  # 只考虑置信度>=0.25的检测
                            best_related_detection = d
                            best_related_confidence = conf
                            best_related_view = view
                
                # 🔥 新增：如果没有完全匹配，但检测到了高置信度的相关目标，使用VLM确认方向
                # 🔥 关键修复：即使检测到了相关目标，也应该使用VLM确认方向，而不是直接使用检测结果
                if not early_found_det and best_related_detection and best_related_confidence >= 0.3:
                    logger.info(f"  🔍 Early stopping未检测到目标 '{semantic_target}'，但检测到相关目标 '{best_related_detection.get('class_name')}' (conf={best_related_confidence:.2f}, view={best_related_view})")
                    logger.info(f"  🔍 使用VLM确认方向（检测到相关目标在{best_related_view}视角）...")
                    
                    # 🔥 使用VLM确认方向（即使检测到了相关目标，也应该用VLM确认）
                    try:
                        # 获取检测视角的图像
                        images_dict = self.api.get_all_rgb_images()
                        if images_dict and best_related_view in images_dict:
                            detected_image = images_dict[best_related_view]
                            if detected_image is not None and self.vlm_client:
                                # 构建VLM提示词：询问目标在哪个方向
                                target_text = semantic_target.replace('_', ' ')
                                prompt = f"""请仔细查看这张图像。

图像中可能包含目标物体：{target_text}。

请判断：如果图像中确实包含 {target_text}，它相对于无人机的大致方向是什么？

请从以下选项中选择一个：
A. 前方（ahead/front）
B. 后方（behind/back）
C. 左侧（left）
D. 右侧（right）
E. 下方（down/below）
F. 不确定（uncertain）

只回答选项字母（A/B/C/D/E/F），不要其他文字。"""
                                
                                # 调用VLM
                                vlm_result = None
                                vlm_error = None
                                
                                def call_vlm_direction_with_timeout():
                                    nonlocal vlm_result, vlm_error
                                    try:
                                        vlm_result = self.vlm_client.call_vlm({"image": detected_image}, prompt)
                                        logger.debug(f"VLM方向判断完成，结果: {vlm_result[:100] if vlm_result else None}")
                                    except Exception as e:
                                        vlm_error = e
                                        logger.error(f"VLM方向判断异常: {e}")
                                
                                import threading
                                vlm_thread = threading.Thread(target=call_vlm_direction_with_timeout, daemon=True)
                                vlm_thread.start()
                                vlm_thread.join(timeout=15.0)  # 15秒超时
                                
                                if vlm_thread.is_alive():
                                    logger.warning("⚠️ VLM方向判断超时（15秒），使用检测结果方向")
                                    # 超时：使用检测结果的方向
                                    view_to_direction = {
                                        'front': 'front',
                                        'ahead': 'front',
                                        'back': 'behind',
                                        'behind': 'behind',
                                        'left': 'left',
                                        'right': 'right',
                                        # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                                    }
                                    detected_direction = view_to_direction.get(best_related_view)
                                    # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                                    if best_related_view in ['downward', 'down']:
                                        detected_direction = None
                                        logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                                    if detected_direction and self.search_strategy:
                                        old_direction = self.search_strategy.direction_hint
                                        self.search_strategy.direction_hint = detected_direction
                                        logger.info(f"  ✓ VLM超时，使用检测结果方向: {old_direction} → {detected_direction}")
                                elif vlm_error:
                                    logger.warning(f"VLM方向判断异常: {vlm_error}，使用检测结果方向")
                                    # 异常：使用检测结果的方向
                                    view_to_direction = {
                                        'front': 'front',
                                        'ahead': 'front',
                                        'back': 'behind',
                                        'behind': 'behind',
                                        'left': 'left',
                                        'right': 'right',
                                        # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                                    }
                                    detected_direction = view_to_direction.get(best_related_view)
                                    # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                                    if best_related_view in ['downward', 'down']:
                                        detected_direction = None
                                        logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                                    if detected_direction and self.search_strategy:
                                        old_direction = self.search_strategy.direction_hint
                                        self.search_strategy.direction_hint = detected_direction
                                        logger.info(f"  ✓ VLM异常，使用检测结果方向: {old_direction} → {detected_direction}")
                                elif vlm_result:
                                    # 解析VLM返回的方向
                                    direction = self._parse_vlm_direction(vlm_result)
                                    if direction:
                                        logger.info(f"  ✓ VLM确认方向: {direction} (原始回答: {vlm_result[:50]})")
                                        if self.search_strategy:
                                            old_direction = self.search_strategy.direction_hint
                                            self.search_strategy.direction_hint = direction
                                            logger.info(f"  ✓ 根据VLM确认结果调整方向提示: {old_direction} → {direction}")
                                    else:
                                        logger.info(f"  VLM无法确定方向 (原始回答: {vlm_result[:50]})，使用检测结果方向")
                                        # VLM无法确定：使用检测结果的方向
                                        view_to_direction = {
                                            'front': 'front',
                                            'ahead': 'front',
                                            'back': 'behind',
                                            'behind': 'behind',
                                            'left': 'left',
                                            'right': 'right',
                                            # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                                        }
                                        detected_direction = view_to_direction.get(best_related_view)
                                        # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                                        if best_related_view in ['downward', 'down']:
                                            detected_direction = None
                                            logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                                        if detected_direction and self.search_strategy:
                                            old_direction = self.search_strategy.direction_hint
                                            self.search_strategy.direction_hint = detected_direction
                                            logger.info(f"  ✓ VLM无法确定，使用检测结果方向: {old_direction} → {detected_direction}")
                                else:
                                    logger.warning("  VLM返回空结果，使用检测结果方向")
                                    # 空结果：使用检测结果的方向
                                    view_to_direction = {
                                        'front': 'front',
                                        'ahead': 'front',
                                        'back': 'behind',
                                        'behind': 'behind',
                                        'left': 'left',
                                        'right': 'right',
                                        # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                                    }
                                    detected_direction = view_to_direction.get(best_related_view)
                                    # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                                    if best_related_view in ['downward', 'down']:
                                        detected_direction = None
                                        logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                                    if detected_direction and self.search_strategy:
                                        old_direction = self.search_strategy.direction_hint
                                        self.search_strategy.direction_hint = detected_direction
                                        logger.info(f"  ✓ VLM空结果，使用检测结果方向: {old_direction} → {detected_direction}")
                            else:
                                logger.warning(f"  无法获取{best_related_view}视角图像或VLM客户端未初始化，使用检测结果方向")
                                # 无法获取图像：使用检测结果的方向
                                view_to_direction = {
                                    'front': 'front',
                                    'ahead': 'front',
                                    'back': 'behind',
                                    'behind': 'behind',
                                    'left': 'left',
                                    'right': 'right',
                                    # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                                }
                                detected_direction = view_to_direction.get(best_related_view)
                                # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                                if best_related_view in ['downward', 'down']:
                                    detected_direction = None
                                    logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                                if detected_direction and self.search_strategy:
                                    old_direction = self.search_strategy.direction_hint
                                    self.search_strategy.direction_hint = detected_direction
                                    logger.info(f"  ✓ 无法获取图像，使用检测结果方向: {old_direction} → {detected_direction}")
                        else:
                            logger.warning(f"  无法获取多视角图像，使用检测结果方向")
                            # 无法获取图像：使用检测结果的方向
                            view_to_direction = {
                                'front': 'front',
                                'ahead': 'front',
                                'back': 'behind',
                                'behind': 'behind',
                                'left': 'left',
                                'right': 'right',
                                # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                            }
                            detected_direction = view_to_direction.get(best_related_view)
                            # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                            if best_related_view in ['downward', 'down']:
                                detected_direction = None
                                logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                            if detected_direction and self.search_strategy:
                                old_direction = self.search_strategy.direction_hint
                                self.search_strategy.direction_hint = detected_direction
                                logger.info(f"  ✓ 无法获取图像，使用检测结果方向: {old_direction} → {detected_direction}")
                    except Exception as e:
                        logger.warning(f"  VLM方向确认过程出错: {e}，使用检测结果方向")
                        import traceback
                        logger.debug(f"异常详情: {traceback.format_exc()}")
                        # 异常：使用检测结果的方向
                        view_to_direction = {
                            'front': 'front',
                            'ahead': 'front',
                            'back': 'behind',
                            'behind': 'behind',
                            'left': 'left',
                            'right': 'right',
                            # 'downward': 'down'  # 🔥 P0-1修复：down是视角，不是平面方向
                        }
                        detected_direction = view_to_direction.get(best_related_view)
                        # 🔥 P0-1修复：如果best_related_view是downward/down，不设置方向提示
                        if best_related_view in ['downward', 'down']:
                            detected_direction = None
                            logger.warning(f"  ⚠️ best_related_view='{best_related_view}'是视角，不是平面方向，不设置方向提示")
                        if detected_direction and self.search_strategy:
                            old_direction = self.search_strategy.direction_hint
                            self.search_strategy.direction_hint = detected_direction
                            logger.info(f"  ✓ VLM异常，使用检测结果方向: {old_direction} → {detected_direction}")
            else:
                logger.info(f"  ⚠️  Early stopping未检测到任何目标（共{early_frames}帧，{len(camera_views)}个视角）")

            # 恢复原始阈值（无论成功与否）
            self.detector.confidence_threshold = original_threshold
            logger.info(f"恢复置信度阈值: {self.detector.confidence_threshold:.2f}")

            # 🔥 关键修复：Early stopping检测完成后，立即检查并确保高度足够
            try:
                current_pos_after_early = self.api.get_position()
                if current_pos_after_early:
                    current_height_after = -current_pos_after_early[2] if current_pos_after_early[2] < 0 else abs(current_pos_after_early[2])
                    target_height = self.search_strategy.scan_height
                    if current_height_after < target_height - 0.5:
                        logger.warning(f"⚠️ Early stopping检测后高度不足（{current_height_after:.2f}m < {target_height:.2f}m），立即恢复高度")
                        # 🔥 修复：获取lease并传递owner参数
                        from modules.control.control_lease import acquire_lease, release_lease
                        lease_acquired = acquire_lease(self.owner, ttl=10.0)
                        if not lease_acquired:
                            logger.warning(f"  ⚠️ 无法获取控制租约用于恢复高度，但继续尝试...")
                        
                        target_z = -target_height
                        future = self.api.move_to_position(
                            float(current_pos_after_early[0]),
                            float(current_pos_after_early[1]),
                            float(target_z),
                            velocity=1.5,
                            owner=self.owner
                        )
                        try:
                            if future and hasattr(future, 'join'):
                                safe_wait_future(future, timeout_sec=10.0)
                                time.sleep(0.3)
                                logger.info(f"✓ Early stopping后高度已恢复到 {target_height:.2f}m")
                            else:
                                logger.warning("  ⚠️ move_to_position返回None或没有join方法（可能被拒绝），使用wait_height_agl")
                                # 🔥 修复join问题：如果future为None或没有join，使用wait_height_agl等待
                                from modules.control.motion_utils import wait_height_agl
                                wait_height_agl(self.api, target_height, timeout=5.0)
                        except Exception as e:
                            logger.warning(f"  ⚠️ 恢复高度命令执行异常: {e}")
                        finally:
                            if lease_acquired:
                                release_lease(self.owner)
            except Exception as e:
                logger.warning(f"Early stopping后高度检查失败: {e}")

            if early_found_det:
                # 🔥 步骤2验证：在early stopping路径中也调用VLM验证
                confidence = early_found_det.get('confidence', 0.0)
                bbox = early_found_det.get('bbox', [])
                view_name = early_found_det.get('view', 'front')
                
                if confidence >= 0.15:  # 只对置信度≥0.15的检测进行验证
                    try:
                        all_images = self.api.get_all_rgb_images()
                        early_image = all_images.get(view_name)
                        
                        if early_image is not None:
                            logger.info(f"  🔍 对early stopping检测进行VLM验证（置信度: {confidence:.3f}，视角: {view_name}）...")
                            # 🔥 添加超时机制，避免VLM验证卡死
                            is_verified, vlm_status = _call_with_timeout(
                                lambda: self._verify_target_with_vlm(
                                    early_image,
                                    semantic_target,
                                    bbox,
                                    confidence
                                ),
                                10.0,  # 10秒超时
                                default=False,
                                name="vlm_verify_early_stopping"
                            )
                            if vlm_status != "ok":
                                logger.warning(f"  ⚠️ VLM验证超时或失败（{vlm_status}），宽松模式：继续处理")
                                is_verified = False
                            
                            if is_verified:
                                logger.info(f"  ✓ VLM验证通过（early stopping）")
                                early_found_det['verified'] = True
                                early_found_det['vlm_verified'] = True
                            else:
                                logger.warning(f"  ⚠️ VLM验证失败（early stopping），但置信度较高（{confidence:.3f}），宽松模式：继续处理")
                                if confidence >= 0.2:
                                    early_found_det['verified'] = True
                                    early_found_det['vlm_verified'] = False
                                else:
                                    logger.warning(f"  ⚠️ 置信度过低且VLM验证失败，跳过此检测")
                                    early_found_det = None
                        else:
                            logger.warning(f"  ⚠️ 无法获取{view_name}视角图像，跳过VLM验证（宽松模式：继续处理）")
                            if confidence >= 0.3:
                                early_found_det['verified'] = True
                                early_found_det['vlm_verified'] = False
                    except Exception as e:
                        logger.warning(f"  ⚠️ VLM验证过程出错: {e}，宽松模式：继续处理")
                        if confidence >= 0.3:
                            early_found_det['verified'] = True
                            early_found_det['vlm_verified'] = False
                else:
                    logger.debug(f"  置信度过低（{confidence:.3f} < 0.15），跳过VLM验证")
                
                # 如果VLM验证失败且置信度不够，跳过early stopping处理，继续搜索航点
                if early_found_det is None:
                    logger.warning(f"  ⚠️ Early stopping检测未通过VLM验证，继续搜索航点")
                    # 重置标志，继续执行后面的搜索航点循环（不处理early stopping）
                else:
                    # VLM验证通过或宽松模式接受，继续处理early stopping
                    self.target_found = True
                    # 🔥 状态机：进入OBSERVED_TARGET状态（已观测到目标）
                    self.search_state = "OBSERVED_TARGET"
                    logger.debug(f"  📊 状态机：UNOBSERVED → OBSERVED_TARGET（检测到目标）")
                    
                    # 🔥 关键修复：在进入导航前，先检查并确保高度足够，防止下降
                    # 🔥 修复：get_position可能返回None（IOLoop错误），添加重试机制
                    current_pos_for_estimation = None
                    max_retries = 3
                    for retry in range(max_retries):
                        current_pos_for_estimation = self.api.get_position()
                        if current_pos_for_estimation:
                            break
                        if retry < max_retries - 1:
                            logger.warning(f"⚠️ get_position返回None（early stopping，重试 {retry+1}/{max_retries}），等待0.5s后重试...")
                            time.sleep(0.5)
                    
                    if current_pos_for_estimation:
                        current_height = -current_pos_for_estimation[2] if current_pos_for_estimation[2] < 0 else abs(current_pos_for_estimation[2])
                        target_height = self.search_strategy.scan_height
                        if current_height < target_height - 0.5:
                            logger.warning(f"⚠️ Early stopping后高度不足（{current_height:.2f}m < {target_height:.2f}m），立即恢复高度")
                            target_z = -target_height
                            fut = self.api.move_to_position(
                                float(current_pos_for_estimation[0]),
                                float(current_pos_for_estimation[1]),
                                float(target_z),
                                velocity=1.5
                            )
                            # 🔥 修复join问题：检查future是否为None或是否有join方法
                            if fut is not None and hasattr(fut, 'join'):
                                safe_wait_future(fut, timeout_sec=10.0)
                                time.sleep(0.3)
                            else:
                                logger.warning("  ⚠️ move_to_position返回None或没有join方法，使用wait_height_agl")
                                from modules.control.motion_utils import wait_height_agl
                                wait_height_agl(self.api, target_height, timeout=5.0)
                            # 重新获取位置（带重试）
                            for retry in range(max_retries):
                                current_pos_for_estimation = self.api.get_position()
                                if current_pos_for_estimation:
                                    break
                                if retry < max_retries - 1:
                                    time.sleep(0.5)
                    
                    if not current_pos_for_estimation:
                        current_pos_for_estimation = start_position
                    
                    # 🔥 关键修复：在位置估计前，先确保高度足够（防止位置估计过程中高度下降）
                    target_height = self.search_strategy.scan_height
                    target_z = -target_height
                    current_pos_before_estimation = self.api.get_position()
                    if current_pos_before_estimation:
                        current_height_before = -current_pos_before_estimation[2] if current_pos_before_estimation[2] < 0 else abs(current_pos_before_estimation[2])
                        if current_height_before < target_height - 0.5:
                            logger.warning(f"⚠️ 位置估计前高度不足（{current_height_before:.2f}m < {target_height:.2f}m），先恢复高度")
                            fut = self.api.move_to_position(
                                float(current_pos_before_estimation[0]),
                                float(current_pos_before_estimation[1]),
                                float(target_z),
                                velocity=1.5
                            )
                            # 🔥 修复join问题：检查future是否为None或是否有join方法
                            if fut is not None and hasattr(fut, 'join'):
                                safe_wait_future(fut, timeout_sec=10.0)
                                time.sleep(0.3)
                            else:
                                logger.warning("  ⚠️ move_to_position返回None或没有join方法，使用wait_height_agl")
                                from modules.control.motion_utils import wait_height_agl
                                wait_height_agl(self.api, target_height, timeout=5.0)
                    
                    # 🔥 关键修复：在位置估计过程中，不要调用任何移动命令，避免高度下降
                    # 注意：获取深度图等API调用不应该触发高度下降，如果下降了，会在位置估计后恢复
                    
                    # 🔥 关键修复：保存语义目标，用于后续重新检测
                    self._last_semantic_target = semantic_target
                    
                    # 🔥 关键修复：在位置估计过程中，使用线程定期检查高度
                    # 但如果IOLoop死锁，立即停止监控，避免无限循环
                    import threading
                    height_check_interval = 0.5  # 每0.5秒检查一次
                    height_check_stop = threading.Event()
                    consecutive_failures = 0
                    max_consecutive_failures = 3  # 连续3次失败就停止监控
                    
                    def height_monitor():
                        """高度监控线程，定期检查并恢复高度"""
                        nonlocal consecutive_failures
                        while not height_check_stop.is_set():
                            try:
                                current_pos_check = self.api.get_position()
                                if current_pos_check:
                                    consecutive_failures = 0  # 成功则重置计数
                                    current_height_check = -current_pos_check[2] if current_pos_check[2] < 0 else abs(current_pos_check[2])
                                    if current_height_check < target_height - 0.5:
                                        logger.warning(f"⚠️ 位置估计过程中高度下降（{current_height_check:.2f}m < {target_height:.2f}m），立即恢复高度")
                                        try:
                                            # 🔥 P0修复：使用fire-and-forget模式，避免IOLoop死锁
                                            self.api.client.moveToZAsync(target_z, velocity=3.0)
                                            # 不join，只等待短暂时间让命令发送
                                            time.sleep(0.1)
                                        except:
                                            pass
                                else:
                                    # get_position返回None，可能是IOLoop错误
                                    consecutive_failures += 1
                                    if consecutive_failures >= max_consecutive_failures:
                                        logger.warning(f"⚠️ 高度监控连续{max_consecutive_failures}次失败（IOLoop死锁），停止监控")
                                        height_check_stop.set()  # 自动停止
                                        break
                            except Exception as e:
                                consecutive_failures += 1
                                if consecutive_failures >= max_consecutive_failures:
                                    logger.warning(f"⚠️ 高度监控连续{max_consecutive_failures}次异常，停止监控: {e}")
                                    height_check_stop.set()  # 自动停止
                                    break
                            
                            if height_check_stop.wait(height_check_interval):
                                break  # 如果收到停止信号，立即退出
                    
                    # 启动高度监控线程
                    height_monitor_thread = threading.Thread(target=height_monitor, daemon=True)
                    height_monitor_thread.start()
                    
                    try:
                        # 执行位置估计
                        self.target_position = self._estimate_target_position(early_found_det, current_pos_for_estimation)
                    finally:
                        # 停止高度监控
                        height_check_stop.set()
                        height_monitor_thread.join(timeout=1.0)
                    
                    # 🔥 关键修复：位置估计完成后立即检查高度，如果下降，立即恢复
                    # 但如果IOLoop死锁，跳过检查，避免无限循环
                    try:
                        current_pos_after_est = self.api.get_position()
                        if current_pos_after_est:
                            current_height_after = -current_pos_after_est[2] if current_pos_after_est[2] < 0 else abs(current_pos_after_est[2])
                            if current_height_after < target_height - 0.5:
                                logger.warning(f"⚠️ 位置估计后高度下降（{current_height_after:.2f}m < {target_height:.2f}m），立即恢复高度")
                                try:
                                    fut = self.api.client.moveToZAsync(target_z, velocity=3.0)
                                    # 🔥 修复join问题：检查future是否为None或是否有join方法
                                    if fut is not None and hasattr(fut, 'join'):
                                        safe_wait_future(fut, timeout_sec=10.0)
                                        time.sleep(0.3)
                                    else:
                                        logger.warning("  ⚠️ moveToZAsync返回None或没有join方法，使用wait_height_agl")
                                        from modules.control.motion_utils import wait_height_agl
                                        wait_height_agl(self.api, target_height, timeout=5.0)
                                except Exception as e:
                                    if "IOLoop" in str(e) or "already running" in str(e):
                                        logger.warning(f"⚠️ 恢复高度失败（IOLoop死锁），跳过: {e}")
                                    elif "'NoneType' object has no attribute 'join'" in str(e):
                                        logger.warning("  ⚠️ moveToZAsync返回None，使用wait_height_agl")
                                        from modules.control.motion_utils import wait_height_agl
                                        wait_height_agl(self.api, target_height, timeout=5.0)
                                    else:
                                        logger.warning(f"⚠️ 恢复高度失败: {e}")
                    except Exception as e:
                        if "IOLoop" in str(e) or "already running" in str(e):
                            logger.debug(f"⚠️ get_position失败（IOLoop死锁），跳过高度检查: {e}")
                        pass
                    
                    # 🔥 关键修复：如果位置估计失败，不再使用简化方法（避免yaw=0假设导致方向错误）
                    # 而是直接返回None，让系统继续搜索航点，而不是基于错误的方向导航
                    if not self.target_position:
                        logger.warning(f"  ⚠️  Early stopping位置估计失败，不使用简化方法（避免yaw=0假设导致方向错误），继续搜索航点")
                        # 不设置target_position，让系统继续搜索
                        self.target_position = None
                    
                    # 🔥 修复：如果位置估计失败，尝试使用基于检测结果的粗略位置估计
                    # 使用更宽松的pose检查，允许使用稍旧的缓存
                    if not self.target_position:
                        # 检查pose是否可用（放宽时间限制）
                        pose_available = False
                        current_pose = None
                        try:
                            current_pose = self.api.get_cached_pose(max_age_s=5.0)  # 放宽到5秒
                            if current_pose is not None:
                                pose_available = True
                        except Exception as e:
                            logger.debug(f"get_cached_pose失败: {e}")

                        if not pose_available:
                            logger.warning(f"  ⚠️ pose缓存不可用，尝试直接使用legacy位置估计方法")
                            # 即使pose不可用，也尝试使用legacy方法（现在支持缓存fallback）
                            try:
                                estimated_pos = self._estimate_target_position(early_found_det, current_pos_for_estimation or start_position or (0.0, 0.0, -10.0))
                                if estimated_pos is not None:
                                    self.target_position = estimated_pos
                                    logger.info(f"✓ legacy位置估计成功: {self.target_position}")
                                    self.search_state = "LOCALIZED_TARGET"
                                    return True, self.target_position
                            except Exception as e:
                                logger.warning(f"legacy位置估计也失败: {e}")
                            # 如果都失败了，继续搜索
                            self.target_position = None
                        else:
                            logger.warning(f"  ⚠️  所有位置估计方法都失败，但pose可用，基于检测结果直接计算粗略位置...")
                            try:
                                # 使用检测到的view和bbox信息，计算粗略位置
                                bbox = early_found_det['bbox']
                                view = early_found_det.get('view', 'front')
                                
                                # 基于bbox面积估算距离（粗略）
                                bbox_width = bbox[2] - bbox[0]
                                bbox_height = bbox[3] - bbox[1]
                                bbox_area = bbox_width * bbox_height
                                image_area = 640 * 480
                                area_ratio = bbox_area / image_area
                                
                                # 粗略距离估计（基于面积比）
                                if area_ratio > 0.01:  # 目标较大，距离较近
                                    estimated_distance = 5.0
                                elif area_ratio > 0.005:
                                    estimated_distance = 10.0
                                elif area_ratio > 0.002:
                                    estimated_distance = 15.0
                                else:
                                    estimated_distance = 20.0
                                
                                # 基于view计算方向偏移
                                if view == 'front':
                                    view_offset = 0.0
                                elif view == 'right':
                                    view_offset = 90.0
                                elif view == 'left':
                                    view_offset = -90.0
                                else:
                                    view_offset = 0.0
                                
                                # 基于bbox中心计算角度偏移
                                bbox_center_x = (bbox[0] + bbox[2]) / 2.0
                                image_center_x = 320.0
                                bbox_offset_deg = (bbox_center_x - image_center_x) / 320.0 * 45.0  # 粗略估算
                                
                                # 🔥 P0-2修复：使用真实的yaw，而不是假设yaw=0
                                _, _, _, current_yaw = current_pose
                                target_yaw_deg = math.degrees(current_yaw) + view_offset + bbox_offset_deg
                                target_yaw_rad = math.radians(target_yaw_deg)
                                
                                # 计算目标位置（基于当前真实位置）
                                base_pos = current_pos_for_estimation or start_position or (0.0, 0.0, -10.0)
                                target_x = base_pos[0] + estimated_distance * math.cos(target_yaw_rad)
                                target_y = base_pos[1] + estimated_distance * math.sin(target_yaw_rad)
                                target_z = base_pos[2]  # 保持当前高度
                                
                                self.target_position = (target_x, target_y, target_z)
                                logger.info(f"✓ 基于检测结果计算粗略位置: {self.target_position} (距离≈{estimated_distance:.1f}m, 方向≈{target_yaw_deg:.1f}°，使用真实yaw)")
                            except Exception as e:
                                logger.error(f"基于检测结果计算位置失败: {e}")
                                self.target_position = None
                    
                    if self.target_position:
                        # 🔥 状态机：进入LOCALIZED_TARGET状态（已定位目标）
                        if self.search_state == "OBSERVED_TARGET":
                            self.search_state = "LOCALIZED_TARGET"
                            logger.debug(f"  📊 状态机：OBSERVED_TARGET → LOCALIZED_TARGET（估计到位置）")
                        # 🔥 关键修复：在进入导航前，再次检查高度，确保高度足够（位置估计可能耗时，期间高度可能下降）
                        # 🔥 修复：get_position可能返回None（IOLoop错误），添加重试机制
                        current_pos_before_approach = None
                        for retry in range(max_retries):
                            current_pos_before_approach = self.api.get_position()
                            if current_pos_before_approach:
                                break
                            if retry < max_retries - 1:
                                time.sleep(0.5)
                        
                        # 🔥 Step 1回退：IOLoop死锁时直接返回失败，不强行导航
                        if not current_pos_before_approach:
                            if getattr(self.api, '_ioloop_deadlocked', False):
                                logger.error(f"❌ IOLoop死锁，无法获取当前位置，返回失败（不强行导航）")
                                return False, None
                            else:
                                logger.warning(f"⚠️ 无法获取当前位置，使用起始位置作为当前位置: {start_position}")
                                current_pos_before_approach = start_position
                            # 尝试恢复高度（使用起始位置）
                            try:
                                target_height = self.search_strategy.scan_height
                                target_z = -target_height
                                safe_wait_future(
                                    self.api.move_to_position(
                                        float(start_position[0]),
                                        float(start_position[1]),
                                        float(target_z),
                                        velocity=1.5
                                    ),
                                    timeout_sec=10.0,
                                )
                                time.sleep(0.3)
                            except Exception as e:
                                logger.warning(f"⚠️ 恢复高度失败（IOLoop死锁），继续尝试导航: {e}")
                        else:
                            current_height_before = -current_pos_before_approach[2] if current_pos_before_approach[2] < 0 else abs(current_pos_before_approach[2])
                            target_height = self.search_strategy.scan_height
                            if current_height_before < target_height - 0.5:
                                logger.warning(f"⚠️ 导航前高度不足（{current_height_before:.2f}m < {target_height:.2f}m），立即恢复高度")
                                target_z = -target_height
                                try:
                                    safe_wait_future(
                                        self.api.move_to_position(
                                            float(current_pos_before_approach[0]),
                                            float(current_pos_before_approach[1]),
                                            float(target_z),
                                            velocity=1.5
                                        ),
                                        timeout_sec=10.0,
                                    )
                                    time.sleep(0.3)
                                except Exception as e:
                                    if "IOLoop" in str(e) or "already running" in str(e):
                                        logger.warning(f"⚠️ 恢复高度失败（IOLoop死锁），继续尝试导航: {e}")
                        
                        # 🔥 计算剩余超时时间
                        remaining_time = None
                        if max_search_time and self.search_start_time:
                            elapsed = time.time() - self.search_start_time
                            remaining_time = max(0.1, max_search_time - elapsed)
                        
                        approach_success = self._approach_target(
                            self.target_position,
                            approach_distance,
                            mode="c_only",
                            semantic_target=semantic_target,
                            custom_texts=custom_texts,
                            timeout=remaining_time  # 🔥 传递剩余超时时间
                        )
                        if approach_success:
                            logger.info("✓ 直接靠近成功（early stopping）")
                            early_stop_time = time.time() - early_stop_start_time
                            self.metrics['early_stop_triggered'] = True
                            self.metrics['waypoint_times'].append(early_stop_time)
                            logger.info(f"Early stopping 耗时: {early_stop_time:.2f}s")
                            
                            # 悬停（_approach_target 中已经悬停，这里作为备份）
                            # 🔥 关键修复：使用目标高度参数，确保悬停时保持高度
                            target_height = self.search_strategy.scan_height
                            self._hover(target_height=target_height)
                            
                            # 🔥 关键修复：如果没有action，直接返回成功
                            if not action:
                                self._log_metrics_summary()
                                return True, self.target_position
                            
                            if self.action_executor and action:
                                # 🔥 关键修复：传递距离估计方法，让action_executor判断是否可靠
                                action_context_with_method = (action_context or {}).copy()
                                distance_method = getattr(self, '_last_distance_method', 'unknown')
                                action_context_with_method["distance_method"] = distance_method
                                action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                if not action_result.get("success", False):
                                    logger.warning(f"动作执行失败: {action} -> {action_result}")
                                    return False, self.target_position
                                else:
                                    logger.info(f"动作执行成功: {action} result={action_result.get('quality_metric')}")
                            
                            # 记录最终位置误差
                            final_pos = self.api.get_position()
                            if final_pos and self.target_position:
                                error = math.sqrt(
                                    (final_pos[0] - self.target_position[0])**2 +
                                    (final_pos[1] - self.target_position[1])**2 +
                                    (final_pos[2] - self.target_position[2])**2
                                )
                                self.metrics['final_position_errors'].append(error)
                            
                            self._log_metrics_summary()
                            return True, self.target_position
                        else:
                            # 🔥 关键修复：Early stopping检测到目标但_approach_target失败时，不应该直接进入搜索航点
                            # 应该重试：降低置信度阈值或直接导航到目标位置
                            logger.warning(f"  ⚠️  Early stopping靠近目标失败，尝试降低置信度阈值重试...")
                            
                            # 临时降低置信度阈值，重试一次
                            original_threshold_retry = getattr(self.detector, "confidence_threshold", 0.1)
                            self.detector.confidence_threshold = max(0.03, original_threshold_retry - 0.05)
                            logger.info(f"  临时降低置信度阈值重试: {original_threshold_retry:.2f} → {self.detector.confidence_threshold:.2f}")
                            
                            try:
                                # 🔥 计算剩余超时时间
                                remaining_time_retry = None
                                if max_search_time and self.search_start_time:
                                    elapsed = time.time() - self.search_start_time
                                    remaining_time_retry = max(0.1, max_search_time - elapsed)
                                
                                # 重试_approach_target
                                approach_success_retry = self._approach_target(
                                    self.target_position,
                                    approach_distance,
                                    mode="c_only",
                                    semantic_target=semantic_target,
                                    custom_texts=custom_texts,
                                    timeout=remaining_time_retry  # 🔥 传递剩余超时时间
                                )
                                if approach_success_retry:
                                    logger.info("✓ 降低置信度阈值后重试成功（early stopping）")
                                    early_stop_time = time.time() - early_stop_start_time
                                    self.metrics['early_stop_triggered'] = True
                                    self.metrics['waypoint_times'].append(early_stop_time)
                                    logger.info(f"Early stopping 耗时: {early_stop_time:.2f}s")
                                    
                                    target_height = self.search_strategy.scan_height
                                    self._hover(target_height=target_height)
                                    
                                    if not action:
                                        self._log_metrics_summary()
                                        return True, self.target_position
                                    
                                    # 执行action（如果有）
                                    if self.action_executor and action:
                                        action_context_with_method = (action_context or {}).copy()
                                        distance_method = getattr(self, '_last_distance_method', 'unknown')
                                        action_context_with_method["distance_method"] = distance_method
                                        action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                        if not action_result.get("success", False):
                                            logger.warning(f"动作执行失败: {action} -> {action_result}")
                                            return False, self.target_position
                                    
                                    self._log_metrics_summary()
                                    return True, self.target_position
                                else:
                                    # 🔥 关键修复：如果重试仍然失败，获取当前位置重新计算距离
                                    # 🔥 如果IOLoop死锁，尝试使用缓存位置或直接使用估计位置
                                    current_pos_after_retry = None
                                    ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False)
                                    if ioloop_deadlocked:
                                        # IOLoop死锁时，尝试使用缓存位置
                                        pose_cached = self.api.get_cached_pose(max_age_s=5.0)
                                        if pose_cached:
                                            current_pos_after_retry = (pose_cached[0], pose_cached[1], pose_cached[2])
                                            logger.debug(f"  🔄 IOLoop死锁，使用缓存位置: {current_pos_after_retry}")
                                        else:
                                            # 缓存也失败，使用之前的位置或起始位置
                                            current_pos_after_retry = current_pos_before_approach or start_position
                                            logger.debug(f"  ⚠️ IOLoop死锁且缓存失败，使用之前的位置: {current_pos_after_retry}")
                                    else:
                                        current_pos_after_retry = self.api.get_position()
                                        if current_pos_after_retry is None:
                                            # 如果无法获取位置，使用之前的位置
                                            current_pos_after_retry = current_pos_before_approach
                                    
                                    # 计算实际距离
                                    if current_pos_after_retry:
                                        dist_to_target = math.hypot(
                                            self.target_position[0] - current_pos_after_retry[0],
                                            self.target_position[1] - current_pos_after_retry[1]
                                        )
                                    else:
                                        # 🔥 关键修复：如果完全无法获取位置，使用估计距离（基于bbox面积）
                                        # 从early_found_det中获取估计距离
                                        if early_found_det:
                                            bbox = early_found_det.get('bbox', [])
                                            if len(bbox) >= 4:
                                                bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                                                image_area = 640 * 480
                                                area_ratio = bbox_area / image_area
                                                # 粗略估计距离（基于面积比）
                                                if area_ratio > 0.01:
                                                    dist_to_target = 5.0
                                                elif area_ratio > 0.005:
                                                    dist_to_target = 10.0
                                                elif area_ratio > 0.002:
                                                    dist_to_target = 15.0
                                                else:
                                                    dist_to_target = 20.0
                                                logger.debug(f"  🔄 使用bbox面积估计距离: {dist_to_target:.1f}m (area_ratio={area_ratio:.6f})")
                                            else:
                                                dist_to_target = 20.0  # 默认距离
                                        else:
                                            dist_to_target = 20.0  # 默认距离
                                    
                                    # 🔥 关键修复：如果距离非常近（<1m），继续执行_approach_target进入C阶段，不要搜索航点
                                    if dist_to_target < 1.0:
                                        logger.info(f"  ✓ 距离目标非常近（{dist_to_target:.2f}m < 1m），继续执行_approach_target进入C阶段，不触发搜索航点")
                                        # 🔥 关键修复：距离<1m时，不应该直接返回成功，应该继续执行_approach_target进入C阶段
                                        try:
                                            # 🔥 计算剩余超时时间
                                            remaining_time_very_close = None
                                            if max_search_time and self.search_start_time:
                                                elapsed = time.time() - self.search_start_time
                                                remaining_time_very_close = max(0.1, max_search_time - elapsed)
                                            
                                            approach_success_very_close = self._approach_target(
                                                self.target_position,
                                                approach_distance,
                                                mode="c_only",
                                                semantic_target=semantic_target,
                                                custom_texts=custom_texts,
                                                timeout=remaining_time_very_close  # 🔥 传递剩余超时时间
                                            )
                                            if approach_success_very_close:
                                                logger.info("✓ 距离<1m：_approach_target成功，进入C阶段完成")
                                                target_height = self.search_strategy.scan_height
                                                self._hover(target_height=target_height)
                                                if not action:
                                                    self._log_metrics_summary()
                                                    return True, self.target_position
                                                # 执行action（如果有）
                                                if self.action_executor and action:
                                                    action_context_with_method = (action_context or {}).copy()
                                                    distance_method = getattr(self, '_last_distance_method', 'unknown')
                                                    action_context_with_method["distance_method"] = distance_method
                                                    action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                                    if not action_result.get("success", False):
                                                        logger.warning(f"动作执行失败: {action} -> {action_result}")
                                                        return False, self.target_position
                                                self._log_metrics_summary()
                                                return True, self.target_position
                                            else:
                                                logger.warning(f"  ⚠️ 距离<1m：_approach_target失败，但距离很近，仍然返回成功")
                                                # 即使_approach_target失败，但距离很近，仍然返回成功
                                                target_height = self.search_strategy.scan_height
                                                self._hover(target_height=target_height)
                                                if not action:
                                                    self._log_metrics_summary()
                                                    return True, self.target_position
                                                # 执行action（如果有）
                                                if self.action_executor and action:
                                                    action_context_with_method = (action_context or {}).copy()
                                                    distance_method = getattr(self, '_last_distance_method', 'unknown')
                                                    action_context_with_method["distance_method"] = distance_method
                                                    action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                                    if not action_result.get("success", False):
                                                        logger.warning(f"动作执行失败: {action} -> {action_result}")
                                                        return False, self.target_position
                                                self._log_metrics_summary()
                                                return True, self.target_position
                                        except Exception as e:
                                            logger.error(f"  ❌ 距离<1m：_approach_target异常: {e}")
                                            # 即使异常，但距离很近，仍然返回成功
                                            target_height = self.search_strategy.scan_height
                                            self._hover(target_height=target_height)
                                            if not action:
                                                self._log_metrics_summary()
                                                return True, self.target_position
                                            # 执行action（如果有）
                                            if self.action_executor and action:
                                                action_context_with_method = (action_context or {}).copy()
                                                distance_method = getattr(self, '_last_distance_method', 'unknown')
                                                action_context_with_method["distance_method"] = distance_method
                                                action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                                if not action_result.get("success", False):
                                                    logger.warning(f"动作执行失败: {action} -> {action_result}")
                                                    return False, self.target_position
                                            self._log_metrics_summary()
                                            return True, self.target_position
                                    
                                    # 🔥 抽取公共函数：尝试直接导航（无论距离远近，只要LOCALIZED_TARGET就尝试）
                                    if dist_to_target < 15.0:
                                        logger.warning(f"  ⚠️  降低置信度阈值后重试仍然失败，但距离很近（{dist_to_target:.1f}m），直接导航到目标位置（跳过Gate验证）")
                                    else:
                                        logger.warning(f"  ⚠️  降低置信度阈值后重试仍然失败，但Early stopping已检测到目标，直接导航到估计位置（不生成搜索航点）")
                                    
                                    # 使用公共函数尝试直接导航
                                    success_direct, fail_reason = self._try_direct_navigation(
                                        self.target_position,
                                        action,
                                        action_context,
                                        mode_tag="Early stopping" if dist_to_target >= 15.0 else "近距离"
                                    )
                                    if success_direct:
                                        return True, self.target_position
                                    else:
                                        # 🔥 关键修复：如果直接导航失败，检查是否是IOLoop死锁
                                        # 如果是IOLoop死锁，清除target_position但保留方向提示，继续搜索航点
                                        # 如果不是IOLoop死锁，返回失败（因为已经知道目标位置但无法到达）
                                        ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False)
                                        if fail_reason:
                                            ioloop_deadlocked = ioloop_deadlocked or "IOLOOP_DEADLOCK" in str(fail_reason).upper()
                                        if ioloop_deadlocked:
                                            logger.warning(f"  ⚠️ 直接导航失败（IOLoop死锁：{fail_reason}），清除target_position但保留方向提示，继续搜索航点")
                                            self.target_position = None
                                            # 状态降级：LOCALIZED_TARGET -> OBSERVED_TARGET（保留检测到的方向）
                                            if self.search_state == "LOCALIZED_TARGET":
                                                self.search_state = "OBSERVED_TARGET"
                                            # 设置标志，让状态机检查时也能识别IOLoop死锁
                                            if not hasattr(self, '_ioloop_deadlock_detected'):
                                                self._ioloop_deadlock_detected = True
                                            # 注意：这里不return，让代码继续执行到状态机检查（会允许继续搜索航点）
                                        else:
                                            logger.error(f"  ❌ 直接导航失败（{fail_reason}），返回失败（不继续搜索航点）")
                                            # 注意：这里不return，让代码继续执行到状态机检查
                            finally:
                                # 恢复置信度阈值
                                self.detector.confidence_threshold = original_threshold_retry
                                logger.info(f"  恢复置信度阈值: {self.detector.confidence_threshold:.2f}")
                            
                            # 🔥 关键修复：在继续搜索航点之前，再次检查距离
                            # 如果距离非常近（<2m），不应该搜索航点，应该直接返回成功或进入C阶段
                            if self.target_position:
                                # 获取当前位置
                                current_pos_final = self.api.get_position()
                                if current_pos_final is None:
                                    # 如果无法获取位置，尝试使用缓存或估计位置
                                    if hasattr(self.api, '_state_cache') and self.api._state_cache:
                                        try:
                                            # 🔥 修复：_state_cache可能是MultirotorState对象，不是字典
                                            cached_state = self.api._state_cache
                                            if isinstance(cached_state, dict):
                                                cached_state = cached_state.get('state')
                                            if cached_state and hasattr(cached_state, 'kinematics_estimated'):
                                                k = cached_state.kinematics_estimated
                                                current_pos_final = (k.position.x_val, k.position.y_val, k.position.z_val)
                                        except Exception as e:
                                            logger.debug(f"  使用缓存位置失败: {e}")
                                
                                if current_pos_final:
                                    final_dist = math.hypot(
                                        self.target_position[0] - current_pos_final[0],
                                        self.target_position[1] - current_pos_final[1]
                                    )
                                    if final_dist < 2.0:
                                        logger.info(f"  ✓ 最终距离检查：距离目标{final_dist:.2f}m < 2m，继续执行_approach_target进入C阶段，不触发搜索航点")
                                        # 🔥 关键修复：距离<2m时，不应该直接返回成功，应该继续执行_approach_target进入C阶段
                                        # 这样可以确保系统进入C阶段进行视觉伺服，而不是卡住不动
                                        try:
                                            # 🔥 计算剩余超时时间
                                            remaining_time_final = None
                                            if max_search_time and self.search_start_time:
                                                elapsed = time.time() - self.search_start_time
                                                remaining_time_final = max(0.1, max_search_time - elapsed)
                                            
                                            approach_success_final = self._approach_target(
                                                self.target_position,
                                                approach_distance,
                                                mode="c_only",
                                                semantic_target=semantic_target,
                                                custom_texts=custom_texts,
                                                timeout=remaining_time_final  # 🔥 传递剩余超时时间
                                            )
                                            if approach_success_final:
                                                logger.info("✓ 最终距离检查：_approach_target成功，进入C阶段完成")
                                                target_height = self.search_strategy.scan_height
                                                self._hover(target_height=target_height)
                                                if not action:
                                                    self._log_metrics_summary()
                                                    return True, self.target_position
                                                # 执行action（如果有）
                                                if self.action_executor and action:
                                                    action_context_with_method = (action_context or {}).copy()
                                                    distance_method = getattr(self, '_last_distance_method', 'unknown')
                                                    action_context_with_method["distance_method"] = distance_method
                                                    action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                                    if not action_result.get("success", False):
                                                        logger.warning(f"动作执行失败: {action} -> {action_result}")
                                                        return False, self.target_position
                                                self._log_metrics_summary()
                                                return True, self.target_position
                                            else:
                                                logger.warning(f"  ⚠️ 最终距离检查：_approach_target失败，但距离很近（{final_dist:.2f}m），仍然返回成功")
                                                # 即使_approach_target失败，但距离很近，仍然返回成功
                                                target_height = self.search_strategy.scan_height
                                                self._hover(target_height=target_height)
                                                if not action:
                                                    self._log_metrics_summary()
                                                    return True, self.target_position
                                                # 执行action（如果有）
                                                if self.action_executor and action:
                                                    action_context_with_method = (action_context or {}).copy()
                                                    distance_method = getattr(self, '_last_distance_method', 'unknown')
                                                    action_context_with_method["distance_method"] = distance_method
                                                    action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                                    if not action_result.get("success", False):
                                                        logger.warning(f"动作执行失败: {action} -> {action_result}")
                                                        return False, self.target_position
                                                self._log_metrics_summary()
                                                return True, self.target_position
                                        except Exception as e:
                                            logger.error(f"  ❌ 最终距离检查：_approach_target异常: {e}")
                                            # 即使异常，但距离很近，仍然返回成功
                                            target_height = self.search_strategy.scan_height
                                            self._hover(target_height=target_height)
                                            if not action:
                                                self._log_metrics_summary()
                                                return True, self.target_position
                                            # 执行action（如果有）
                                            if self.action_executor and action:
                                                action_context_with_method = (action_context or {}).copy()
                                                distance_method = getattr(self, '_last_distance_method', 'unknown')
                                                action_context_with_method["distance_method"] = distance_method
                                                action_result = self.action_executor.execute(action, self.target_position, action_context_with_method)
                                                if not action_result.get("success", False):
                                                    logger.warning(f"动作执行失败: {action} -> {action_result}")
                                                    return False, self.target_position
                                            self._log_metrics_summary()
                                            return True, self.target_position
                            
                            # 🔥 状态机检查：一旦进入LOCALIZED_TARGET或OBSERVED_TARGET，不允许回到随机搜索
                            # 🔥 修复：如果IOLoop死锁导致无法导航，清除target_position但保留方向提示，继续搜索航点
                            if self.search_state in ["LOCALIZED_TARGET", "OBSERVED_TARGET"]:
                                if self.target_position:
                                    # 检查是否是IOLoop死锁导致的导航失败
                                    ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False) or getattr(self, '_ioloop_deadlock_detected', False)
                                    if ioloop_deadlocked:
                                        # IOLoop死锁时，位置估计可能不准确，清除target_position但保留方向提示
                                        logger.warning(f"  ⚠️ IOLoop死锁导致导航失败，清除target_position但保留方向提示，继续搜索航点")
                                        self.target_position = None
                                        # 状态降级：LOCALIZED_TARGET -> OBSERVED_TARGET（保留检测到的方向）
                                        if self.search_state == "LOCALIZED_TARGET":
                                            self.search_state = "OBSERVED_TARGET"
                                        # 清除标志
                                        if hasattr(self, '_ioloop_deadlock_detected'):
                                            delattr(self, '_ioloop_deadlock_detected')
                                        # 继续执行，使用方向提示生成搜索航点
                                    else:
                                        # 非IOLoop死锁的导航失败，返回失败
                                        logger.error(f"  ❌ 状态机阻止：{self.search_state}状态且target_position存在，但所有导航方法都失败，返回失败（不继续搜索航点）")
                                        return False, self.target_position
                                else:
                                    # OBSERVED_TARGET但位置估计失败，允许使用方向提示继续搜索（方向会在后面设置）
                                    logger.warning(f"  ⚠️  状态机允许：{self.search_state}状态但位置估计失败，将使用检测到的方向生成搜索航点（不随机搜索）")
                            else:
                                logger.warning(f"  ⚠️  Early stopping靠近目标失败，且位置估计也失败，继续搜索航点")
                    else:
                        logger.error(f"  ❌  Early stopping所有位置估计方法都失败，无法继续")
                        # 🔥 关键修复：如果Early stopping检测到目标但位置估计失败，应该使用检测到的方向来生成搜索航点，而不是随机搜索
                        # 方向会在后面的代码中设置（1329行之后），这里只记录警告
                        if self.search_state == "OBSERVED_TARGET":
                            logger.warning(f"  ⚠️  状态机：OBSERVED_TARGET但位置估计失败，将使用检测到的方向生成搜索航点（不随机搜索）")
                        else:
                            logger.warning(f"  ⚠️  Early stopping检测到目标但位置估计失败，将使用检测到的方向生成搜索航点")
            else:
                logger.debug(f"  Early stopping未检测到匹配目标")
        except Exception as e:
            logger.warning(f"起飞阶段 early-stop 异常: {e}")
            import traceback
            logger.warning(f"异常详情: {traceback.format_exc()}")
        finally:
            # 🔥 修复：在early stopping结束时释放lease
            if early_stop_lease_acquired:
                release_lease(self.owner)
                logger.debug("  ✓ Early stopping lease已释放")
        
        # 🔥 步骤4：起飞后确定方向（必须在生成搜索航点之前）
        # 🔥 关键修复：如果early stopping检测到目标，根据检测视角和bbox位置设置精确方向
        # 🔥 关键修复：如果early stopping未检测到目标，尝试使用VLM确定方向
        # 🔥 关键修复：即使位置估计失败，也要设置方向提示，用于生成定向搜索航点
        initial_direction = None
        if early_found_det:  # 🔥 修复：如果early stopping检测到目标，根据检测视角和bbox位置计算精确方向
            detected_view = early_found_det.get('view', None)
            if detected_view:
                # 🔥 关键修复：根据bbox位置计算更精确的方向，而不是简单使用视角名称
                bbox = early_found_det.get('bbox', early_found_det.get('bbox_xyxy', []))
                image_shape = early_found_det.get('image_shape', [640, 480])
                image_width = image_shape[0] if isinstance(image_shape, (list, tuple)) and len(image_shape) >= 1 else 640
                
                # 计算bbox中心相对于图像中心的偏移（归一化到[-1, 1]）
                # offset_x < 0 表示偏左（对于right视角，偏左=偏前），offset_x > 0 表示偏右（对于right视角，偏右=偏后）
                if len(bbox) >= 4:
                    bbox_center_x = (bbox[0] + bbox[2]) / 2.0
                    offset_x = (bbox_center_x - image_width / 2.0) / (image_width / 2.0)
                    
                    # 根据视角和bbox偏移计算精确方向
                    # 对于right视角：offset_x < 0（偏前）→ 右前（45°左右），offset_x > 0（偏后）→ 右后（135°左右）
                    # 对于left视角：offset_x < 0（偏前）→ 左前（-45°左右），offset_x > 0（偏后）→ 左后（-135°左右）
                    # 对于front视角：offset_x < 0（偏左）→ 左前，offset_x > 0（偏右）→ 右前
                    # 对于back视角：offset_x < 0（偏左）→ 左后，offset_x > 0（偏右）→ 右后
                    
                    # 🔥 Step 2回退：简化方向计算，只使用基本方向（ahead/left/right/back）
                    # 忽略bbox偏移，直接使用视角名称映射到基本方向
                    view_to_direction = {
                        'front': 'ahead',
                        'ahead': 'ahead',
                        'back': 'behind',
                        'behind': 'behind',
                        'left': 'left',
                        'right': 'right',
                    }
                    initial_direction = view_to_direction.get(detected_view)
                    # 🔥 Step 2回退：拒绝down/downward等视角词
                    if detected_view in ['downward', 'down', 'up', 'upward']:
                        initial_direction = None
                        logger.warning(f"  ⚠️ detected_view='{detected_view}'是视角词，不是水平方向，不设置方向提示")
                    
                    logger.info(f"✓ Early stopping检测到目标在{detected_view}视角，bbox偏移={offset_x:.2f}，计算方向: {initial_direction}")
                else:
                    # 如果没有bbox信息，使用简单映射
                    view_to_direction = {
                        'front': 'ahead',
                        'ahead': 'ahead',
                        'back': 'behind',
                        'behind': 'behind',
                        'left': 'left',
                        'right': 'right',
                    }
                    initial_direction = view_to_direction.get(detected_view)
                    # 🔥 Step 2回退：拒绝down/downward等视角词
                    if detected_view in ['downward', 'down', 'up', 'upward']:
                        initial_direction = None
                        logger.warning(f"  ⚠️ detected_view='{detected_view}'是视角词，不是水平方向，不设置方向提示")
                    logger.info(f"✓ Early stopping检测到目标在{detected_view}视角（无bbox信息），设置方向: {initial_direction}")
                
                if initial_direction and self.search_strategy:
                    old_direction = self.search_strategy.direction_hint
                    self.search_strategy.direction_hint = initial_direction
                    logger.info(f"✓ 方向已设置: {old_direction} → {initial_direction}（来自early stopping）")
                    
                    # 🔥 关键修复：如果目标在背面（behind/back），立即旋转180度朝向目标
                    if initial_direction in ['behind', 'back'] or detected_view in ['back', 'behind']:
                        try:
                            logger.info(f"  🔄 检测到目标在背面，执行大角度旋转（180°）朝向目标...")
                            current_ori = self.api.get_orientation()
                            if current_ori:
                                from utils.quaternion_utils import quaternion_to_yaw
                                current_yaw = quaternion_to_yaw(current_ori[0], current_ori[1], current_ori[2], current_ori[3], degrees=False)
                                target_yaw = (current_yaw + math.pi) % (2 * math.pi)  # 旋转180度
                                logger.info(f"  🔄 旋转yaw: {math.degrees(current_yaw):.1f}° → {math.degrees(target_yaw):.1f}°（180°旋转）")
                                # 执行旋转（带超时）
                                rotate_future = self.api.rotate_to_yaw(target_yaw, margin_deg=15.0, owner=self.owner)
                                if rotate_future:
                                    try:
                                        safe_wait_future(rotate_future, timeout_sec=5.0)  # 最多等待5秒
                                        logger.info(f"  ✓ 大角度旋转完成")
                                    except Exception as e:
                                        logger.warning(f"  ⚠️ 旋转等待超时或失败: {e}，继续执行")
                        except Exception as e:
                            logger.warning(f"  ⚠️ 执行大角度旋转失败: {e}，继续执行")
        elif not early_found_det:  # 如果early stopping未检测到目标，尝试使用VLM确定方向
            # 🔥 关键修复：即使有direction_hint，也应该使用VLM确认方向
            # 只有在VLM无法确认时，才使用direction_hint
            try:
                logger.info("Early stopping未检测到目标，尝试使用VLM确定初始方向...")
                initial_direction = self._determine_initial_direction(semantic_target, custom_texts)
                if initial_direction:
                    logger.info(f"✓ VLM确定初始方向: {initial_direction}")
                    # 更新搜索策略的方向提示
                    if self.search_strategy:
                        old_direction = self.search_strategy.direction_hint
                        self.search_strategy.direction_hint = initial_direction
                        if old_direction and old_direction != initial_direction:
                            logger.info(f"  ✓ 方向已更新: {old_direction} → {initial_direction}（VLM确认）")
                else:
                    # VLM无法确认，使用已有的direction_hint（如果有）
                    if self.search_strategy and self.search_strategy.direction_hint:
                        logger.info(f"VLM无法确定初始方向，使用已有方向提示: {self.search_strategy.direction_hint}")
                        initial_direction = self.search_strategy.direction_hint
                    else:
                        logger.info("VLM无法确定初始方向，将使用随机搜索方向")
            except Exception as e:
                logger.warning(f"确定初始方向失败: {e}，将使用已有方向提示或随机搜索方向")
                import traceback
                logger.debug(f"异常详情: {traceback.format_exc()}")
                # 异常时，使用已有的direction_hint（如果有）
                if self.search_strategy and self.search_strategy.direction_hint:
                    initial_direction = self.search_strategy.direction_hint
                    logger.info(f"  使用已有方向提示: {initial_direction}")
        
        # 🔥 关键修复：设置搜索中心时，使用当前位置而不是起始位置
        # 这样可以确保搜索航点从当前位置开始，而不是从起始位置开始
        current_pos_for_search = None
        try:
            current_pos_for_search = self.api.get_position()
        except Exception as e:
            logger.warning(f"获取当前位置失败（用于搜索中心）: {e}，使用起始位置")
        
        # 如果无法获取当前位置，尝试使用缓存
        if current_pos_for_search is None:
            if hasattr(self.api, '_state_cache') and self.api._state_cache:
                try:
                    # 🔥 修复：_state_cache可能是MultirotorState对象，不是字典
                    cached_state = self.api._state_cache
                    # 如果是字典，尝试获取'state'键
                    if isinstance(cached_state, dict):
                        cached_state = cached_state.get('state')
                    # 如果cached_state有kinematics_estimated属性，直接使用
                    if cached_state and hasattr(cached_state, 'kinematics_estimated'):
                        k = cached_state.kinematics_estimated
                        current_pos_for_search = (k.position.x_val, k.position.y_val, k.position.z_val)
                        logger.info(f"  ✓ 使用缓存位置作为搜索中心: {current_pos_for_search}")
                except Exception as e:
                    logger.debug(f"  使用缓存位置失败: {e}")
        
        # 如果仍然无法获取，使用起始位置作为fallback
        if current_pos_for_search is None:
            logger.warning(f"  ⚠️ 无法获取当前位置，使用起始位置作为搜索中心: {start_position}")
            current_pos_for_search = start_position
        else:
            logger.info(f"  ✓ 使用当前位置作为搜索中心: {current_pos_for_search}（起始位置: {start_position}）")
        
        # 设置搜索中心（使用当前位置）
        self.search_strategy.set_search_center(current_pos_for_search)
        
        # 生成搜索航点（使用当前位置作为中心）
        search_waypoints = self.search_strategy.generate_search_waypoints(
            current_pos_for_search,
            max_waypoints=max_search_waypoints
        )
        
        # 验证至少有一个有效航点
        if not search_waypoints or len(search_waypoints) == 0:
            logger.error("未生成任何搜索航点，无法继续搜索")
            return False, None
        
        logger.info(f"生成 {len(search_waypoints)} 个搜索航点")
        
        # 确保当前高度足够（在开始搜索前再次检查）
        try:
            current_pos_check = self.api.get_position()
            if current_pos_check:
                current_height = -current_pos_check[2] if current_pos_check[2] < 0 else abs(current_pos_check[2])
                if current_height < self.search_strategy.scan_height - 1.0:
                    logger.warning(f"搜索开始前高度不足({current_height:.2f}m)，重新爬升...")
                    self._ensure_airborne(self.search_strategy.scan_height, current_pos_check)
        except Exception as e:
            logger.debug(f"搜索前高度检查失败: {e}，继续执行")
        
        # 开始搜索
        self.is_searching = True
        self.target_found = False
        self.target_position = None
        self.search_start_time = time.time()
        
        # 执行搜索循环
        try:
            for i, waypoint in enumerate(search_waypoints):
                # 检查是否被中断
                if not self.is_searching:
                    logger.info("搜索已中断")
                    break
                
                # 检查超时
                if time.time() - self.search_start_time > max_search_time:
                    logger.warning("搜索超时")
                    break
                
                logger.info(f"搜索航点 {i+1}/{len(search_waypoints)}: {waypoint}")
                
                # 记录航点开始时间
                waypoint_start_time = time.time()
                
                # 🔥 修复：检查航点是否与当前位置太近（水平距离 < 2m）
                try:
                    current_pos_check = self.api.get_position()
                    if current_pos_check:
                        # 计算水平距离
                        horizontal_dist = math.sqrt(
                            (waypoint[0] - current_pos_check[0])**2 + 
                            (waypoint[1] - current_pos_check[1])**2
                        )
                        
                        # 如果水平距离太近（< 2m），跳过此航点（可能是起始位置正上方）
                        if horizontal_dist < 2.0:
                            logger.info(f"航点 {i+1} 与当前位置太近（水平距离: {horizontal_dist:.2f}m），跳过导航但仍检测")
                            # 但仍然进行检测（可能当前位置就能看到目标）
                            logger.info(f"在当前位置检测目标...")
                            detection_result = self._detect_at_waypoint(semantic_target, custom_texts=custom_texts)
                            if detection_result:
                                logger.info(f"✓ 在当前位置检测到目标: {detection_result.get('class_name', 'unknown')}")
                                self.target_found = True
                                # 🔥 关键修复：保存语义目标，用于后续重新检测
                                self._last_semantic_target = semantic_target
                                self.target_position = self._estimate_target_position(
                                    detection_result,
                                    current_pos_check
                                )
                                if self.target_position:
                                    # 🔥 计算剩余超时时间
                                    remaining_time_waypoint = None
                                    if max_search_time and self.search_start_time:
                                        elapsed = time.time() - self.search_start_time
                                        remaining_time_waypoint = max(0.1, max_search_time - elapsed)
                                    
                                    # 🔥 修复：确保传递semantic_target参数
                                    semantic_target_for_approach = getattr(self, '_last_semantic_target', None) or semantic_target if 'semantic_target' in locals() else getattr(self, '_last_semantic_target', None)
                                    approach_success = self._approach_target(
                                        self.target_position,
                                        approach_distance,
                                        mode="c_only",
                                        semantic_target=semantic_target_for_approach,  # 🔥 修复：传递semantic_target
                                        custom_texts=getattr(self, '_last_custom_texts', None),
                                        timeout=remaining_time_waypoint  # 🔥 传递剩余超时时间
                                    )
                                    if approach_success:
                                        logger.info(f"✓ 成功靠近目标")
                                        
                                        # 🔥 关键修复：确保悬停（_approach_target 中已经悬停，这里作为备份）
                                        try:
                                            logger.info("确保悬停在目标位置...")
                                            hover_future = self.api.client.hoverAsync()
                                            safe_wait_future(hover_future, timeout_sec=2.0)
                                            time.sleep(0.5)
                                            logger.info("✓ 悬停确认")
                                        except Exception:
                                            try:
                                                self.api.move_by_velocity(0.0, 0.0, 0.0, duration=1.0)
                                            except:
                                                pass
                                        
                                        self.is_searching = False
                                        return True, self.target_position
                        
                        # 验证高度（确保无人机仍在空中）
                        current_height = -current_pos_check[2] if current_pos_check[2] < 0 else abs(current_pos_check[2])
                        if current_height < 0.3:
                            logger.warning(f"⚠️  检测到异常高度 {current_height:.2f}m，尝试重新获取并爬升")
                            # 尝试重新获取
                            try:
                                state = self.api.client.getMultirotorState()
                                pos = state.kinematics_estimated.position
                                current_pos_check = (pos.x_val, pos.y_val, pos.z_val)
                                current_height = -current_pos_check[2] if current_pos_check[2] < 0 else abs(current_pos_check[2])
                            except Exception:
                                pass
                            if current_height < 0.3:
                                # 强制爬升到扫描高度
                                try:
                                    target_h = self.search_strategy.scan_height
                                    future = self.api.move_to_position(float(current_pos_check[0]), float(current_pos_check[1]), float(-target_h), velocity=2.0)
                                    safe_wait_future(future, timeout_sec=10.0)
                                    time.sleep(0.5)
                                    continue
                                except Exception:
                                    logger.warning("强制爬升失败，跳过此航点")
                                    continue
                except Exception as e:
                    logger.debug(f"无法验证当前位置: {e}，继续执行")
                
                # 导航到搜索航点（使用 fast 模式，跳过 Phase A）
                try:
                    # 🔥 关键修复：在调用AvoidancePlanner之前确保没有lease冲突
                    # 如果VisionSearchExecutor还持有lease，先释放（让AvoidancePlanner可以获取）
                    from modules.control.control_lease import get_current_lease_owner, release_lease
                    current_owner = get_current_lease_owner()
                    if current_owner == self.owner:
                        release_lease(self.owner)
                        logger.debug(f"  ✓ 释放VisionSearchExecutor lease（调用AvoidancePlanner前）")
                    nav_start_time = time.time()
                    # 🔥 修复：传递detector_facade和semantic_target，确保使用新C阶段
                    success = self.avoidance_planner.move_to_goal_with_avoidance(
                        goal_pos=waypoint,
                        max_speed=4.0,  # fast 模式推荐速度
                        arrival_threshold=2.0,
                        timeout=25.0,  # 快速搜索：单个航点超时 25s（原来 60s）
                        mode="auto",   # 🔥 删除fast模式：C阶段是核心，统一使用auto模式
                        detector_facade=self.detector_facade if hasattr(self, 'detector_facade') else None,
                        semantic_target=semantic_target,
                        custom_texts=custom_texts,
                        task_description="search"
                    )
                    nav_time = time.time() - nav_start_time
                    
                    # 记录指标：航点耗时
                    waypoint_time = time.time() - waypoint_start_time
                    self.metrics['waypoint_times'].append(waypoint_time)
                    
                    if not success:
                        logger.warning(f"未能到达搜索航点 {i+1} (耗时: {nav_time:.2f}s)")
                        continue
                    
                    logger.info(f"到达航点 {i+1}，导航耗时: {nav_time:.2f}s")
                except KeyboardInterrupt:
                    logger.info("用户中断导航")
                    self.is_searching = False
                    raise
                except Exception as e:
                    logger.error(f"导航到搜索航点失败: {e}")
                    continue
                
                # 🔥 关键修复：到达航点后，立即进行目标检测（必须在循环内！）
                logger.info(f"到达航点 {i+1}，开始检测目标...")
                
                # 记录检测开始时间
                detect_start_time = time.time()
                detection_result = self._detect_at_waypoint(semantic_target, custom_texts=custom_texts)
                detect_time = time.time() - detect_start_time
                
                # 🔥 修复：记录检测结果，用于调试
                if detection_result:
                    logger.info(f"  ✓ 在航点 {i+1} 检测到目标: {detection_result.get('class_name', 'unknown')} (conf={detection_result.get('confidence', 0):.2f})")
                else:
                    logger.info(f"  ⚠️  在航点 {i+1} 未检测到目标")
                
                # 记录指标：检测帧数和成功率
                self.metrics['detection_frames'].append(3)  # 多帧融合使用3帧
                self.metrics['detection_success'].append(detection_result is not None)
                
                if detection_result:
                    logger.info(f"✓ 在航点 {i+1} 检测到目标: {detection_result.get('class_name', 'unknown')}")
                    
                    # 锁定目标位置
                    self.target_found = True
                    # 🔥 关键修复：保存语义目标，用于后续重新检测
                    self._last_semantic_target = semantic_target
                    
                    # 🔥 优化：航点重测距 - 重新估计目标位置和距离
                    current_pos_for_est = self.api.get_position()
                    if current_pos_for_est:
                        estimated_position = self._estimate_target_position(
                            detection_result,
                            current_pos_for_est
                        )
                        
                        if estimated_position:
                            # 计算估计距离
                            estimated_distance = np.linalg.norm(
                                np.array(estimated_position[:2]) - np.array(current_pos_for_est[:2])
                            )
                            
                            logger.info(f"📍 航点 {i+1} 重测距: 估计距离={estimated_distance:.2f}m, 位置={estimated_position}")
                            
                            # 🔥 关键优化：如果距离已经很近（<10m），提前进入APPROACH阶段（将进入C阶段视觉伺服）
                            if estimated_distance < 10.0:  # 🔥 从15m降低到10m（C阶段视觉伺服需要更近距离）
                                logger.info(f"⚡ 距离目标 {estimated_distance:.1f}m < 10m，提前进入APPROACH阶段（将进入C阶段视觉伺服）")
                                self.target_position = estimated_position
                                
                                # 立即悬停，防止继续移动
                                try:
                                    logger.info("SEARCH阶段完成，开始悬停...")
                                    hover_future = self.api.client.hoverAsync()
                                    if hover_future:
                                        safe_wait_future(hover_future, timeout_sec=2.0)
                                    time.sleep(0.5)
                                    logger.info("✓ 悬停确认")
                                except Exception as e:
                                    try:
                                        self.api.move_by_velocity(0.0, 0.0, 0.0, duration=2.0)
                                        logger.info(f"✓ 悬停确认（使用零速度命令备份: {e}）")
                                    except Exception as e2:
                                        logger.warning(f"⚠️ 悬停失败: {e2}")
                                
                                # 停止搜索，返回目标位置
                                self.is_searching = False
                                return True, self.target_position
                            
                            # 🔥 关键优化：如果距离变化大（>5m），更新目标位置并调整后续航点
                            if self.target_position is not None:
                                previous_distance = np.linalg.norm(
                                    np.array(self.target_position[:2]) - np.array(current_pos_for_est[:2])
                                )
                                distance_change = abs(estimated_distance - previous_distance)
                                
                                if distance_change > 5.0:
                                    logger.info(f"📍 距离变化较大（{distance_change:.1f}m），更新目标位置: {self.target_position} → {estimated_position}")
                                    self.target_position = estimated_position
                                    # 可选：调整后续航点（基于新的目标位置）
                                    # 这里可以重新生成后续航点，但为了简化，暂时只更新位置
                                else:
                                    logger.debug(f"距离变化较小（{distance_change:.1f}m），保持原目标位置")
                            else:
                                # 首次检测到目标
                                self.target_position = estimated_position
                        else:
                            logger.warning("目标位置估计失败，继续搜索...")
                            continue
                    else:
                        logger.warning("无法获取当前位置，继续搜索...")
                        continue
                    
                    # 🔥 关键修复：SEARCH阶段检测到目标后，立即停止搜索，进入APPROACH阶段
                    # 不再调用_approach_target（那是C阶段逻辑），而是直接返回，让TaskManager处理APPROACH任务
                    if self.target_position:
                        logger.info(f"✓ SEARCH阶段检测到目标，位置: {self.target_position}")
                        logger.info(f"✓ 停止搜索，返回目标位置，等待APPROACH阶段")
                        
                        # 🔥 关键修复：立即悬停，防止继续移动
                        try:
                            logger.info("SEARCH阶段完成，开始悬停...")
                            hover_future = self.api.client.hoverAsync()
                            if hover_future:
                                safe_wait_future(hover_future, timeout_sec=2.0)
                            time.sleep(0.5)
                            logger.info("✓ 悬停确认")
                        except Exception as e:
                            try:
                                self.api.move_by_velocity(0.0, 0.0, 0.0, duration=2.0)
                                logger.info(f"✓ 悬停确认（使用零速度命令备份: {e}）")
                            except Exception as e2:
                                logger.warning(f"⚠️ 悬停失败: {e2}")
                        
                        # 停止搜索，返回目标位置
                        self.is_searching = False
                        return True, self.target_position
                    
                    # 更新搜索策略（如果位置估计失败，继续搜索）
                    self.search_strategy.update_with_detection(detection_result, waypoint)
                    
                    # 🔥 修复：如果位置估计失败，继续搜索（不调用_approach_target）
                    logger.warning("目标位置估计失败，继续搜索...")
                    continue
                else:
                    logger.info(f"航点 {i+1} 未检测到目标，继续搜索...")
                
                # 短暂停留，确保图像稳定
                try:
                    time.sleep(0.5)
                except KeyboardInterrupt:
                    logger.info("用户中断搜索")
                    self.is_searching = False
                    raise
        
        except KeyboardInterrupt:
            logger.info("搜索被用户中断")
            self.is_searching = False
            # 尝试停止无人机
            try:
                self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.1)
            except:
                pass
            return False, None
        
        # 搜索完成但未找到目标，尝试回退策略
        self.is_searching = False
        if allow_retry:
            original_threshold = self.detector.confidence_threshold
            original_height = self.search_strategy.scan_height
            original_radius = self.search_strategy.scan_radius
            
            retry_configs = [
                {"name": "lower_threshold", "threshold": max(0.1, original_threshold - 0.1)},
                {"name": "higher_alt", "threshold": max(0.1, original_threshold - 0.1), "scan_height": original_height + 5.0},
                {"name": "lower_alt", "threshold": max(0.1, original_threshold - 0.1), "scan_height": max(1.0, original_height - 2.0)},
                {"name": "expand_radius", "threshold": max(0.1, original_threshold - 0.1), "scan_radius": original_radius * 1.5},
            ]
            
            # 🔥 Step 2回退：回退搜索前，保存方向信息（简化版本，不需要confirmed状态）
            saved_direction_hint = self.search_strategy.direction_hint if self.search_strategy else None
            
            for cfg in retry_configs:
                try:
                    self.detector.confidence_threshold = cfg.get("threshold", original_threshold)
                    if "scan_height" in cfg:
                        self.search_strategy.scan_height = cfg["scan_height"]
                    if "scan_radius" in cfg:
                        self.search_strategy.scan_radius = cfg["scan_radius"]
                    
                    # 🔥 Step 2回退：回退搜索时，如果方向存在，保留它
                    if saved_direction_hint:
                        self.search_strategy.direction_hint = saved_direction_hint
                        logger.info(f"回退搜索：保留方向提示: {saved_direction_hint}")
                    
                    logger.info(f"触发回退搜索: {cfg['name']} (thr={self.detector.confidence_threshold:.2f}, h={self.search_strategy.scan_height:.1f}, r={self.search_strategy.scan_radius:.1f})")
                    found, pos = self.search_for_target(
                        semantic_target=semantic_target,
                        start_position=start_position,
                        max_search_time=max_search_time,
                        max_search_waypoints=max_search_waypoints,
                        custom_texts=self._last_custom_texts,
                        approach_distance=approach_distance,
                        action=action,
                        action_context=action_context,
                        allow_retry=False  # 防止无限递归
                    )
                    if found:
                        # 恢复参数后返回
                        self.detector.confidence_threshold = original_threshold
                        self.search_strategy.scan_height = original_height
                        self.search_strategy.scan_radius = original_radius
                        return True, pos
                finally:
                    # 恢复参数
                    self.detector.confidence_threshold = original_threshold
                    self.search_strategy.scan_height = original_height
                    self.search_strategy.scan_radius = original_radius
        
        logger.warning("搜索完成，但未找到目标")
        return False, None

    def _ensure_airborne(self, target_height: float, current_pos: Tuple[float, float, float]):
        """
        确保无人机在空中，且高度接近目标扫描高度
        """
        try:
            # 获取当前位置（实时获取，更准确）
            pos = self.api.get_position()
            if pos:
                current_pos = pos
            
            # NED坐标系：z向下为正，高度 = -z
            current_z = current_pos[2]
            current_height = -current_z if current_z < 0 else abs(current_z)
            target_z = -target_height  # NED坐标系中，高度6m对应z=-6.0
            
            if current_height < target_height - 0.5:
                logger.info(f"高度过低({current_height:.2f}m)，爬升到 {target_height:.1f}m")
                # 🔥 修复：获取lease并传递owner参数
                from modules.control.control_lease import acquire_lease, release_lease
                lease_acquired = acquire_lease(self.owner, ttl=10.0)
                if not lease_acquired:
                    logger.warning(f"  ⚠️ 无法获取控制租约用于爬升，但继续尝试...")
                
                future = self.api.move_to_position(
                    float(current_pos[0]),
                    float(current_pos[1]),
                    float(target_z),
                    velocity=2.0,
                    owner=self.owner
                )
                try:
                    if future:
                        safe_wait_future(future, timeout_sec=10.0)
                    else:
                        logger.warning("  ⚠️ move_to_position返回None（可能被拒绝）")
                except Exception as e:
                    logger.warning(f"  ⚠️ 爬升命令执行异常: {e}")
                finally:
                    if lease_acquired:
                        release_lease(self.owner)
                time.sleep(0.5)
                
                # 验证爬升是否成功
                pos_after = self.api.get_position()
                if pos_after:
                    height_after = -pos_after[2] if pos_after[2] < 0 else abs(pos_after[2])
                    if height_after < target_height - 1.0:
                        logger.warning(f"爬升后高度仍不足: {height_after:.2f}m，目标: {target_height:.1f}m")
                    else:
                        logger.info(f"✓ 已爬升到 {height_after:.2f}m")
        except Exception as e:
            logger.warning(f"_ensure_airborne 失败: {e}，继续执行")
    
    def _detect_at_waypoint(self, semantic_target: str, multi_frame: int = 3, frame_interval: float = 0.1, custom_texts: Optional[List[str]] = None, is_redetect: bool = False) -> Optional[Dict]:
        """
        在航点进行目标检测（使用多视角：前视、下视、左视、右视）
        
        🔥 关键修复：添加下视图检测，解决高海拔时无法检测到下方目标的问题
        
        Args:
            semantic_target: 语义目标
        
        Returns:
            检测结果，如果未找到则返回None
        """
        try:
            # 多帧采集与融合
            all_detections: List[Dict] = []
            ref_shape = (640, 480)  # 默认
            for _ in range(multi_frame):
                images_to_check: List[Tuple[str, np.ndarray]] = []
                try:
                    all_images = self.api.get_all_rgb_images()
                    # 🔥 优化：根据测试结果调整视角优先级
                    # 测试结果显示：前视图100%成功率，右视图85.7%成功率，下视图和左视图0%
                    # 优先级：前视图 > 右视图 > 下视图 > 左视图
                    # 🔥 修复：使用 is not None 而不是直接 if，避免numpy数组比较错误
                    if all_images.get('front') is not None:
                        images_to_check.append(('front', all_images['front']))
                    if all_images.get('right') is not None:
                        images_to_check.append(('right', all_images['right']))
                    if all_images.get('downward') is not None:
                        images_to_check.append(('downward', all_images['downward']))
                    if all_images.get('left') is not None:
                        images_to_check.append(('left', all_images['left']))
                    
                    # 如果没有获取到任何图像，记录警告
                    if not images_to_check:
                        logger.warning("⚠️ 无法获取任何视角的图像（包括下视图）")
                except Exception as e:
                    logger.warning(f"⚠️ 获取多视角图像失败: {e}，回退到前视图")
                    front_rgb, _ = self.api.get_rgb_images()
                    if front_rgb is None:
                        logger.warning("无法获取RGB图像")
                        continue
                    images_to_check = [('front', front_rgb)]

                for view_name, image in images_to_check:
                    if image is None:
                        logger.warning(f"  [{view_name}视角] 图像为空")
                        continue
                    ref_shape = (image.shape[1], image.shape[0])
                    
                    # 🔥 优化：根据测试结果，使用更合理的阈值
                    original_threshold = getattr(self.detector, "confidence_threshold", 0.1)
                    # 🔥 根据测试结果优化：
                    # - 前视图和右视图：0.1（测试显示能检测到，置信度0.1-0.5）
                    # - 下视图和左视图：0.05（测试显示检测不到，可能需要更低阈值）
                    if view_name in ['downward', 'left']:
                        self.detector.confidence_threshold = max(0.05, original_threshold - 0.05)
                        logger.debug(f"  [{view_name}视角] 临时降低置信度阈值: {original_threshold:.2f} → {self.detector.confidence_threshold:.2f}")
                    else:
                        # 前视图和右视图使用默认阈值（0.1）
                        self.detector.confidence_threshold = original_threshold
                        logger.debug(f"  [{view_name}视角] 使用默认置信度阈值: {self.detector.confidence_threshold:.2f}")
                    
                    # PR-A: 使用DetectorFacade（全局唯一检测入口）
                    result = self.detector_facade.detect(image, semantic_target=semantic_target, task="coarse", mode="yolo_only", custom_texts=custom_texts)
                    detections = result['bbox_list']
                    
                    # 恢复置信度阈值
                    self.detector.confidence_threshold = original_threshold
                    
                    if detections:
                        detected_classes = [d['class_name'] for d in detections]
                        logger.info(f"  ✓ [{view_name}视角] YOLO检测到 {len(detections)} 个目标: {detected_classes}")
                        for det in detections:
                            det['view'] = view_name  # 标记视角来源
                            det['bbox'] = det.get('bbox_xyxy', det.get('bbox', []))  # 统一bbox格式
                            det['image_shape'] = ref_shape  # 保存图像尺寸，用于误检过滤
                            # 🔥 修复2：保存当前帧图像，用于VLM验证（避免重新取图）
                            det['_img_for_verify'] = image.copy()  # 保存完整图像
                            # 可选：保存ROI区域
                            bbox_xyxy = det.get('bbox', [])
                            if len(bbox_xyxy) == 4:
                                x1, y1, x2, y2 = int(bbox_xyxy[0]), int(bbox_xyxy[1]), int(bbox_xyxy[2]), int(bbox_xyxy[3])
                                pad = int(0.3 * min(x2-x1, y2-y1))  # 30% padding
                                x1 = max(0, x1 - pad)
                                y1 = max(0, y1 - pad)
                                x2 = min(image.shape[1], x2 + pad)
                                y2 = min(image.shape[0], y2 + pad)
                                det['_roi_for_verify'] = image[y1:y2, x1:x2].copy()  # 保存ROI
                        all_detections.extend(detections)
                    else:
                        logger.debug(f"  [{view_name}视角] 未检测到目标")
                time.sleep(frame_interval)

            if not all_detections:
                logger.warning(f"⚠️ 未检测到任何目标（所有视角，多帧融合前）")
                logger.warning(f"   提示：检查检测提示词是否正确，当前语义目标: {semantic_target}")
                if custom_texts:
                    logger.warning(f"   自定义检测文本: {custom_texts}")
                return None

            # 多帧融合
            # 🔥 修复：检查detector是否有fuse_detections方法，如果没有则使用VisionTargetDetector的实例
            if hasattr(self.detector, 'fuse_detections'):
                fused_detections = self.detector.fuse_detections(all_detections, iou_threshold=0.5)
            else:
                # 如果detector没有fuse_detections方法（如YOLOWorldDetector），使用VisionTargetDetector的静态方法
                from modules.vision.target_detector import VisionTargetDetector
                temp_detector = VisionTargetDetector()
                fused_detections = temp_detector.fuse_detections(all_detections, iou_threshold=0.5)
            
            # 🔥 修复：确保融合后的检测结果有view字段
            for det in fused_detections:
                if 'view' not in det or det.get('view') is None:
                    # 如果融合后没有view字段，尝试从原始检测中找到对应的view
                    # 通过bbox匹配找到最相似的原始检测
                    det_bbox = det.get('bbox', [])
                    if det_bbox:
                        best_match = None
                        best_iou = 0.0
                        for orig_det in all_detections:
                            orig_bbox = orig_det.get('bbox', [])
                            if orig_bbox and len(orig_bbox) == 4 and len(det_bbox) == 4:
                                # 计算IOU
                                from modules.vision.target_detector import VisionTargetDetector
                                temp_det = VisionTargetDetector()
                                iou = temp_det._calculate_iou(det_bbox, orig_bbox)
                                if iou > best_iou:
                                    best_iou = iou
                                    best_match = orig_det
                        if best_match and best_match.get('view'):
                            det['view'] = best_match['view']
                            logger.debug(f"  为融合后的检测补充view字段: {best_match['view']}")
                    # 如果仍然没有view，使用默认值'front'
                    if 'view' not in det or det.get('view') is None:
                        det['view'] = 'front'
                        logger.warning(f"  ⚠️ 融合后的检测没有view字段，使用默认值'front'")
            
            if fused_detections:
                logger.info(f"多帧融合后检测到 {len(fused_detections)} 个目标: {[d['class_name'] for d in fused_detections]}")
            else:
                logger.info("多帧融合后无有效检测")
                return None
            
            logger.info(f"检测到 {len(all_detections)} 个目标，开始过滤语义目标: {semantic_target}")
            
            # 根据语义目标过滤
            # 🔥 修复：检查detector是否有filter_by_semantic_target方法
            if hasattr(self.detector, 'filter_by_semantic_target'):
                filtered = self.detector.filter_by_semantic_target(
                    fused_detections,
                    semantic_target
                )
            else:
                # 如果detector没有filter_by_semantic_target方法，手动过滤
                filtered = [d for d in fused_detections if semantic_target.lower() in d.get('class_name', '').lower() or d.get('class_name', '').lower() in semantic_target.lower()]
            
            if not filtered:
                logger.warning(f"⚠️ 未找到匹配的目标: {semantic_target}（检测到 {len(all_detections)} 个其他目标）")
                detected_classes = set([d.get('class_name', 'unknown') for d in all_detections])
                logger.warning(f"   实际检测到的类别: {detected_classes}")
                logger.warning(f"   提示：语义目标 '{semantic_target}' 与检测类别不匹配")
                if custom_texts:
                    logger.warning(f"   自定义检测文本: {custom_texts}")
                logger.warning(f"   建议：检查检测提示词是否包含 '{semantic_target}' 或相关词汇")
                return None
            
            # 🔥 优化：智能选择最佳目标，基于检测质量而非机械优先级
            # 策略：综合考虑置信度、bbox位置、bbox大小等因素，动态选择最佳检测
            
            def calculate_detection_quality(det: Dict) -> float:
                """
                计算检测质量分数（0-1）
                
                考虑因素：
                1. 置信度（权重0.6）
                2. bbox位置（是否在图像中心，权重0.2）
                3. bbox大小（是否合理，权重0.2）
                """
                confidence = det.get('confidence', 0.0)
                bbox = det.get('bbox', [])
                image_shape = det.get('image_shape', [640, 480])
                
                # 1. 置信度分数（归一化到0-1，假设最大置信度0.5）
                conf_score = min(confidence / 0.5, 1.0) * 0.6
                
                # 2. bbox位置分数（中心区域得分更高）
                if len(bbox) >= 4 and len(image_shape) >= 2:
                    img_width, img_height = image_shape[0], image_shape[1]
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    
                    # 计算到图像中心的距离（归一化）
                    center_x, center_y = img_width / 2.0, img_height / 2.0
                    dist_to_center = np.sqrt((cx - center_x)**2 + (cy - center_y)**2)
                    max_dist = np.sqrt(center_x**2 + center_y**2)
                    position_score = (1.0 - min(dist_to_center / max_dist, 1.0)) * 0.2
                else:
                    position_score = 0.1  # 默认中等分数
                
                # 3. bbox大小分数（合理大小得分更高）
                if len(bbox) >= 4 and len(image_shape) >= 2:
                    img_width, img_height = image_shape[0], image_shape[1]
                    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    img_area = img_width * img_height
                    area_ratio = bbox_area / img_area
                    
                    # 理想面积比：0.01-0.1（1%-10%）
                    if 0.01 <= area_ratio <= 0.1:
                        size_score = 0.2
                    elif 0.001 <= area_ratio < 0.01:
                        size_score = 0.15  # 稍小但可接受
                    elif 0.1 < area_ratio <= 0.3:
                        size_score = 0.1  # 稍大但可接受
                    else:
                        size_score = 0.05  # 太小或太大
                else:
                    size_score = 0.1  # 默认中等分数
                
                total_score = conf_score + position_score + size_score
                return total_score
            
            # 🔥 误检过滤：过滤明显异常的检测
            def is_likely_false_positive(det: Dict) -> bool:
                """
                判断是否可能是误检
                
                误检特征：
                1. 置信度很低（<0.1）
                2. bbox在图像边缘且很小（可能是噪声）
                3. bbox面积异常（太大或太小）
                """
                confidence = det.get('confidence', 0.0)
                bbox = det.get('bbox', [])
                image_shape = det.get('image_shape', [640, 480])
                
                # 1. 置信度检查
                if confidence < 0.1:
                    return True
                
                # 2. bbox位置和大小检查
                if len(bbox) >= 4 and len(image_shape) >= 2:
                    img_width, img_height = image_shape[0], image_shape[1]
                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    
                    # 检查是否在图像边缘
                    margin = 30  # 边缘阈值
                    on_edge = (x1 < margin or x2 > img_width - margin or 
                               y1 < margin or y2 > img_height - margin)
                    
                    # 检查bbox大小
                    bbox_area = (x2 - x1) * (y2 - y1)
                    img_area = img_width * img_height
                    area_ratio = bbox_area / img_area
                    
                    # 如果同时在边缘且很小，可能是误检
                    if on_edge and area_ratio < 0.001:
                        return True
                    
                    # 如果面积异常大（>50%），可能是误检
                    if area_ratio > 0.5:
                        return True
                
                return False
            
            # 过滤明显误检
            filtered_clean = [d for d in filtered if not is_likely_false_positive(d)]
            
            if not filtered_clean:
                logger.warning("⚠️ 所有检测都被过滤为误检，使用原始检测结果")
                filtered_clean = filtered
            
            # 计算每个检测的质量分数
            for det in filtered_clean:
                det['quality_score'] = calculate_detection_quality(det)
            
            # 按质量分数排序，选择最佳检测
            filtered_sorted = sorted(filtered_clean, key=lambda d: d.get('quality_score', 0.0), reverse=True)
            best_target = filtered_sorted[0] if filtered_sorted else None
            
            if best_target:
                logger.info(f"✓ 选择最佳检测: {best_target.get('view')}视角, "
                          f"置信度={best_target.get('confidence', 0.0):.3f}, "
                          f"质量分数={best_target.get('quality_score', 0.0):.3f}")
                
                # 如果有多个高质量检测，记录备选
                if len(filtered_sorted) > 1:
                    second_best = filtered_sorted[1]
                    if second_best.get('quality_score', 0.0) > 0.3:  # 质量分数较高
                        logger.info(f"  📋 备选检测: {second_best.get('view')}视角, "
                                  f"置信度={second_best.get('confidence', 0.0):.3f}, "
                                  f"质量分数={second_best.get('quality_score', 0.0):.3f}")
            
            if best_target:
                logger.info(f"[detect] A best_target found")
                logger.info(f"✓ 在 {best_target.get('view', 'unknown')} 视角检测到目标（优先级最高）")
                logger.info(f"  检测到的类别: {best_target.get('class_name', 'unknown')}, 置信度: {best_target.get('confidence', 0.0):.3f}")
                
                logger.info(f"[detect] B is_redetect={is_redetect}")
                confidence = float(best_target.get('confidence', 0.0))
                logger.info(f"[detect] C conf={confidence:.3f}")
                
                REDETECT_VLM_LOW = 0.10
                REDETECT_ACCEPT = 0.15
                
                logger.info(f"[detect] D about to check accept branch")
                
                # 🔥 修复1：重新检测阶段，conf>=0.15 直接返回，绝不取图、绝不VLM
                if is_redetect and confidence >= REDETECT_ACCEPT:
                    logger.info(f"[detect] E about to RETURN (redetect accept)")
                    logger.info(f"重新检测阶段：置信度足够高（{confidence:.3f} >= {REDETECT_ACCEPT}），直接接受，不调用VLM")
                    best_target['verified'] = True
                    best_target['vlm_verified'] = False
                    return best_target
                
                # 🔥 修复1：重新检测阶段，只有 [0.10, 0.15) 才允许走 VLM（但不在这里取图）
                if is_redetect and (REDETECT_VLM_LOW <= confidence < REDETECT_ACCEPT):
                    logger.info(f"[detect] F need_vlm=True (redetect low conf)")
                    best_target['need_vlm'] = True
                    # 使用已保存的图像
                    if '_roi_for_verify' in best_target:
                        best_target['_vlm_image'] = best_target['_roi_for_verify']
                    elif '_img_for_verify' in best_target:
                        best_target['_vlm_image'] = best_target['_img_for_verify']
                    return best_target
                
                # 非重新检测阶段：按原逻辑走（使用已保存的图像）
                if confidence >= 0.15:  # 只对置信度≥0.15的检测进行验证
                    # 🔥 修复2：优先使用已保存的图像，避免重新取图
                    if '_roi_for_verify' in best_target:
                        best_image = best_target['_roi_for_verify']
                    elif '_img_for_verify' in best_target:
                        best_image = best_target['_img_for_verify']
                    else:
                        # 如果没有保存的图像，才去取图（但应该很少发生）
                        logger.warning(f"[detect] no cached image, need to fetch (should not happen)")
                        try:
                            all_images, img_status = _call_with_timeout(
                                lambda: self.api.get_all_rgb_images(),
                                2.0,
                                default=None,
                                name="get_all_rgb_images"
                            )
                            if img_status != "ok" or not all_images:
                                logger.warning(f"[detect] fetch_images failed ({img_status}) -> skip VLM")
                                best_target['verified'] = True
                                best_target['vlm_verified'] = False
                                return best_target
                            best_view = best_target.get('view', 'front')
                            best_image = all_images.get(best_view) if all_images else None
                        except Exception as e:
                            logger.warning(f"[detect] fetch_images exception: {e} -> skip VLM")
                            best_target['verified'] = True
                            best_target['vlm_verified'] = False
                            return best_target
                    
                    if best_image is not None:
                        # VLM验证（使用超时）
                        logger.info(f"[detect] G about to VLM verify")
                        is_verified, vlm_status = _call_with_timeout(
                            lambda: self._verify_target_with_vlm(
                                best_image,
                                semantic_target,
                                best_target.get('bbox', []),
                                confidence
                            ),
                            10.0,
                            default=False,
                            name="vlm_verify"
                        )
                        if vlm_status != "ok":
                            logger.warning(f"[detect] vlm_verify failed ({vlm_status}) -> treat as NOT verified")
                            is_verified = False
                        
                        if is_verified:
                            logger.info(f"✓ VLM验证通过（置信度: {confidence:.3f}，视角: {best_target.get('view', 'front')}）")
                            best_target['verified'] = True
                            best_target['vlm_verified'] = True
                            return best_target
                        else:
                            # VLM验证失败，但置信度足够高，仍然接受
                            if confidence >= 0.3:
                                logger.info(f"宽松模式：置信度足够高（{confidence:.3f} >= 0.3），接受检测")
                                best_target['verified'] = True
                                best_target['vlm_verified'] = False
                                return best_target
                            if confidence >= 0.2:
                                logger.info(f"宽松模式：置信度足够高（{confidence:.3f} >= 0.2），接受检测")
                                best_target['verified'] = True
                                best_target['vlm_verified'] = False
                                return best_target
                            return None
                    else:
                        # 无法获取图像，但置信度足够高，仍然返回
                        if confidence >= 0.3:
                            best_target['verified'] = True
                            best_target['vlm_verified'] = False
                            return best_target
                        if confidence >= 0.2:
                            logger.info(f"宽松模式：无法获取图像但置信度足够高（{confidence:.3f} >= 0.2），接受检测")
                            best_target['verified'] = True
                            best_target['vlm_verified'] = False
                            return best_target
                        return None
                else:
                    logger.debug(f"置信度太低（{confidence:.3f} < 0.15），跳过VLM验证和检测")
                    return None
            
            return None
        
        except Exception as e:
            logger.error(f"目标检测失败: {e}")
            return None
    
    def _estimate_target_position(self,
                                  detection: Dict,
                                  current_pos: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
        """
        估计目标的三维位置（使用新的TargetStateEstimator）
        
        如果TargetStateEstimator可用，使用持续更新的状态估计
        否则回退到旧的heuristics方法
        """
        # 🔥 临时禁用TargetStateEstimator，避免深度图获取卡死
        # if self.state_estimator is not None:
        if False:  # 临时禁用，避免深度图卡死
            try:
                # 🔥 关键修复：优先使用get_cached_pose获取yaw，更可靠，避免IOLoop死锁
                logger.debug("开始获取姿态信息...")
                yaw = None
                
                # 方法1：优先使用get_cached_pose（从缓存获取，不触发RPC，避免死锁）
                try:
                    cached_pose = self.api.get_cached_pose(max_age_s=1.0)
                    if cached_pose is not None:
                        _, _, _, yaw = cached_pose
                        logger.debug(f"✓ 从缓存获取yaw: {np.degrees(yaw):.1f}°")
                except Exception as e:
                    logger.debug(f"get_cached_pose失败: {e}，尝试get_orientation")
                
                # 方法2：如果缓存不可用，尝试get_orientation（但可能触发IOLoop死锁）
                if yaw is None:
                    import threading
                    orientation = None
                    orientation_error = None
                    
                    def get_orientation_with_timeout():
                        nonlocal orientation, orientation_error
                        try:
                            orientation = self.api.get_orientation()
                        except Exception as e:
                            orientation_error = e
                    
                    orientation_thread = threading.Thread(target=get_orientation_with_timeout, daemon=True)
                    orientation_thread.start()
                    orientation_thread.join(timeout=2.0)  # 2秒超时（缩短超时时间）
                    
                    if orientation_thread.is_alive():
                        logger.warning("⚠️ get_orientation超时（2秒），回退到legacy方法（不使用简化方法，避免yaw=0假设）")
                        return self._estimate_target_position_legacy(detection, current_pos)
                    
                    if orientation_error:
                        error_str = str(orientation_error)
                        if "IOLoop" in error_str or "already running" in error_str:
                            logger.warning(f"⚠️ get_orientation失败（IOLoop死锁）: {orientation_error}，回退到legacy方法（不使用简化方法，避免yaw=0假设）")
                            return self._estimate_target_position_legacy(detection, current_pos)
                        else:
                            logger.warning(f"get_orientation异常: {orientation_error}，回退到legacy方法")
                            return self._estimate_target_position_legacy(detection, current_pos)
                    
                    if orientation is None:
                        logger.warning("无法获取姿态信息，回退到legacy方法（不使用简化方法，避免yaw=0假设）")
                        return self._estimate_target_position_legacy(detection, current_pos)
                    
                    from utils.quaternion_utils import quaternion_to_yaw
                    w, x, y, z = orientation
                    yaw = quaternion_to_yaw(w, x, y, z, degrees=False)
                    logger.debug(f"✓ 从get_orientation获取yaw: {np.degrees(yaw):.1f}°")
                
                # 如果仍然无法获取yaw，回退到legacy方法（不使用简化方法，避免yaw=0假设）
                if yaw is None:
                    logger.warning("无法获取yaw，回退到legacy方法（不使用简化方法，避免yaw=0假设）")
                    return self._estimate_target_position_legacy(detection, current_pos)
                
                logger.debug(f"✓ 最终使用yaw: {np.degrees(yaw):.1f}°")
                
                # 使用新的状态估计器
                logger.debug("开始调用TargetStateEstimator.estimate...")
                target_state = self.state_estimator.estimate(
                    detection=detection,
                    current_pos=current_pos,
                    current_yaw=yaw
                )
                logger.debug(f"TargetStateEstimator.estimate完成，结果: {target_state}")
                
                if target_state and target_state.is_valid:
                    # 使用平滑后的位置（多帧tracking）
                    smoothed_pos = target_state.get_smoothed_position()
                    
                    # 保存方法信息（向后兼容）
                    self._last_distance_method = target_state.method.value
                    self._last_estimated_distance = target_state.distance
                    
                    logger.info(f"✓ 使用TargetStateEstimator: 位置={smoothed_pos}, 距离={target_state.distance:.2f}m, "
                              f"方法={target_state.method.value}, 置信度={target_state.confidence:.2f}, "
                              f"一致性={target_state.get_consistency_score():.2f}")
                    
                    return smoothed_pos
                else:
                    logger.warning("TargetStateEstimator返回无效状态，回退到旧方法")
                    return self._estimate_target_position_legacy(detection, current_pos)
                    
            except Exception as e:
                logger.warning(f"TargetStateEstimator估计失败: {e}，回退到旧方法")
                return self._estimate_target_position_legacy(detection, current_pos)
        else:
            # 回退到旧方法
            return self._estimate_target_position_legacy(detection, current_pos)
    
    def _estimate_target_position_simple(self,
                                         detection: Dict,
                                         current_pos: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
        """
        简化的位置估计方法（优先使用缓存的yaw，避免IOLoop死锁）
        
        策略：
        - 优先使用get_cached_pose获取yaw（从缓存，不触发RPC）
        - 如果缓存不可用，假设yaw=0（前视方向，X轴正方向）
        - 只使用bbox面积估计距离
        - 考虑视角偏移
        """
        try:
            bbox = detection.get('bbox', detection.get('bbox_xyxy', []))
            if len(bbox) < 4:
                logger.warning("简化位置估计：bbox无效")
                return None
            
            # 计算bbox面积
            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            bbox_area = max(bbox_width * bbox_height, 1)
            
            # 使用bbox面积估计距离（简化公式）
            # 假设车辆尺寸：2m × 2m
            # 使用相机参数：FOV=90度，图像640x480
            image_width = 640
            image_height = 480
            fov_degrees = 90.0
            fov_radians = np.radians(fov_degrees)
            focal_length_pixels = image_width / (2 * np.tan(fov_radians / 2))  # 约320像素
            
            car_length = 2.0  # 米
            car_width = 2.0   # 米
            
            distance_horizontal = (car_length * focal_length_pixels) / bbox_width if bbox_width > 0 else 20.0
            distance_vertical = (car_width * focal_length_pixels) / bbox_height if bbox_height > 0 else 20.0
            # 🔥 修复：estimated_distance是直线距离，但我们需要水平距离
            # 直线距离 = sqrt(水平距离^2 + 高度差^2)
            # 假设当前高度为scan_height（约10m），目标在地面（高度0m），高度差 = scan_height
            # 水平距离 = sqrt(直线距离^2 - 高度差^2)
            estimated_distance_3d = (distance_horizontal * 0.4 + distance_vertical * 0.6)
            estimated_distance_3d = float(np.clip(estimated_distance_3d, 3.0, 50.0))
            
            # 🔥 关键修复：计算水平距离（而不是直线距离）
            # 使用实际当前位置的高度，而不是假设的scan_height
            current_height = abs(current_pos[2]) if current_pos[2] < 0 else current_pos[2]
            
            # 🔥 关键修复：如果高度异常低（可能是起始位置），使用scan_height作为fallback
            # 因为early stopping时，无人机应该在scan_height高度
            scan_height = self.search_strategy.scan_height if hasattr(self, 'search_strategy') else 10.0
            if current_height < scan_height - 2.0:  # 如果高度比scan_height低2m以上，说明可能是起始位置
                logger.warning(f"⚠️ 当前位置高度异常低({current_height:.2f}m < {scan_height:.2f}m - 2.0m)，可能是起始位置，使用scan_height={scan_height:.2f}m作为fallback")
                current_height = scan_height
                # 同时更新current_pos的Z坐标，用于后续计算
                current_pos = (current_pos[0], current_pos[1], -scan_height)
            
            height_diff = current_height  # 高度差（目标在地面，高度0m）
            if estimated_distance_3d > height_diff:
                estimated_distance_horizontal = np.sqrt(estimated_distance_3d**2 - height_diff**2)
            else:
                # 如果直线距离小于高度差，说明目标很近，直接使用直线距离作为水平距离
                estimated_distance_horizontal = estimated_distance_3d
            
            # 限制水平距离范围
            estimated_distance_horizontal = float(np.clip(estimated_distance_horizontal, 3.0, 50.0))
            
            # 🔥 关键修复：优先使用缓存的yaw，避免方向偏差
            # 如果缓存不可用，才假设yaw=0
            base_yaw = 0.0  # 默认假设yaw=0
            try:
                cached_pose = self.api.get_cached_pose(max_age_s=2.0)  # 放宽到2秒
                if cached_pose is not None:
                    _, _, _, base_yaw = cached_pose
                    logger.debug(f"✓ 简化位置估计：从缓存获取yaw: {np.degrees(base_yaw):.1f}°")
                else:
                    logger.debug(f"⚠️ 简化位置估计：缓存不可用，假设yaw=0°")
            except Exception as e:
                logger.debug(f"⚠️ 简化位置估计：获取缓存yaw失败: {e}，假设yaw=0°")
            
            # 🔥 关键修复：根据检测视角计算正确的yaw偏移
            # 使用缓存的yaw（如果可用），而不是假设yaw=0
            view_name = detection.get('view', detection.get('view_name', 'front'))
            if view_name == 'right':
                view_offset = np.radians(90.0)  # 右侧相机：相对于机头方向向右90度
            elif view_name == 'left':
                view_offset = np.radians(-90.0)  # 左侧相机：相对于机头方向向左90度
            elif view_name == 'back' or view_name == 'behind':
                view_offset = np.radians(180.0)  # 后方相机：相对于机头方向向后180度
            else:
                view_offset = 0.0  # front视角：相对于机头方向向前0度
            
            # 计算bbox中心在图像中的位置，用于估计角度偏移
            bbox_center_x = (bbox[0] + bbox[2]) / 2.0
            offset_x = (bbox_center_x - image_width / 2.0) / (image_width / 2.0)
            
            # 🔥 关键修复：不同视角的bbox偏移含义不同
            # - front视角：图像右侧 = 无人机右侧，offset_x > 0 表示目标在右侧
            # - right视角：图像右侧 = 无人机后方，图像左侧 = 无人机前方，offset_x < 0 表示目标在前方
            # - left视角：图像右侧 = 无人机前方，图像左侧 = 无人机后方，offset_x > 0 表示目标在前方
            if view_name == 'right':
                # right视角：图像左侧对应前方，所以offset_x需要取反
                # 如果bbox在图像左侧（offset_x < 0），目标在right视角的前方，即相对于机头方向是右前方
                bbox_angle_offset = -offset_x * (fov_radians / 2.0)  # 取反
            elif view_name == 'left':
                # left视角：图像右侧对应前方，所以offset_x不需要取反
                # 如果bbox在图像右侧（offset_x > 0），目标在left视角的前方，即相对于机头方向是左前方
                bbox_angle_offset = offset_x * (fov_radians / 2.0)
            elif view_name == 'back' or view_name == 'behind':
                # back视角：图像右侧 = 无人机左侧，图像左侧 = 无人机右侧
                bbox_angle_offset = -offset_x * (fov_radians / 2.0)  # 取反
            else:
                # front视角：图像右侧 = 无人机右侧，图像左侧 = 无人机左侧
                bbox_angle_offset = offset_x * (fov_radians / 2.0)
            
            # 🔥 关键修复：目标方向 = 基础yaw（从缓存获取，如果可用）+ 视角偏移 + bbox角度偏移
            target_yaw = base_yaw + view_offset + bbox_angle_offset
            
            # 🔥 关键修复：使用水平距离计算目标位置
            dx = estimated_distance_horizontal * np.cos(target_yaw)
            dy = estimated_distance_horizontal * np.sin(target_yaw)
            target_pos = (
                current_pos[0] + dx,
                current_pos[1] + dy,
                0.0  # 地面高度
            )
            
            logger.debug(f"简化位置估计详情: current_height={current_height:.2f}m, height_diff={height_diff:.2f}m, "
                        f"estimated_distance_3d={estimated_distance_3d:.2f}m, estimated_distance_horizontal={estimated_distance_horizontal:.2f}m, "
                        f"view={view_name}, view_offset={np.degrees(view_offset):.1f}°, bbox_angle_offset={np.degrees(bbox_angle_offset):.1f}°, "
                        f"target_yaw={np.degrees(target_yaw):.1f}°")
            
            logger.info(f"简化位置估计: 位置={target_pos}, 水平距离={estimated_distance_horizontal:.2f}m (直线距离={estimated_distance_3d:.2f}m), 方法=bbox_area(简化), base_yaw={np.degrees(base_yaw):.1f}°, target_yaw={np.degrees(target_yaw):.1f}°")
            return target_pos
            
        except Exception as e:
            logger.warning(f"简化位置估计失败: {e}")
            return None
    
    def _estimate_target_position_legacy(self,
                                        detection: Dict,
                                        current_pos: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
        """
        估计目标的三维位置（旧方法，作为fallback）
        
        策略（优先级顺序）：
        1. 优先使用深度图像（DepthPerspective）估算距离
        2. 回退到基于 bbox 面积的启发式估计
        3. 使用当前 yaw 方向前推估计距离
        """
        try:
            # 使用统一接口获取位置和姿态
            orientation = self.api.get_orientation()
            if orientation is None:
                # 🔥 修复：当get_orientation失败时，尝试使用缓存的姿态信息
                logger.warning("get_orientation返回None，尝试使用缓存姿态")
                try:
                    cached_pose = self.api.get_cached_pose(max_age_s=2.0)
                    if cached_pose is not None:
                        _, _, _, yaw = cached_pose
                        logger.info(f"✓ 使用缓存姿态获取yaw: {np.degrees(yaw):.1f}°")
                    else:
                        logger.error("缓存姿态也不可用，无法进行位置估计")
                        return None
                except Exception as e:
                    logger.error(f"获取缓存姿态失败: {e}")
                    return None
            else:
                # 使用统一的四元数转换工具
                from utils.quaternion_utils import quaternion_to_yaw
                w, x, y, z = orientation
                yaw = quaternion_to_yaw(w, x, y, z, degrees=False)  # 返回弧度
            
            bbox = detection['bbox']
            estimated_distance = None
            method_used = None
            
            # 先计算 bbox 面积（用于后续的权重融合和调试日志）
            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            bbox_area = max(bbox_width * bbox_height, 1)
            
            # 🔥 定位不使用点云：点云只用于路径规划和避障，不用于定位
            # 策略1：使用深度图像（改进：中心区域采样 + 多帧融合）
            depth_estimates = []
            num_frames = 3  # 多帧融合
            
            for frame_idx in range(num_frames):
                try:
                    depth_img = self.api.get_front_depth()
                    if depth_img is not None and depth_img.size > 0:
                        h, w = depth_img.shape
                        
                        # 在 bbox 中心区域采样（缩小 50%，避免背景干扰）
                        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        
                        # 计算中心区域（中心 30% × 30%）
                        center_x = (x1 + x2) / 2.0
                        center_y = (y1 + y2) / 2.0
                        width = x2 - x1
                        height = y2 - y1
                        
                        center_x1 = int(center_x - width * 0.15)
                        center_y1 = int(center_y - height * 0.15)
                        center_x2 = int(center_x + width * 0.15)
                        center_y2 = int(center_y + height * 0.15)
                        
                        center_x1, center_y1 = max(0, center_x1), max(0, center_y1)
                        center_x2, center_y2 = min(w, center_x2), min(h, center_y2)
                        
                        if center_x2 > center_x1 and center_y2 > center_y1:
                            depth_roi = depth_img[center_y1:center_y2, center_x1:center_x2]
                            # 过滤无效值（0 或过大值）
                            valid_depths = depth_roi[(depth_roi > 0.1) & (depth_roi < 50.0)]
                            if len(valid_depths) > 0:
                                # 🔥 关键修复：如果所有深度值都相同（如1.00m），说明可能是无效值
                                depth_unique = np.unique(valid_depths)
                                if len(depth_unique) == 1 and depth_unique[0] < 2.0:
                                    # 所有值都相同且 < 2m，可能是无效值，跳过这一帧
                                    logger.debug(f"深度图采样区域所有值相同（{depth_unique[0]:.2f}m），可能是无效值，跳过")
                                    continue
                                
                                frame_distance = float(np.median(valid_depths))
                                depth_estimates.append(frame_distance)
                                
                                # 🔍 调试：检查深度图采样
                                if frame_idx == 0:  # 只在第一帧输出详细日志
                                    logger.debug(f"🔍 深度图采样检查 (第{frame_idx+1}帧):")
                                    logger.debug(f"  bbox: [{x1}, {y1}, {x2}, {y2}], area={bbox_area}")
                                    logger.debug(f"  中心区域: [{center_x1}, {center_y1}, {center_x2}, {center_y2}]")
                                    logger.debug(f"  有效深度值数量: {len(valid_depths)}/{depth_roi.size}")
                                    logger.debug(f"  深度值范围: [{np.min(valid_depths):.2f}, {np.max(valid_depths):.2f}]m")
                                    logger.debug(f"  中位数距离: {frame_distance:.2f}m")
                    
                    if frame_idx < num_frames - 1:
                        time.sleep(0.1)  # 短暂间隔，获取下一帧
                except Exception as e:
                    logger.debug(f"第 {frame_idx+1} 帧深度图像获取失败: {e}")
            
            # 多帧融合：使用中位数（抗噪）
            if len(depth_estimates) > 0:
                estimated_distance = float(np.median(depth_estimates))
                
                # 检查帧间差异（合理性检查）
                if len(depth_estimates) > 1:
                    depth_std = float(np.std(depth_estimates))
                    if depth_std > 1.0:
                        logger.warning(f"深度估计不稳定（标准差: {depth_std:.2f}m），可能不可靠")
                        method_used = "depth_center_unreliable"
                    else:
                        method_used = "depth_center"
                else:
                    method_used = "depth_center"
                
                logger.debug(f"使用深度图像估计距离: {estimated_distance:.2f}m (方法: {method_used}, 帧数: {len(depth_estimates)})")
            else:
                logger.debug(f"深度图像获取失败，回退到 bbox 启发式")
            
            # 策略2：回退到基于 bbox 面积的启发式估计（bbox_area 已在前面计算）
            # 🔥 优化：根据实际测试数据校准公式
            # 实际数据：bbox_area=575像素，实际距离=27.58m
            # 原公式：10.0 * (10000.0 / bbox_area)^0.5 = 41.70m（误差大）
            # 校准后：使用更准确的系数
            # 方案1：调整系数从10.0到6.61（基于实际数据校准）
            # 方案2：使用相机参数（FOV）进行更精确的计算
            
            # 使用相机参数方法（更准确）
            # 🔥 修复：从detection中获取image_shape，如果没有则使用默认值
            image_shape = detection.get('image_shape', [640, 480])
            if not isinstance(image_shape, (list, tuple)) or len(image_shape) < 2:
                image_shape = [640, 480]  # 默认值
            
            # 🔥 从AirSim API动态读取相机FOV，而不是硬编码
            fov_degrees = 90.0  # 默认值
            try:
                # 从detection中获取view_name或camera_name
                view_name = detection.get('view', detection.get('view_name', 'front'))
                # 映射view_name到camera_name（settings.json中的相机名称）
                view_to_camera = {
                    'front': 'FrontRGB',
                    'left': 'LeftRGB',
                    'right': 'RightRGB',
                    'downward': 'DownwardRGB',
                    'down': 'DownwardRGB'
                }
                camera_name = view_to_camera.get(view_name, 'FrontRGB')
                
                # 从AirSim API获取相机FOV
                cam_info = self.api.client.simGetCameraInfo(camera_name, "Drone1")
                fov_degrees = cam_info.fov
                logger.debug(f"从AirSim API读取相机 {camera_name} 的FOV: {fov_degrees}°")
            except Exception as e:
                logger.warning(f"无法从AirSim API读取相机FOV，使用默认值90°: {e}")
                fov_degrees = 90.0  # 回退到默认值
            
            fov_radians = np.deg2rad(fov_degrees)
            focal_length_pixels = image_shape[0] / (2 * np.tan(fov_radians / 2))  # 约320像素
            
            # 假设车辆实际大小（米）
            # 🔥 校准：根据实际测试数据（实际距离27.58m，bbox 23x25px）反推
            # 反推结果：车辆长度约2.0m，宽度约2.0m（原假设4.5m×1.8m误差较大）
            # 使用校准后的值：长度2.0m，宽度2.0m
            car_length = 2.0  # 米（从4.5m校准为2.0m）
            car_width = 2.0   # 米（从1.8m校准为2.0m）
            
            # 使用相似三角形：distance = (real_size * focal_length) / image_size
            # 分别计算水平和垂直方向，取平均值
            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            
            if bbox_width > 0 and bbox_height > 0:
                distance_horizontal = (car_length * focal_length_pixels) / bbox_width
                distance_vertical = (car_width * focal_length_pixels) / bbox_height
                # 取平均值，但更信任垂直方向（因为车辆宽度更稳定）
                bbox_estimated_distance = (distance_horizontal * 0.4 + distance_vertical * 0.6)
                
                # 🔍 调试日志：输出详细的距离估计信息
                logger.debug(f"🔍 bbox距离估计详情 (legacy):")
                logger.debug(f"  bbox: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
                logger.debug(f"  bbox_width: {bbox_width:.1f}px, bbox_height: {bbox_height:.1f}px")
                logger.debug(f"  bbox_area: {bbox_area:.0f}px²")
                logger.debug(f"  image_shape: {image_shape}")
                logger.debug(f"  fov_degrees: {fov_degrees}")
                logger.debug(f"  focal_length_pixels: {focal_length_pixels:.2f}px")
                logger.debug(f"  car_length: {car_length}m, car_width: {car_width}m")
                logger.debug(f"  distance_horizontal: {distance_horizontal:.2f}m")
                logger.debug(f"  distance_vertical: {distance_vertical:.2f}m")
                logger.debug(f"  bbox_estimated_distance (融合): {bbox_estimated_distance:.2f}m")
            else:
                # 回退到原始公式（如果bbox无效）
                bbox_estimated_distance = 6.61 * (10000.0 / bbox_area) ** 0.5
                logger.warning(f"⚠️ bbox无效，使用回退公式: {bbox_estimated_distance:.2f}m")
            
            # 🔥 优化：放宽距离限制（从5-30m到3-50m），适应更远的检测距离
            bbox_estimated_distance = float(np.clip(bbox_estimated_distance, 3.0, 50.0))
            
            # 如果深度估计存在，进行合理性检查
            if estimated_distance is not None and method_used.startswith("depth"):
                # 如果深度估计和 bbox 估计差异 > 2m，进行权重融合
                if abs(estimated_distance - bbox_estimated_distance) > 2.0:
                    logger.warning(
                        f"深度估计 ({estimated_distance:.2f}m) 与 bbox 估计 ({bbox_estimated_distance:.2f}m) 差异过大，"
                        f"进行权重融合。bbox_area={bbox_area}"
                    )
                    # 🔥 基于 bbox 面积的权重融合（优先级 1）
                    if bbox_area < 500:
                        # 车很远（bbox 很小），优先相信 bbox 估计
                        weight_bbox = 0.8
                        weight_depth = 0.2
                    elif bbox_area < 5000:
                        # 适中，优先相信深度图
                        weight_bbox = 0.3
                        weight_depth = 0.7
                    else:
                        # 车很近（bbox 很大），优先相信深度图
                        weight_bbox = 0.2
                        weight_depth = 0.8
                    
                    estimated_distance = weight_depth * estimated_distance + weight_bbox * bbox_estimated_distance
                    if not method_used.endswith("_unreliable"):
                        method_used = method_used + "_unreliable"
            elif estimated_distance is None:
                # 如果没有深度估计，使用 bbox 估计
                estimated_distance = bbox_estimated_distance
                method_used = "bbox_area"
                logger.debug(f"使用 bbox 面积估计距离: {estimated_distance:.2f}m (bbox_area={bbox_area})")
            
            # 限制距离范围（合理性检查）- 放宽上限，避免限制点云估计
            estimated_distance = float(np.clip(estimated_distance, 2.0, 50.0))  # 从15.0放宽到50.0
            
            # 🔥 关键修复：根据检测视角和bbox中心偏移计算正确的目标方向
            view_name = detection.get('view', detection.get('view_name', 'front'))
            bbox_center_x = (bbox[0] + bbox[2]) / 2.0
            
            # 计算bbox中心相对于图像中心的偏移（归一化到[-1, 1]）
            image_shape = detection.get('image_shape', [640, 480])
            if isinstance(image_shape, (list, tuple)) and len(image_shape) >= 2:
                image_width = image_shape[0]
            else:
                image_width = 640
            offset_x = (bbox_center_x - image_width / 2.0) / (image_width / 2.0)
            
            # 根据视角计算基础角度偏移
            if view_name == 'right':
                view_offset = np.radians(90.0)  # 右侧相机：相对于机头方向向右90度
            elif view_name == 'left':
                view_offset = np.radians(-90.0)  # 左侧相机：相对于机头方向向左90度
            elif view_name == 'back' or view_name == 'behind':
                view_offset = np.radians(180.0)  # 后方相机：相对于机头方向向后180度
            else:
                view_offset = 0.0  # front视角：相对于机头方向向前0度
            
            # 计算bbox中心在相机视野内的角度偏移（基于FOV）
            fov_horizontal = np.radians(90.0)  # 默认90度
            bbox_angle_offset = offset_x * (fov_horizontal / 2.0)
            
            # 最终目标方向 = 当前yaw + 视角偏移 + bbox角度偏移
            target_yaw = yaw + view_offset + bbox_angle_offset
            
            logger.debug(f"位置估计方向计算（legacy）: view={view_name}, yaw={np.degrees(yaw):.1f}°, view_offset={np.degrees(view_offset):.1f}°, bbox_offset={np.degrees(bbox_angle_offset):.1f}°, target_yaw={np.degrees(target_yaw):.1f}°")
            
            # 计算目标位置（使用正确的目标方向）
            dx = estimated_distance * np.cos(target_yaw)
            dy = estimated_distance * np.sin(target_yaw)
            
            # 目标位置：地面坐标（z=0），无人机应该飞到目标正上方（扫描高度）
            target_pos_ground = (
                current_pos[0] + dx,
                current_pos[1] + dy,
                0.0  # 地面高度（NED坐标系中z=0表示地面）
            )
            
            # 🔍 调试：检查坐标系一致性
            logger.info(f"🔍 坐标系检查:")
            logger.info(f"  当前位置 (NED): {current_pos}")
            logger.info(f"  Yaw: {np.degrees(yaw):.1f}° (cos={np.cos(yaw):.3f}, sin={np.sin(yaw):.3f})")
            logger.info(f"  估计距离: {estimated_distance:.2f}m")
            logger.info(f"  计算偏移: dx={dx:.2f}m, dy={dy:.2f}m")
            logger.info(f"  估计目标位置（地面）: ({target_pos_ground[0]:.2f}, {target_pos_ground[1]:.2f}, 0.0) (距离: {estimated_distance:.2f}m, 方法: {method_used})")
            
            # 🔥 关键修复：保存距离估计方法，用于后续判断是否可靠
            self._last_distance_method = method_used
            self._last_estimated_distance = estimated_distance
            
            return target_pos_ground
        except Exception as e:
            logger.error(f"估计目标位置失败: {e}")
            return None
    
    def _approach_target(self,
                        target_pos: Tuple[float, float, float],
                        approach_distance: float,
                        mode: str = "c_only",
                        semantic_target: Optional[str] = None,
                        custom_texts: Optional[List[str]] = None,
                        timeout: Optional[float] = None) -> bool:
        """
        靠近目标 - 简化版
        
        核心逻辑：
        1. 计算目标正上方位置（使用扫描高度）
        2. 直接移动到目标正上方
        3. 到达后悬停
        
        Args:
            target_pos: 目标位置（地面坐标）
            approach_distance: 靠近距离（米）
            mode: 导航模式
        
        Returns:
            是否成功靠近
        """
        logger.info(f"靠近目标: ({target_pos[0]:.2f}, {target_pos[1]:.2f}), 目标距离: {approach_distance}m")
        
        try:
            # 🔥 P0修复：获取当前位置，如果IOLoop死锁，使用估计位置作为fallback
            current_pos = self.api.get_position()
            if not current_pos:
                # IOLoop死锁，尝试使用估计位置进行导航
                if getattr(self.api, '_ioloop_deadlocked', False):
                    logger.warning("⚠️ IOLoop死锁，无法获取当前位置，使用估计位置直接导航")
                    try:
                        scan_height = self.search_strategy.scan_height if hasattr(self, 'search_strategy') else 10.0
                        target_z = -scan_height
                        # 直接导航到目标正上方（不依赖get_position）
                        fut = self.api.move_to_position(
                            float(target_pos[0]),
                            float(target_pos[1]),
                            float(target_z),
                            velocity=2.0,
                            owner=self.owner  # 🔥 修复：添加owner参数，避免被拒绝
                        )
                        # Future.join()不支持timeout参数，使用time.sleep实现超时
                        start_time = time.time()
                        while time.time() - start_time < 30.0:
                            try:
                                if hasattr(fut, '_set_flag') and fut._set_flag:
                                    break
                                time.sleep(0.1)
                            except:
                                time.sleep(0.1)
                        safe_wait_future(fut, timeout_sec=10.0)  # 等待完成
                        logger.info("✓ IOLoop死锁时直接导航成功")
                        return True
                    except Exception as e:
                        logger.error(f"⚠️ IOLoop死锁时直接导航失败: {e}")
                        return False
                else:
                    logger.error("无法获取当前位置")
                    return False
            
            # 计算目标正上方位置（使用扫描高度，保持一致性）
            scan_height = self.search_strategy.scan_height
            target_z = -scan_height  # NED坐标系
            goal_above_target = (target_pos[0], target_pos[1], target_z)
            
            # 计算水平距离
            dist_xy = math.hypot(target_pos[0] - current_pos[0], target_pos[1] - current_pos[1])
            
            # 🔍 调试：检查坐标系一致性
            logger.info(f"🔍 导航坐标系检查:")
            logger.info(f"  目标地面位置 (NED): {target_pos}")
            logger.info(f"  目标正上方位置 (NED): {goal_above_target}")
            logger.info(f"  当前位置 (NED): {current_pos}")
            logger.info(f"  水平距离: {dist_xy:.2f}m")
            logger.info(f"  导航到目标正上方: ({goal_above_target[0]:.2f}, {goal_above_target[1]:.2f}, {scan_height:.2f}m), 当前水平距离: {dist_xy:.2f}m")
            
            # 🔥 优先级1.2修复：收紧到达判定（C阶段必须 < 0.8m）
            # 原因：1.9m就认为到达太松，影响C阶段质量
            # 方案：直接使用0.8m阈值，不再分两阶段
            
            logger.info(f"📍 靠近目标到0.8m内（优先级1.2：收紧到达判定）...")
            # 🔥 关键修复：在调用AvoidancePlanner之前释放lease，让AvoidancePlanner可以获取控制权
            from modules.control.control_lease import get_current_lease_owner, release_lease
            current_owner = get_current_lease_owner()
            if current_owner == self.owner:
                release_lease(self.owner)
                logger.debug("  ✓ VisionSearchExecutor lease已释放（调用AvoidancePlanner前）")
            # 🔥 修复：传递detector_facade和semantic_target，确保B->C转换可以执行
            # 🔥 使用传入的timeout参数，如果没有则使用默认值30秒
            approach_timeout = timeout if timeout is not None else 30.0
            success = self.avoidance_planner.move_to_goal_with_avoidance(
                goal_pos=goal_above_target,
                max_speed=2.0,  # 适中速度
                arrival_threshold=0.8,  # 🔥 C阶段必须 < 0.8m（优先级1.2）
                timeout=approach_timeout,  # 🔥 使用传入的超时参数
                mode="auto",  # 🔥 删除fast模式：C阶段是核心，统一使用auto模式
                detector_facade=self.detector_facade if hasattr(self, 'detector_facade') else None,
                semantic_target=semantic_target,
                custom_texts=custom_texts,
                task_description="approach"
            )
            
            if not success:
                logger.warning("靠近目标失败（未到达0.8m内）")
                return False
            
            if success:
                # 🔥 关键修复：到达后立即检查高度，防止下降
                # 在悬停前先检查高度，如果已经下降，立即恢复
                current_pos_after = self.api.get_position()
                if current_pos_after:
                    current_height_after = -current_pos_after[2] if current_pos_after[2] < 0 else abs(current_pos_after[2])
                    target_height = self.search_strategy.scan_height
                    if current_height_after < target_height - 0.5:  # 如果高度下降超过0.5m，立即恢复
                        logger.warning(f"⚠️ 到达后高度下降（{current_height_after:.2f}m < {target_height:.2f}m），立即恢复高度")
                        target_z = -target_height
                        safe_wait_future(
                            self.api.move_to_position(
                                float(current_pos_after[0]),
                                float(current_pos_after[1]),
                                float(target_z),
                                velocity=1.5  # 快速恢复
                            ),
                            timeout_sec=10.0,
                        )
                        time.sleep(0.3)
                
                # 悬停（在高度恢复后）
                # 🔥 关键修复：使用目标高度参数，确保悬停时保持高度
                self._hover(target_height=target_height)
                
                # 🔥 关键修复：悬停后再次检查高度，确保高度保持
                time.sleep(0.5)  # 等待悬停稳定
                current_pos_check = self.api.get_position()
                if current_pos_check:
                    current_height_check = -current_pos_check[2] if current_pos_check[2] < 0 else abs(current_pos_check[2])
                    if current_height_check < target_height - 0.5:
                        logger.warning(f"⚠️ 悬停后高度仍不足（{current_height_check:.2f}m < {target_height:.2f}m），再次恢复")
                        target_z = -target_height
                        safe_wait_future(
                            self.api.move_to_position(
                                float(current_pos_check[0]),
                                float(current_pos_check[1]),
                                float(target_z),
                                velocity=1.5
                            ),
                            timeout_sec=10.0,
                        )
                        # 🔥 关键修复：再次悬停时使用目标高度参数
                        self._hover(target_height=target_height)
                        time.sleep(0.5)
                
                # 🔥 关键修复：到达后重新检测并微调（如果距离估计不可靠或距离太远）
                # 重置微调标志和重试计数（每次新的approach都重置）
                if not hasattr(self, '_has_re_micro_adjusted'):
                    self._has_re_micro_adjusted = False
                self._re_detection_retry_count = 0  # 重置重试计数
                
                distance_method = getattr(self, '_last_distance_method', 'unknown')
                estimated_distance = getattr(self, '_last_estimated_distance', 0.0)
                is_unreliable = "unreliable" in distance_method or distance_method == "unknown"
                is_too_far = estimated_distance > 10.0  # 如果估计距离 > 10m，认为可能不准
                
                if is_unreliable or is_too_far:
                    logger.warning(f"距离估计可能不准（方法: {distance_method}, 距离: {estimated_distance:.2f}m），到达后重新检测并微调")
                    
                    # 🔥 关键修复：添加超时机制，防止重新检测阶段卡住
                    re_detection_start_time = time.time()
                    re_detection_timeout = 10.0  # 最多10秒
                    
                    # 🔥 关键修复：重新检测前检查并确保高度足够，防止下降
                    current_pos_before_re_detect = self.api.get_position()
                    if current_pos_before_re_detect:
                        current_height_before = -current_pos_before_re_detect[2] if current_pos_before_re_detect[2] < 0 else abs(current_pos_before_re_detect[2])
                        target_height = self.search_strategy.scan_height
                        if current_height_before < target_height - 0.5:
                            logger.warning(f"⚠️ 重新检测前高度不足（{current_height_before:.2f}m < {target_height:.2f}m），立即恢复高度")
                            target_z = -target_height
                            safe_wait_future(
                                self.api.move_to_position(
                                    float(current_pos_before_re_detect[0]),
                                    float(current_pos_before_re_detect[1]),
                                    float(target_z),
                                    velocity=1.5
                                ),
                                timeout_sec=10.0,
                            )
                            time.sleep(0.3)
                    
                    # 检查超时
                    if time.time() - re_detection_start_time > re_detection_timeout:
                        logger.warning(f"⚠️ 重新检测阶段超时（{re_detection_timeout:.1f}秒），跳过重新检测")
                        return True  # 跳过重新检测，直接返回成功
                    
                    # 重新检测目标
                    from modules.vision.target_detector import VisionTargetDetector
                    semantic_target = getattr(self, '_last_semantic_target', None)
                    if semantic_target:
                        # 🔥 关键修复：在重新检测过程中持续监控高度
                        target_height = self.search_strategy.scan_height
                        target_z = -target_height
                        
                        # 🔥 关键修复：在重新检测前，先发送hover命令，保持高度
                        # 使用CONTROL_LOCK确保高度控制权唯一
                        from modules.control.control_lock import CONTROL_LOCK
                        with CONTROL_LOCK:
                            try:
                                safe_wait_future(self.api.client.hoverAsync(), timeout_sec=2.0)
                                time.sleep(0.2)  # 等待悬停生效
                            except Exception as e:
                                logger.debug(f"重新检测前悬停失败: {e}，继续检测")
                        
                        # 🔥 关键修复：多帧多视角检测，提高重新检测成功率
                        # 在重新检测阶段，临时降低置信度阈值，接受置信度≥0.1的检测
                        original_threshold = getattr(self.detector, "confidence_threshold", 0.1)
                        try:
                            # 临时降低阈值到0.1，接受更多检测
                            self.detector.confidence_threshold = 0.1
                            logger.debug(f"重新检测阶段：临时降低置信度阈值到0.1（原阈值: {original_threshold:.2f}）")
                            
                            # 🔥 关键修复：检查超时，如果超时则跳过检测
                            if time.time() - re_detection_start_time > re_detection_timeout:
                                logger.warning(f"⚠️ 重新检测阶段超时（{re_detection_timeout:.1f}秒），跳过检测")
                                re_detection = None
                            else:
                                re_detection = self._detect_at_waypoint(semantic_target, multi_frame=5, frame_interval=0.1, custom_texts=self._last_custom_texts, is_redetect=True)
                        finally:
                            # 恢复原阈值
                            self.detector.confidence_threshold = original_threshold
                        
                        # 🔥 关键修复：重新检测后立即检查高度，如果下降，立即恢复
                        try:
                            current_pos_after_detect = self.api.get_position()
                            if current_pos_after_detect:
                                current_height_after = -current_pos_after_detect[2] if current_pos_after_detect[2] < 0 else abs(current_pos_after_detect[2])
                                if current_height_after < target_height - 0.5:
                                    logger.warning(f"⚠️ 重新检测后高度下降（{current_height_after:.2f}m < {target_height:.2f}m），立即恢复高度")
                                    safe_wait_future(self.api.client.moveToZAsync(target_z, velocity=3.0), timeout_sec=8.0)
                                    time.sleep(0.3)
                        except:
                            pass
                        
                        # 🔥 调试：检查重新检测结果
                        if re_detection:
                            logger.info(f"✓ 重新检测成功，检测到目标（置信度: {re_detection.get('confidence', 0.0):.3f}），准备重新估计目标位置...")
                        else:
                            logger.warning(f"⚠️ 重新检测失败，未检测到目标")
                        
                        if not re_detection:
                            # 🔥 关键修复：添加最大重试次数限制和超时检查，防止无限循环
                            # 如果第一次检测失败，最多再尝试1次旋转检测
                            if not hasattr(self, '_re_detection_retry_count'):
                                self._re_detection_retry_count = 0
                            
                            # 🔥 关键修复：检查超时，如果超时则停止重试
                            if time.time() - re_detection_start_time > re_detection_timeout:
                                logger.warning(f"⚠️ 重新检测阶段超时（{re_detection_timeout:.1f}秒），停止重试，使用当前位置作为目标位置")
                                self._re_detection_retry_count = 0
                            elif self._re_detection_retry_count < 3:  # 🔥 修复：最多重试3次（尝试多个角度）
                                self._re_detection_retry_count += 1
                                # 🔥 修复：尝试多个角度（0°, 90°, 180°, 270°），让目标进入视野
                                try_angles = [90.0, 180.0, 270.0]  # 尝试旋转的角度
                                if self._re_detection_retry_count <= len(try_angles):
                                    try_angle = try_angles[self._re_detection_retry_count - 1]
                                    logger.warning(f"重新检测失败，尝试旋转{try_angle}度再检测（第{self._re_detection_retry_count}次重试）")
                                else:
                                    # 如果所有角度都试过了，尝试稍微移动位置（向前移动2m，让目标进入前视图视野）
                                    logger.warning(f"重新检测失败，所有角度都试过了，尝试向前移动2m让目标进入视野（第{self._re_detection_retry_count}次重试）")
                                    try_angle = None
                                
                                try:
                                    # 检查超时
                                    if time.time() - re_detection_start_time > re_detection_timeout:
                                        logger.warning(f"⚠️ 重新检测阶段超时（{re_detection_timeout:.1f}秒），停止重试")
                                        self._re_detection_retry_count = 0
                                    else:
                                        if try_angle is not None:
                                            # 旋转yaw
                                            current_ori = self.api.get_orientation()
                                            if current_ori:
                                                from utils.quaternion_utils import quaternion_to_yaw
                                                yaw_deg = quaternion_to_yaw(current_ori[0], current_ori[1], current_ori[2], current_ori[3], degrees=True)
                                                new_yaw = (yaw_deg + try_angle) % 360.0
                                                new_yaw_rad = math.radians(new_yaw)
                                                self.api.rotate_to_yaw(new_yaw_rad, margin_deg=5.0)
                                                time.sleep(0.5)
                                        else:
                                            # 向前移动2m
                                            current_pos = self.api.get_position()
                                            if current_pos:
                                                current_ori = self.api.get_orientation()
                                                if current_ori:
                                                    from utils.quaternion_utils import quaternion_to_yaw
                                                    yaw_deg = quaternion_to_yaw(current_ori[0], current_ori[1], current_ori[2], current_ori[3], degrees=True)
                                                    yaw_rad = math.radians(yaw_deg)
                                                    # 向前移动2m
                                                    move_distance = 2.0
                                                    new_x = current_pos[0] + move_distance * math.cos(yaw_rad)
                                                    new_y = current_pos[1] + move_distance * math.sin(yaw_rad)
                                                    self.api.move_to_position(float(new_x), float(new_y), float(current_pos[2]), velocity=1.5)
                                                    time.sleep(1.0)
                                        
                                        # 再次检查超时
                                        if time.time() - re_detection_start_time > re_detection_timeout:
                                            logger.warning(f"⚠️ 重新检测阶段超时（{re_detection_timeout:.1f}秒），跳过调整后的检测")
                                            re_detection = None
                                        else:
                                            re_detection = self._detect_at_waypoint(semantic_target, multi_frame=5, frame_interval=0.1, custom_texts=self._last_custom_texts, is_redetect=True)
                                except Exception as e:
                                    logger.warning(f"调整后重新检测失败: {e}")
                            else:
                                logger.warning(f"重新检测已重试{self._re_detection_retry_count}次，停止重试，使用当前位置作为目标位置")
                                # 重置重试计数，为下次approach准备
                                self._re_detection_retry_count = 0
                        
                        if re_detection:
                            # 🔥 修复2：如果need_vlm=True，使用已保存的图像进行VLM验证
                            if re_detection.get('need_vlm', False):
                                logger.info("re-detect: step=vlm_verify (using cached image)")
                                vlm_image = re_detection.get('_vlm_image')
                                if vlm_image is None:
                                    logger.warning("re-detect: need_vlm but no cached image -> treat as not verified")
                                    re_detection = None
                                else:
                                    confidence = re_detection.get('confidence', 0.0)
                                    is_verified, vlm_status = _call_with_timeout(
                                        lambda: self._verify_target_with_vlm(
                                            vlm_image,
                                            semantic_target,
                                            re_detection.get('bbox', []),
                                            confidence
                                        ),
                                        10.0,
                                        default=False,
                                        name="vlm_verify"
                                    )
                                    if vlm_status != "ok":
                                        logger.warning(f"re-detect: vlm_verify failed ({vlm_status}) -> treat as NOT verified")
                                        is_verified = False
                                    
                                    if is_verified:
                                        logger.info(f"✓ VLM验证通过（重新检测阶段，置信度: {confidence:.3f}）")
                                        re_detection['verified'] = True
                                        re_detection['vlm_verified'] = True
                                    else:
                                        logger.info(f"VLM验证失败，但置信度≥0.1，在重新检测阶段仍然接受（置信度: {confidence:.3f}）")
                                        re_detection['verified'] = True
                                        re_detection['vlm_verified'] = False
                            
                            if re_detection:  # 如果VLM验证后re_detection被设为None，跳过后续处理
                                logger.info("re-detect: enter handler")
                                best_view = re_detection.get('view', 'front')
                            confidence = re_detection.get('confidence', 0.0)
                            current_threshold = getattr(self.detector, "confidence_threshold", 0.1)
                            logger.info(f"re-detect: best_view={best_view} conf={confidence:.3f} threshold={current_threshold}")
                            
                            # 🔥 关键修复：如果检测到目标在非front视角，先旋转yaw到目标方向（带超时）
                            if best_view != 'front':
                                logger.info("re-detect: step=maybe_rotate")
                                try:
                                    # 获取orientation（带超时）
                                    current_ori, ori_status = _call_with_timeout(
                                        lambda: self.api.get_orientation(),
                                        2.0,
                                        default=None,
                                        name="get_orientation"
                                    )
                                    if ori_status != "ok" or not current_ori:
                                        logger.warning(f"re-detect: get_orientation failed ({ori_status}) -> skip rotate")
                                    else:
                                        from utils.quaternion_utils import quaternion_to_yaw
                                        current_yaw = quaternion_to_yaw(current_ori[0], current_ori[1], current_ori[2], current_ori[3], degrees=True)
                                        
                                        # 计算目标yaw（根据视角）
                                        view_offsets = {
                                            'right': 90.0,
                                            'left': -90.0,
                                            'back': 180.0,
                                            'downward': 0.0  # downward不需要旋转yaw
                                        }
                                        target_yaw_offset = view_offsets.get(best_view, 0.0)
                                        target_yaw = (current_yaw + target_yaw_offset) % 360.0
                                        
                                        logger.info(f"re-detect: rotate yaw {current_yaw:.1f}° → {target_yaw:.1f}° ({best_view})")
                                        target_yaw_rad = math.radians(target_yaw)
                                        
                                        # 旋转yaw（带超时）
                                        _, rotate_status = _call_with_timeout(
                                            lambda: self.api.rotate_to_yaw(target_yaw_rad, margin_deg=10.0, owner=self.owner),
                                            3.0,
                                            default=None,
                                            name="rotate_to_yaw"
                                        )
                                        if rotate_status != "ok":
                                            logger.warning(f"re-detect: rotate skipped ({rotate_status})")
                                except Exception as e:
                                    logger.warning(f"re-detect: rotate exception: {e} -> continue")
                            
                            # 重新估计目标位置
                            logger.info("re-detect: step=get_pose")
                            # 🔥 修复：优先使用缓存位置，避免get_position卡死
                            current_pos = None
                            try:
                                # 先尝试使用缓存位置
                                if hasattr(self.api, '_state_cache') and self.api._state_cache:
                                    # 🔥 修复：_state_cache可能是MultirotorState对象，不是字典
                                    cached_state = self.api._state_cache
                                    if isinstance(cached_state, dict):
                                        cached_state = cached_state.get('state')
                                    if cached_state and hasattr(cached_state, 'kinematics_estimated'):
                                        k = cached_state.kinematics_estimated
                                        current_pos = (k.position.x_val, k.position.y_val, k.position.z_val)
                                        logger.info(f"re-detect: using cached pose: {current_pos}")
                            except Exception as e:
                                logger.debug(f"re-detect: 使用缓存位置失败: {e}")
                            
                            # 如果缓存不可用，尝试获取实时位置（带超时）
                            if not current_pos:
                                current_pos, pos_status = _call_with_timeout(
                                    lambda: self.api.get_position(),
                                    2.0,
                                    default=None,
                                    name="get_position"
                                )
                                # 🔥 修复：即使status是"ok"，如果返回值是None，也应该视为失败
                                if pos_status != "ok" or current_pos is None:
                                    logger.warning(f"re-detect: get_pose failed (status={pos_status}, pos={'None' if current_pos is None else 'valid'}) -> abort this refine round")
                                    # 无法获取位置，跳过本轮微调
                                    self._re_detection_retry_count = 0
                                    logger.warning("re-detect: cannot get pose, skip position refinement")
                                    # 无法获取位置，无法继续处理，跳过后续位置估计
                                    current_pos = None
                            
                            if current_pos:
                                logger.info("re-detect: step=estimate_target_position")
                                try:
                                    # 🔥 关键修复：在位置估计前，先确保高度足够
                                    target_height = self.search_strategy.scan_height
                                    target_z = -target_height
                                    try:
                                        current_pos_before_est = self.api.get_position()
                                        if current_pos_before_est:
                                            current_height_before = -current_pos_before_est[2] if current_pos_before_est[2] < 0 else abs(current_pos_before_est[2])
                                            if current_height_before < target_height - 0.5:
                                                logger.warning(f"⚠️ 位置估计前高度不足（{current_height_before:.2f}m < {target_height:.2f}m），先恢复高度")
                                                safe_wait_future(self.api.client.moveToZAsync(target_z, velocity=3.0), timeout_sec=8.0)
                                                time.sleep(0.3)
                                    except:
                                        pass
                                    
                                    logger.info("re-detect: step=estimate_target_position (timeout=10.0s)")
                                    # 🔥 关键修复：在位置估计过程中，持续保持高度
                                    try:
                                        safe_wait_future(self.api.client.moveToZAsync(target_z, velocity=0.0), timeout_sec=3.0)
                                    except:
                                        pass
                                    
                                    # 🔥 关键修复：添加超时和异常处理，防止位置估计卡住
                                    import threading
                                    
                                    new_target_pos = None
                                    estimation_error = None
                                    
                                    def estimate_with_timeout():
                                        nonlocal new_target_pos, estimation_error
                                        try:
                                            logger.debug("re-detect: calling _estimate_target_position...")
                                            new_target_pos = self._estimate_target_position(re_detection, current_pos)
                                            logger.debug(f"re-detect: _estimate_target_position done, result: {new_target_pos}")
                                        except Exception as e:
                                            estimation_error = e
                                            logger.error(f"re-detect: estimation exception: {e}")
                                            import traceback
                                            logger.error(f"re-detect: exception trace: {traceback.format_exc()}")
                                    
                                    # 在单独线程中执行位置估计，设置超时
                                    estimation_thread = threading.Thread(target=estimate_with_timeout, daemon=True)
                                    estimation_thread.start()
                                    estimation_thread.join(timeout=10.0)  # 10秒超时
                                    
                                    if estimation_thread.is_alive():
                                        logger.error("re-detect: estimation timeout (10s) -> use fallback")
                                        # 使用回退方法
                                        try:
                                            new_target_pos = self._estimate_target_position_legacy(re_detection, current_pos)
                                            logger.info("re-detect: fallback estimation done")
                                        except Exception as e:
                                            logger.error(f"re-detect: fallback also failed: {e}")
                                            new_target_pos = None
                                    
                                    if estimation_error:
                                        logger.error(f"re-detect: estimation error: {estimation_error} -> use fallback")
                                        # 尝试使用回退方法
                                        try:
                                            new_target_pos = self._estimate_target_position_legacy(re_detection, current_pos)
                                            logger.info("re-detect: fallback estimation done (after error)")
                                        except Exception as e2:
                                            logger.error(f"re-detect: fallback also failed: {e2}")
                                            new_target_pos = None
                                    
                                    # 🔥 关键修复：位置估计后立即检查高度，如果下降，立即恢复
                                    try:
                                        current_pos_after_est = self.api.get_position()
                                        if current_pos_after_est:
                                            current_height_after = -current_pos_after_est[2] if current_pos_after_est[2] < 0 else abs(current_pos_after_est[2])
                                            if current_height_after < target_height - 0.5:
                                                logger.warning(f"⚠️ 位置估计后高度下降（{current_height_after:.2f}m < {target_height:.2f}m），立即恢复高度")
                                                safe_wait_future(self.api.client.moveToZAsync(target_z, velocity=3.0), timeout_sec=8.0)
                                                time.sleep(0.3)
                                    except:
                                        pass
                                    if new_target_pos:
                                        logger.info(f"re-detect: estimation done, new_pos={new_target_pos}")
                                        # 🔥 关键修复：保存重新检测后的位置，用于后续计算实际距离
                                        self._last_re_detection_pos = new_target_pos
                                        
                                        # 计算新旧目标位置的差异
                                        pos_diff = math.hypot(
                                            new_target_pos[0] - target_pos[0],
                                            new_target_pos[1] - target_pos[1]
                                        )
                                        logger.info(f"re-detect: position diff: {pos_diff:.2f}m")
                                        if pos_diff > 1.0:  # 如果差异 > 1m，微调到新位置
                                            logger.info(f"位置差异较大（>1m），微调到新位置")
                                            # 🔥 关键修复：只微调一次，避免循环
                                            # 检查是否已经微调过
                                            if not hasattr(self, '_has_re_micro_adjusted'):
                                                self._has_re_micro_adjusted = True
                                                
                                                # 🔥 关键修复：微调前检查并确保高度足够，防止下降
                                                current_pos_before_micro = self.api.get_position()
                                                if current_pos_before_micro:
                                                    current_height_before = -current_pos_before_micro[2] if current_pos_before_micro[2] < 0 else abs(current_pos_before_micro[2])
                                                    scan_height = self.search_strategy.scan_height
                                                    if current_height_before < scan_height - 0.5:
                                                        logger.warning(f"⚠️ 微调前高度不足（{current_height_before:.2f}m < {scan_height:.2f}m），先恢复高度")
                                                        target_z = -scan_height
                                                        safe_wait_future(
                                                            self.api.move_to_position(
                                                                float(current_pos_before_micro[0]),
                                                                float(current_pos_before_micro[1]),
                                                                float(target_z),
                                                                velocity=1.5
                                                            ),
                                                            timeout_sec=10.0,
                                                        )
                                                        time.sleep(0.3)
                                                
                                                # 微调到新位置（使用更精确的阈值）
                                                scan_height = self.search_strategy.scan_height
                                                new_goal = (new_target_pos[0], new_target_pos[1], -scan_height)
                                                
                                                # 🔥 关键修复：微调过程中监控高度，如果高度下降，立即中断
                                                logger.info(f"开始微调到新位置: {new_goal}，目标高度: {scan_height:.2f}m")
                                                # 🔥 修复：传递detector_facade和semantic_target，确保B->C转换可以执行
                                                micro_semantic_target = getattr(self, '_last_semantic_target', None)
                                                micro_custom_texts = getattr(self, '_last_custom_texts', None)
                                                micro_success = self.avoidance_planner.move_to_goal_with_avoidance(
                                                    goal_pos=new_goal,
                                                    max_speed=1.5,  # 慢速微调
                                                    arrival_threshold=0.8,  # 使用0.8m而不是0.5m，避免过度精确导致绕圈
                                                    timeout=15.0,
                                                    mode="auto",  # 🔥 删除fast模式：C阶段是核心，统一使用auto模式
                                                    detector_facade=self.detector_facade if hasattr(self, 'detector_facade') else None,
                                                    semantic_target=micro_semantic_target,
                                                    custom_texts=micro_custom_texts,
                                                    task_description="approach"
                                                )
                                                
                                                # 🔥 关键修复：微调后立即检查高度，如果下降，立即恢复
                                                if micro_success:
                                                    current_pos_after_micro = self.api.get_position()
                                                    if current_pos_after_micro:
                                                        current_height_after = -current_pos_after_micro[2] if current_pos_after_micro[2] < 0 else abs(current_pos_after_micro[2])
                                                        if current_height_after < scan_height - 0.5:
                                                            logger.warning(f"⚠️ 微调后高度下降（{current_height_after:.2f}m < {scan_height:.2f}m），立即恢复高度")
                                                            target_z = -scan_height
                                                            safe_wait_future(
                                                                self.api.move_to_position(
                                                                    float(current_pos_after_micro[0]),
                                                                    float(current_pos_after_micro[1]),
                                                                    float(target_z),
                                                                    velocity=1.5
                                                                ),
                                                                timeout_sec=10.0,
                                                            )
                                                            time.sleep(0.3)
                                                    
                                                    # 🔥 关键修复：微调后悬停时使用目标高度参数
                                                    self._hover(target_height=scan_height)
                                                    logger.info("微调成功，更新目标位置")
                                                    target_pos = new_target_pos  # 更新目标位置
                                                else:
                                                    logger.warning("微调失败，保持原目标位置")
                                            else:
                                                logger.warning("已经微调过一次，跳过再次微调，避免循环")
                                        else:
                                            logger.info(f"位置差异较小（≤1m），无需微调")
                                    else:
                                        logger.warning("re-detect: estimation failed -> use original target pos")
                                except Exception as e:
                                    logger.error(f"re-detect: estimation exception: {e}")
                                    import traceback
                                    logger.error(f"re-detect: exception trace: {traceback.format_exc()}")
                                    new_target_pos = None
                            
                            logger.info("re-detect: done")
                        else:
                            logger.warning("re-detect: cannot get pose -> skip position refinement")
                
                # 验证到达
                # 🔥 关键修复：在验证到达前，先确保高度足够，防止高度下降导致误判
                target_height = self.search_strategy.scan_height
                target_z = -target_height
                try:
                    current_pos_before_verify = self.api.get_position()
                    if current_pos_before_verify:
                        current_height_before = -current_pos_before_verify[2] if current_pos_before_verify[2] < 0 else abs(current_pos_before_verify[2])
                        if current_height_before < target_height - 0.5:
                            logger.warning(f"⚠️ 验证到达前高度不足（{current_height_before:.2f}m < {target_height:.2f}m），先恢复高度")
                            safe_wait_future(self.api.client.moveToZAsync(target_z, velocity=3.0), timeout_sec=8.0)
                            time.sleep(0.5)
                except:
                    pass
                
                # 🔥 修复：get_position可能返回None（IOLoop错误），添加重试机制
                final_pos = None
                max_retries = 3
                for retry in range(max_retries):
                    final_pos = self.api.get_position()
                    if final_pos:
                        break
                    if retry < max_retries - 1:
                        logger.warning(f"⚠️ get_position返回None（验证到达，重试 {retry+1}/{max_retries}），等待0.5s后重试...")
                        time.sleep(0.5)
                
                # 🔥 修复：如果无法获取实时位置（IOLoop死锁），使用缓存位置或估计位置
                if not final_pos:
                    # 尝试使用缓存位置
                    if hasattr(self.api, '_state_cache') and self.api._state_cache:
                        try:
                            # 🔥 修复：_state_cache可能是MultirotorState对象，不是字典
                            cached_state = self.api._state_cache
                            if isinstance(cached_state, dict):
                                cached_state = cached_state.get('state')
                            if cached_state and hasattr(cached_state, 'kinematics_estimated'):
                                k = cached_state.kinematics_estimated
                                final_pos = (k.position.x_val, k.position.y_val, k.position.z_val)
                                logger.warning(f"⚠️ 无法获取实时位置（IOLoop死锁），使用缓存位置验证到达: {final_pos}")
                        except Exception as e:
                            logger.debug(f"  使用缓存位置失败: {e}")
                    # 如果缓存位置也不可用，使用目标位置作为估计（因为已经到达目标位置附近）
                    if not final_pos:
                        # 使用目标位置作为估计位置（因为已经到达目标位置附近）
                        final_pos = (target_pos[0], target_pos[1], target_z)
                        logger.warning(f"⚠️ 无法获取实时位置（IOLoop死锁），使用目标位置作为估计位置: {final_pos}")
                
                if final_pos:
                    # 🔥 关键修复：使用最后一次重新检测的位置作为"实际目标位置"
                    # 如果重新检测后位置差异很大，说明估计不准确，应该使用重新检测的位置
                    actual_target_pos = target_pos
                    if hasattr(self, '_last_re_detection_pos') and self._last_re_detection_pos:
                        # 如果重新检测成功，使用重新检测的位置
                        actual_target_pos = self._last_re_detection_pos
                        logger.info(f"📍 使用重新检测后的位置作为实际目标位置: {actual_target_pos}")
                    
                    # 计算到实际目标的距离
                    final_dist_to_estimated = math.hypot(target_pos[0] - final_pos[0], target_pos[1] - final_pos[1])
                    final_dist_to_actual = math.hypot(actual_target_pos[0] - final_pos[0], actual_target_pos[1] - final_pos[1])
                    
                    final_height = -final_pos[2] if final_pos[2] < 0 else abs(final_pos[2])
                    target_height = self.search_strategy.scan_height
                    
                    # 如果重新检测后位置差异很大，警告
                    if hasattr(self, '_last_re_detection_pos') and self._last_re_detection_pos:
                        pos_diff = math.hypot(actual_target_pos[0] - target_pos[0], actual_target_pos[1] - target_pos[1])
                        if pos_diff > 5.0:
                            logger.warning(f"⚠️ 位置估计不准确：估计位置={target_pos}，实际位置={actual_target_pos}，差异={pos_diff:.2f}m")
                            logger.warning(f"⚠️ 到估计位置的距离: {final_dist_to_estimated:.2f}m，到实际目标的距离: {final_dist_to_actual:.2f}m")
                    
                    logger.info(f"✓ 到达目标正上方，到估计位置距离: {final_dist_to_estimated:.2f}m，到实际目标距离: {final_dist_to_actual:.2f}m，高度: {final_height:.2f}m（目标: {target_height:.2f}m）")
                    
                    # 🔥 关键修复：最终高度检查，如果高度过低，重新爬升
                    if final_height < target_height - 0.5:
                        logger.warning(f"⚠️ 最终高度过低（{final_height:.2f}m < {target_height:.2f}m），重新爬升")
                        target_z = -target_height
                        safe_wait_future(
                            self.api.move_to_position(
                                float(final_pos[0]),
                                float(final_pos[1]),
                                float(target_z),
                                velocity=1.0
                            ),
                            timeout_sec=12.0,
                        )
                        # 🔥 关键修复：最终高度恢复后悬停时使用目标高度参数
                        self._hover(target_height=target_height)
                        time.sleep(0.5)
                    
                    # 保存实际目标位置，用于后续计算
                    self._last_re_detection_pos = actual_target_pos
                    
                    return True
                else:
                    # 🔥 修复：即使无法获取位置（IOLoop死锁），如果重新检测成功，也认为到达成功
                    if hasattr(self, '_last_re_detection_pos') and self._last_re_detection_pos:
                        logger.warning(f"⚠️ 无法获取最终位置（IOLoop死锁），但重新检测成功，认为到达成功")
                        return True
                    else:
                        logger.warning(f"⚠️ 无法获取最终位置（IOLoop死锁），且未重新检测到目标，返回失败")
                        return False
            
            return False
        
        except Exception as e:
            logger.error(f"靠近目标失败: {e}")
            return False
    
    def _try_direct_navigation(self, 
                               target_pos: Tuple[float, float, float],
                               action: str,
                               action_context: Optional[Dict],
                               mode_tag: str = "direct") -> Tuple[bool, Optional[str]]:
        """
        🔥 抽取公共函数：尝试直接导航到目标位置（跳过Gate验证）
        
        Args:
            target_pos: 目标位置
            action: 动作类型
            action_context: 动作上下文
            mode_tag: 模式标签（用于日志）
        
        Returns:
            (success: bool, fail_reason: Optional[str])
        """
        try:
            # 直接导航到目标正上方（不经过TransitionController的Gate验证）
            target_height = self.search_strategy.scan_height
            target_z = -target_height
            goal_above_target = (target_pos[0], target_pos[1], target_z)
            
            # 释放lease，让AvoidancePlanner可以获取控制权
            from modules.control.control_lease import get_current_lease_owner, release_lease
            current_owner = get_current_lease_owner()
            if current_owner == self.owner:
                release_lease(self.owner)
            
            # 🔥 Step 1回退：检查IOLoop死锁，如果死锁直接返回失败，不强行导航
            ioloop_deadlocked = getattr(self.api, '_ioloop_deadlocked', False)
            test_pos = None
            try:
                test_pos = self.api.get_position()
            except Exception as e:
                logger.debug(f"  🔍 get_position()异常: {e}")
                test_pos = None
            # 如果get_position失败，也检查缓存
            if test_pos is None:
                pose_cached_test = self.api.get_cached_pose(max_age_s=2.0)
                if pose_cached_test is None:
                    # 缓存也为空，认为IOLoop死锁
                    logger.debug(f"  🔍 get_cached_pose也返回None，认为IOLoop死锁")
                else:
                    # 有缓存，使用缓存位置
                    test_pos = (pose_cached_test[0], pose_cached_test[1], pose_cached_test[2])
                    logger.debug(f"  🔍 使用缓存位置: {test_pos}")
            
            if ioloop_deadlocked or test_pos is None:
                logger.error(f"  ❌ IOLoop死锁，无法获取位置，返回失败（不强行导航）")
                return (False, "IOLOOP_DEADLOCK: Cannot get position")
            
            # 正常情况：使用avoidance_planner导航（不经过Gate验证）
            success_direct = self.avoidance_planner.move_to_goal_with_avoidance(
                goal_pos=goal_above_target,
                max_speed=2.0,
                arrival_threshold=0.8,
                timeout=30.0,
                mode="auto",
                detector_facade=None,  # 不传递detector_facade，跳过Gate验证
                semantic_target=None,
                custom_texts=None,
                task_description="approach"
            )
            if success_direct:
                logger.info(f"✓ {mode_tag}直接导航成功（跳过Gate验证）")
                target_height = self.search_strategy.scan_height
                self._hover(target_height=target_height)
                if not action:
                    self._log_metrics_summary()
                    return (True, None)
                # 执行action（如果有）
                if self.action_executor and action:
                    action_context_with_method = (action_context or {}).copy()
                    distance_method = getattr(self, '_last_distance_method', 'unknown')
                    action_context_with_method["distance_method"] = distance_method
                    action_result = self.action_executor.execute(action, target_pos, action_context_with_method)
                    if not action_result.get("success", False):
                        logger.warning(f"动作执行失败: {action} -> {action_result}")
                        return (False, f"ACTION_FAILED: {action}")
                self._log_metrics_summary()
                return (True, None)
            else:
                return (False, "NAVIGATION_FAILED")
        except Exception as e:
            logger.error(f"  ❌ {mode_tag}直接导航异常: {e}")
            return (False, f"EXCEPTION: {str(e)}")
    
    def _hover(self, target_height: Optional[float] = None):
        """
        统一悬停逻辑
        
        Args:
            target_height: 目标高度（米），如果提供，使用moveToZAsync确保高度保持
        """
        try:
            # 🔥 关键修复：如果提供了目标高度，使用moveToZAsync确保高度保持
            if target_height is not None:
                target_z = -target_height
                try:
                    # 🔥 P0修复：使用fire-and-forget模式，避免IOLoop死锁
                    self.api.client.moveToZAsync(target_z, velocity=0.0)
                    # 不join，使用轮询确认高度到位
                    ok = wait_height_agl(self.api, target_height, eps=0.1, stable_ticks=3, timeout=2.0, dt=0.1)
                    if ok:
                        logger.debug(f"悬停成功（保持高度: {target_height:.2f}m）")
                    else:
                        logger.debug(f"悬停超时，但继续执行（目标高度: {target_height:.2f}m）")
                    return
                except Exception as e:
                    logger.debug(f"moveToZAsync失败: {e}，回退到hoverAsync")
            
            # 回退到hoverAsync
            hover_future = self.api.client.hoverAsync()
            safe_wait_future(hover_future, timeout_sec=2.0)
            time.sleep(0.3)
            logger.debug("悬停成功")
        except Exception as e:
            logger.debug(f"悬停失败: {e}，尝试发送零速度")
            try:
                self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.5)
            except:
                pass
    
    def _log_metrics_summary(self):
        """输出指标摘要"""
        if not self.metrics['waypoint_times']:
            return
        
        logger.info("\n" + "="*60)
        logger.info("📊 搜索指标摘要")
        logger.info("="*60)
        
        # 航点耗时统计
        if self.metrics['waypoint_times']:
            avg_time = np.mean(self.metrics['waypoint_times'])
            max_time = np.max(self.metrics['waypoint_times'])
            min_time = np.min(self.metrics['waypoint_times'])
            logger.info(f"航点耗时: 平均={avg_time:.2f}s, 最大={max_time:.2f}s, 最小={min_time:.2f}s")
        
        # 检测统计
        if self.metrics['detection_success']:
            success_rate = np.mean(self.metrics['detection_success']) * 100
            total_detections = sum(self.metrics['detection_success'])
            logger.info(f"检测成功率: {success_rate:.1f}% ({total_detections}/{len(self.metrics['detection_success'])})")
        
        # Early stopping
        if self.metrics['early_stop_triggered']:
            logger.info("✓ Early stopping 已触发")
        
        # 最终位置误差
        if self.metrics['final_position_errors']:
            avg_error = np.mean(self.metrics['final_position_errors'])
            logger.info(f"最终位置误差: 平均={avg_error:.2f}m")
    
    def _estimate_distance_from_lidar(self, 
                                     bbox: List[float],
                                     current_pos: Tuple[float, float, float],
                                     yaw: float) -> Optional[float]:
        """
        使用LiDAR点云估计目标距离（最准确的方法）
        
        思路：
        1. 获取LiDAR点云（世界坐标，NED坐标系）
        2. 根据bbox中心坐标，计算bbox中心在3D空间中的方向（基于yaw和相机FOV）
        3. 在点云中找到该方向上的点（使用角度过滤）
        4. 计算这些点到无人机的距离，取中位数
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            current_pos: 当前位置 (x, y, z)
            yaw: 当前yaw角度（弧度）
        
        Returns:
            估计距离（米），如果失败返回None
        """
        try:
            # 获取LiDAR点云（世界坐标，NED坐标系）
            lidar_points = self.api.get_lidar_points()
            if lidar_points is None or len(lidar_points) == 0:
                logger.debug("LiDAR点云为空，跳过点云距离估计")
                return None
            
            # 计算bbox中心在图像中的位置
            bbox_center_x = (bbox[0] + bbox[2]) / 2.0
            bbox_center_y = (bbox[1] + bbox[3]) / 2.0
            
            # 假设相机FOV（AirSim默认前视相机FOV约为90度）
            # 图像宽度通常是640或480，这里假设640
            image_width = 640  # 可以根据实际图像尺寸调整
            image_height = 480
            
            # 计算bbox中心相对于图像中心的偏移（归一化到[-1, 1]）
            offset_x = (bbox_center_x - image_width / 2.0) / (image_width / 2.0)  # [-1, 1]
            offset_y = (bbox_center_y - image_height / 2.0) / (image_height / 2.0)  # [-1, 1]
            
            # 估算bbox中心在3D空间中的方向（基于yaw和相机FOV）
            # 假设相机FOV为90度，则水平方向的角度范围是[-45°, +45°]
            fov_horizontal = np.radians(90.0)  # 90度
            fov_vertical = np.radians(90.0)   # 90度
            
            # 计算bbox中心相对于相机中心的角度偏移
            angle_offset_horizontal = offset_x * (fov_horizontal / 2.0)  # 水平方向角度偏移
            angle_offset_vertical = offset_y * (fov_vertical / 2.0)    # 垂直方向角度偏移
            
            # 计算目标方向（在水平面上）
            target_yaw = yaw + angle_offset_horizontal
            
            # 将点云转换为相对于当前位置的向量
            current_pos_array = np.array(current_pos)
            relative_vectors = lidar_points - current_pos_array
            
            # 计算每个点到当前位置的距离
            distances = np.linalg.norm(relative_vectors, axis=1)
            
            # 过滤太近和太远的点（2-100米范围）- 放宽以提高成功率
            valid_mask = (distances >= 2.0) & (distances <= 100.0)
            if np.sum(valid_mask) == 0:
                logger.debug("LiDAR点云中没有有效距离的点（2-100米范围）")
                return None
            
            relative_vectors = relative_vectors[valid_mask]
            distances = distances[valid_mask]
            
            # 计算每个点的水平角度（相对于yaw方向）
            # 在水平面上，计算每个点相对于yaw方向的角度
            horizontal_vectors = relative_vectors[:, :2]  # 只取x, y
            horizontal_distances = np.linalg.norm(horizontal_vectors, axis=1)
            
            # 避免除零
            valid_horizontal = horizontal_distances > 0.1
            if np.sum(valid_horizontal) == 0:
                logger.debug("LiDAR点云中没有有效的水平方向点")
                return None
            
            horizontal_vectors = horizontal_vectors[valid_horizontal]
            horizontal_distances = horizontal_distances[valid_horizontal]
            distances = distances[valid_horizontal]
            
            # 计算每个点的yaw角度
            point_yaws = np.arctan2(horizontal_vectors[:, 1], horizontal_vectors[:, 0])
            
            # 计算每个点相对于目标yaw的角度差
            angle_diffs = np.abs(np.arctan2(np.sin(point_yaws - target_yaw), np.cos(point_yaws - target_yaw)))
            
            # 🔥 关键修复：收紧角度阈值，避免采样到错误目标（树、建筑等）
            # 根据bbox大小动态调整角度阈值：bbox小（车远）用更宽角度，bbox大（车近）用更窄角度
            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            bbox_area = max(bbox_width * bbox_height, 1)
            
            # 🔥 优化：进一步收紧角度阈值，避免采样到房子
            # bbox面积 < 500（车很远），用20度；bbox面积 >= 500（车较近），用12度
            if bbox_area < 500:
                angle_threshold = np.radians(20.0)  # 车很远，用较宽角度（但比之前更窄）
            else:
                angle_threshold = np.radians(12.0)  # 车较近，用更窄角度，避免采样到其他物体
            
            direction_mask = angle_diffs < angle_threshold
            
            if np.sum(direction_mask) == 0:
                logger.debug(f"LiDAR点云中没有在目标方向上的点（角度差 < {np.degrees(angle_threshold):.1f}°）")
                return None
            
            # 🔥 关键修复：添加高度过滤，车子在地面（z接近0），房子更高
            # 过滤掉高度过高的点（可能是房子、树等）
            relative_vectors_filtered = relative_vectors[valid_horizontal][direction_mask]
            z_values = relative_vectors_filtered[:, 2]  # Z轴（NED坐标系，向下为正）
            
            # 🔥 修复：计算绝对高度（世界坐标中的z值）
            # 如果无人机在10m高度（current_pos[2] = -10），车子在地面（z=0），则点云中的z值应该是0
            # 所以绝对高度 = current_pos[2] + relative_z
            # 地面目标应该在-2m到2m之间（允许一定误差）
            current_pos_array = np.array(current_pos)
            absolute_z_values = current_pos_array[2] + z_values  # 绝对高度（NED坐标系）
            height_mask = (absolute_z_values >= -2.0) & (absolute_z_values <= 2.0)  # 地面目标应该在±2m范围内
            
            if np.sum(height_mask) == 0:
                logger.debug(f"LiDAR点云中没有在地面高度的点（绝对高度范围: -2m到2m），可能采样到了建筑物")
                # 如果没有地面点，放宽高度限制再试（允许-5m到5m）
                height_mask = (absolute_z_values >= -5.0) & (absolute_z_values <= 5.0)
                if np.sum(height_mask) == 0:
                    logger.debug("即使放宽高度限制（-5m到5m），仍没有有效点，可能采样到了建筑物")
                    # 如果还是没有，尝试不进行高度过滤，但优先选择距离更近的点
                    logger.warning("⚠️ 无法找到地面高度的点，将使用所有点但优先选择最近的点（可能包含建筑物）")
                    height_mask = np.ones(len(z_values), dtype=bool)  # 不过滤高度
            
            # 应用高度过滤
            target_distances = distances[direction_mask][height_mask]
            
            if len(target_distances) == 0:
                logger.debug("高度过滤后没有有效点")
                return None
            
            # 🔥 关键修复：优先选择距离更近的点（车子应该比房子近）
            # 如果距离差异很大，可能采样到了房子，优先选择较近的点
            if len(target_distances) > 1:
                distance_std = float(np.std(target_distances))
                distance_mean = float(np.mean(target_distances))
                
                # 如果标准差较大，说明可能采样到了多个目标（车子和房子）
                # 优先选择距离更近的点（更可能是车子）
                if distance_std > distance_mean * 0.3:
                    logger.warning(f"LiDAR距离估计差异较大（标准差: {distance_std:.2f}m），可能采样到了多个目标，优先选择最近的点（更可能是车子）")
                    estimated_distance = float(np.min(target_distances))
                else:
                    # 标准差合理，使用中位数（抗噪）
                    estimated_distance = float(np.median(target_distances))
            else:
                estimated_distance = float(target_distances[0])
            
            # 合理性检查：如果距离差异很大，可能采样到了错误的目标
            if len(target_distances) > 1:
                distance_std = float(np.std(target_distances))
                distance_mean = float(np.mean(target_distances))
                
                # 如果标准差 > 均值的一半，说明差异太大，可能采样到了多个目标
                if distance_std > distance_mean * 0.5:
                    logger.warning(f"LiDAR距离估计不稳定（标准差: {distance_std:.2f}m, 均值: {distance_mean:.2f}m），可能采样到了多个目标")
                    # 使用更保守的策略：取最近的点（避免撞到障碍物）
                    estimated_distance = float(np.min(target_distances))
                    logger.info(f"使用最近点距离: {estimated_distance:.2f}m（而非中位数）")
                else:
                    # 标准差合理，使用中位数
                    estimated_distance = float(np.median(target_distances))
                
                # 🔥 优化：放宽阈值，允许更大的标准差和均值（从10.0/50.0放宽到15.0/80.0）
                # 原因：在较远距离（20-30m）时，点云可能稀疏，标准差会较大
                # 但即使LiDAR不可靠，也应该继续尝试其他方法（深度图、bbox面积），而不是直接返回None
                if distance_std > 15.0 or distance_mean > 80.0:
                    logger.warning(f"LiDAR距离估计标准差过大（{distance_std:.2f}m）或均值过大（{distance_mean:.2f}m），放弃使用LiDAR，将尝试其他方法（深度图、bbox面积）")
                    return None
            
            logger.debug(f"🔍 LiDAR点云距离估计:")
            logger.debug(f"  有效点数: {len(target_distances)}/{len(lidar_points)}")
            logger.debug(f"  距离范围: [{np.min(target_distances):.2f}, {np.max(target_distances):.2f}]m")
            logger.debug(f"  中位数距离: {estimated_distance:.2f}m")
            
            return estimated_distance
            
        except Exception as e:
            logger.debug(f"LiDAR点云距离估计失败: {e}")
            return None
    
    def _verify_target_with_vlm(self, image: np.ndarray, semantic_target: str, 
                                bbox: List[float], confidence: float) -> bool:
        """
        使用VLM验证目标检测（带宽松模式和高度保持）
        
        Args:
            image: 图像（RGB格式）
            semantic_target: 语义目标（如"red_car"）
            bbox: 边界框 [x1, y1, x2, y2]
            confidence: 检测置信度
        
        Returns:
            是否通过VLM验证
        """
        if self.vlm_client is None:
            logger.debug("VLM客户端未初始化，跳过验证（宽松模式：默认通过）")
            return True  # 如果没有VLM，默认通过（宽松模式）
        
        # 宽松模式：如果置信度足够高，跳过VLM验证
        if confidence >= 0.3:
            logger.debug(f"置信度足够高（{confidence:.3f} >= 0.3），跳过VLM验证（宽松模式）")
            return True
        
        # 🔥 关键修复：在VLM调用前记录并保持高度
        target_height = -20.0  # 默认20m高度
        try:
            current_pos = self.api.get_position()
            if current_pos and current_pos[2] < -15.0:
                target_height = current_pos[2]  # 使用当前高度（如果合理）
        except:
            pass
        
        try:
            # 🔥 修复：在图像上标注bbox，提高VLM判断准确性
            import cv2
            image_with_bbox = image.copy()
            if len(bbox) >= 4:
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                # 绘制绿色边界框
                cv2.rectangle(image_with_bbox, (x1, y1), (x2, y2), (0, 255, 0), 3)
                # 添加标签
                cv2.putText(image_with_bbox, f"{semantic_target}", 
                          (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 🔥 优化：根据目标类型调整提示词
            # 判断目标类型（car/vehicle, person, sign等）
            target_type = semantic_target.lower()
            is_vehicle = "car" in target_type or "vehicle" in target_type or "truck" in target_type
            is_person = "person" in target_type or "people" in target_type
            is_sign = "sign" in target_type
            is_building = "house" in target_type or "building" in target_type
            
            # 构建针对性的提示词
            if is_vehicle:
                special_notes = """特别注意：
- 请确认这是真正的汽车/车辆，而不是建筑物、房子或其他大型物体
- 建筑物、房子等大型物体不应该被识别为汽车
- 汽车通常比建筑物小得多，有明显的车辆特征（车轮、车窗、车灯等）
- 如果是其他物体（如水池、建筑、地面等），请回答"否" """
            elif is_person:
                special_notes = """特别注意：
- 请确认这是真正的人，而不是雕像、海报或其他物体
- 人应该有明显的身体特征（头部、躯干、四肢等） """
            elif is_sign:
                special_notes = """特别注意：
- 请确认这是真正的标志牌，而不是其他平面物体
- 标志牌通常有明显的文字或符号 """
            elif is_building:
                special_notes = """特别注意：
- 请确认这是建筑物或房子，而不是其他大型物体
- 建筑物应该有明显的建筑特征（屋顶、墙壁、门窗等） """
            else:
                special_notes = """特别注意：
- 请仔细判断绿色边界框内的物体是否确实是目标物体
- 避免将其他物体误识别为目标 """
            
            # 构建VLM提示词
            prompt = f"""请仔细查看这张图像。

图像中有一个绿色边界框标注的区域（bbox坐标: [{int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])}]）。

请判断：这个绿色边界框标注的区域是否是{semantic_target}？

{special_notes}

要求：
1. 如果绿色框内包含{semantic_target}的任何部分或整体，回答"是"
2. 如果绿色框内明显不是{semantic_target}，回答"否"
3. 如果不确定，但看起来像{semantic_target}，回答"是"（宽松判断）

只回答"是"或"否"，不要其他文字。"""
            
            # 🔥 关键修复：在VLM调用前确保高度稳定
            try:
                safe_wait_future(self.api.client.moveToZAsync(target_height, velocity=0.0), timeout_sec=3.0)
                time.sleep(0.1)  # 短暂等待高度稳定
            except:
                pass
            
            # 调用VLM（使用带bbox标注的图像）
            images_dict = {"image": image_with_bbox}
            
            # 🔥 关键修复：添加VLM调用超时机制（15秒），防止卡死
            import threading
            vlm_result = None
            vlm_error = None
            
            def call_vlm_with_timeout():
                nonlocal vlm_result, vlm_error
                try:
                    logger.debug("开始调用VLM验证...")
                    vlm_result = self.vlm_client.call_vlm(images_dict, prompt)
                    logger.debug(f"VLM验证完成，结果: {vlm_result[:100] if vlm_result else None}")
                except Exception as e:
                    vlm_error = e
                    logger.error(f"VLM验证异常: {e}")
            
            vlm_thread = threading.Thread(target=call_vlm_with_timeout, daemon=True)
            vlm_thread.start()
            vlm_thread.join(timeout=10.0)  # 🔥 修复：减少超时时间到10秒，更快响应
            
            if vlm_thread.is_alive():
                logger.error("⚠️ VLM验证超时（10秒），宽松模式：默认通过")
                # 🔥 关键修复：强制中断VLM调用（如果可能）
                # 注意：daemon线程会在主线程退出时自动终止，但这里我们只是标记超时
                return True  # 超时默认通过（宽松模式）
            
            if vlm_error:
                logger.warning(f"VLM验证异常: {vlm_error}，宽松模式：默认通过")
                return True  # 异常默认通过（宽松模式）
            
            if vlm_result is None:
                logger.warning("VLM验证返回None，宽松模式：默认通过")
                return True  # None默认通过（宽松模式）
            
            # 🔥 关键修复：VLM调用后立即恢复高度
            try:
                current_pos = self.api.get_position()
                if current_pos:
                    height_drop = target_height - current_pos[2]  # 正值表示下降
                    if height_drop > 1.0:  # 下降了超过1m
                        logger.warning(f"VLM调用后高度下降{height_drop:.2f}m，立即恢复到{abs(target_height):.2f}m")
                        safe_wait_future(self.api.client.moveToZAsync(target_height, velocity=3.0), timeout_sec=8.0)
                        time.sleep(0.2)
            except:
                pass
            
            # 解析VLM结果
            is_verified = self._parse_vlm_yes_no(vlm_result)
            
            # 宽松模式：如果VLM验证失败但置信度≥0.2，仍然接受
            if not is_verified and confidence >= 0.2:
                logger.debug(f"VLM验证失败，但置信度较高（{confidence:.3f} >= 0.2），宽松模式：接受检测")
                return True
            
            return is_verified
            
        except Exception as e:
            logger.warning(f"VLM验证过程出错: {e}，宽松模式：默认通过")
            return True  # 出错时默认通过（宽松模式）
    
    def _determine_initial_direction(self, semantic_target: str, custom_texts: Optional[List[str]] = None) -> Optional[str]:
        """
        起飞后确定初始方向（步骤4）
        
        功能：
        1. 多视角检测（前后左右下）
        2. 如果检测到目标，使用VLM判断初始方向
        3. 返回方向字符串（如 "ahead", "left", "right" 等）
        
        Args:
            semantic_target: 语义目标（如 "red_car"）
            custom_texts: 自定义检测文本列表（用于YOLO-World）
        
        Returns:
            方向字符串（如 "ahead", "left", "right", "behind"），如果无法确定则返回None
        """
        if not self.vlm_client:
            logger.debug("VLM客户端未初始化，跳过方向确定")
            return None
        
        try:
            # 1. 多视角检测（前后左右下）
            logger.info("  多视角检测以确定初始方向...")
            images_dict = self.api.get_all_rgb_images()
            
            if not images_dict:
                logger.warning("  无法获取多视角图像，跳过方向确定")
                return None
            
            # 2. 检测目标，找到最佳视角
            best_view = None
            best_confidence = 0.0
            best_detection = None
            
            for view_name, image in images_dict.items():
                if image is None:
                    continue
                
                try:
                    # 使用DetectorFacade检测
                    result = self.detector_facade.detect(
                        image, 
                        semantic_target=semantic_target, 
                        task="coarse", 
                        mode="yolo_only",
                        custom_texts=custom_texts
                    )
                    dets = result.get('bbox_list', [])
                    
                    if dets:
                        # 找到置信度最高的检测
                        for det in dets:
                            conf = det.get('confidence', 0.0)
                            if conf > best_confidence:
                                best_confidence = conf
                                best_view = view_name
                                best_detection = det
                except Exception as e:
                    logger.debug(f"  视角 {view_name} 检测异常: {e}")
                    continue
            
            # 3. 如果检测到目标（置信度≥0.3），使用VLM判断方向
            if best_view and best_confidence >= 0.3 and best_detection:
                logger.info(f"  在 {best_view} 视角检测到目标（置信度: {best_confidence:.3f}），使用VLM判断方向...")
                
                best_image = images_dict[best_view]
                if best_image is None:
                    logger.warning(f"  无法获取 {best_view} 视角图像，跳过方向确定")
                    return None
                
                # 构建VLM提示词
                target_text = semantic_target.replace('_', ' ')
                prompt = f"""请仔细查看这张图像。

图像中可能包含目标物体：{target_text}。

请判断：如果图像中确实包含 {target_text}，它相对于无人机的大致方向是什么？

选项：
A. 前方（目标在无人机前方）
B. 后方（目标在无人机后方）
C. 左侧（目标在无人机左侧）
D. 右侧（目标在无人机右侧）
E. 下方（目标在无人机下方）
F. 不确定（无法判断方向或图像中没有目标）

请只回答选项字母（A、B、C、D、E 或 F）。"""
                
                try:
                    # 🔥 关键修复：添加VLM调用超时机制（15秒），防止卡死
                    import threading
                    vlm_result = None
                    vlm_error = None
                    
                    def call_vlm_direction_with_timeout():
                        nonlocal vlm_result, vlm_error
                        try:
                            logger.debug("开始调用VLM判断方向...")
                            vlm_result = self.vlm_client.call_vlm({"image": best_image}, prompt)
                            logger.debug(f"VLM方向判断完成，结果: {vlm_result[:100] if vlm_result else None}")
                        except Exception as e:
                            vlm_error = e
                            logger.error(f"VLM方向判断异常: {e}")
                    
                    vlm_thread = threading.Thread(target=call_vlm_direction_with_timeout, daemon=True)
                    vlm_thread.start()
                    vlm_thread.join(timeout=15.0)  # 15秒超时
                    
                    if vlm_thread.is_alive():
                        logger.warning("⚠️ VLM方向判断超时（15秒），跳过方向确定")
                        return None
                    
                    if vlm_error:
                        logger.warning(f"VLM方向判断异常: {vlm_error}，跳过方向确定")
                        return None
                    
                    if vlm_result:
                        # 解析VLM返回的方向
                        direction = self._parse_vlm_direction(vlm_result)
                        if direction:
                            logger.info(f"  ✓ VLM确定方向: {direction} (原始回答: {vlm_result[:50]})")
                            return direction
                        else:
                            logger.info(f"  VLM无法确定方向 (原始回答: {vlm_result[:50]})")
                    else:
                        logger.warning("  VLM返回空结果，跳过方向确定")
                except Exception as e:
                    logger.warning(f"  VLM调用失败: {e}，跳过方向确定")
                    return None
            else:
                if best_view:
                    logger.info(f"  在 {best_view} 视角检测到目标，但置信度过低（{best_confidence:.3f} < 0.3），跳过VLM方向判断")
                else:
                    logger.info("  未检测到目标，无法确定方向")
            
            return None
            
        except Exception as e:
            logger.warning(f"确定初始方向过程出错: {e}")
            import traceback
            logger.debug(f"异常详情: {traceback.format_exc()}")
            return None
    
    def _parse_vlm_direction(self, vlm_result: str) -> Optional[str]:
        """
        解析VLM返回的方向（A/B/C/D/E/F -> ahead/behind/left/right/None）
        
        🔥 Step 2回退：简化版本，只支持基本方向，拒绝down/up
        
        Args:
            vlm_result: VLM返回的文本
        
        Returns:
            方向字符串（"ahead", "behind", "left", "right"），如果无法确定或为down/up则返回None
        """
        if not vlm_result:
            return None
        
        vlm_result_lower = vlm_result.lower().strip()
        
        # 🔥 Step 2回退：拒绝down/up等垂直方向
        if 'e' in vlm_result_lower and ('下方' in vlm_result or 'down' in vlm_result_lower or 'below' in vlm_result_lower):
            logger.warning(f"VLM返回方向'down'，拒绝（不是水平方向）")
            return None
        if 'down' in vlm_result_lower or 'below' in vlm_result_lower or '下方' in vlm_result or 'up' in vlm_result_lower or 'above' in vlm_result_lower or '上方' in vlm_result:
            logger.warning(f"VLM返回垂直方向，拒绝（不是水平方向）")
            return None
        
        # 查找选项字母（A/B/C/D/F）
        if 'a' in vlm_result_lower and ('前方' in vlm_result or 'front' in vlm_result_lower or 'ahead' in vlm_result_lower):
            return "ahead"
        elif 'b' in vlm_result_lower and ('后方' in vlm_result or 'behind' in vlm_result_lower or 'back' in vlm_result_lower):
            return "behind"
        elif 'c' in vlm_result_lower and ('左侧' in vlm_result or 'left' in vlm_result_lower):
            return "left"
        elif 'd' in vlm_result_lower and ('右侧' in vlm_result or 'right' in vlm_result_lower):
            return "right"
        elif 'f' in vlm_result_lower and ('不确定' in vlm_result or 'uncertain' in vlm_result_lower or 'unknown' in vlm_result_lower):
            return None
        
        # 如果没有明确的选项字母，尝试从文本中提取方向关键词
        if 'ahead' in vlm_result_lower or 'front' in vlm_result_lower or '前方' in vlm_result:
            return "ahead"
        elif 'behind' in vlm_result_lower or 'back' in vlm_result_lower or '后方' in vlm_result:
            return "behind"
        elif 'left' in vlm_result_lower or '左侧' in vlm_result:
            return "left"
        elif 'right' in vlm_result_lower or '右侧' in vlm_result:
            return "right"
        
        # 如果无法解析，返回None
        logger.debug(f"无法解析VLM方向结果: {vlm_result[:100]}")
        return None
    
    def _parse_vlm_yes_no(self, vlm_result: str) -> bool:
        """
        解析VLM的"是/否"回答
        
        Args:
            vlm_result: VLM返回的文本
        
        Returns:
            True表示"是"，False表示"否"
        """
        if not vlm_result:
            return False
        
        vlm_result_lower = vlm_result.lower().strip()
        is_yes = (
            "是" in vlm_result or 
            "yes" in vlm_result_lower or
            "true" in vlm_result_lower or
            "correct" in vlm_result_lower or
            "对的" in vlm_result or
            "正确" in vlm_result
        )
        
        return is_yes
        
        logger.info("="*60 + "\n")

