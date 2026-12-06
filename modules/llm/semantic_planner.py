"""
语义规划器
整合LLM任务解析和导航执行
"""

from typing import List, Tuple, Optional, Dict
from api.airsim_api import AirSimAPI
from modules.avoidance import AvoidancePlanner
from modules.llm.qwen_client import QwenClient
from modules.llm.task_parser import TaskParser
from utils.logger import get_logger
from utils.exceptions import ConfigurationError, PlanningError

# 延迟导入视觉搜索模块（可选）
try:
    from modules.vision.search_executor import VisionSearchExecutor
    HAS_VISION_SEARCH = True
except ImportError:
    HAS_VISION_SEARCH = False

# 🔥 新架构：导入TaskManager和TaskBuilder
try:
    from modules.task.task_manager import TaskManager
    from modules.task.task_builder import TaskBuilder
    from modules.vision.action_executor import ActionExecutor
    HAS_TASK_MANAGER = True
except ImportError:
    HAS_TASK_MANAGER = False

logger = get_logger()


class SemanticPlanner:
    """语义规划器：自然语言 → 任务解析 → 导航执行"""
    
    def __init__(self, 
                 api: AirSimAPI,
                 avoidance_planner: AvoidancePlanner,
                 qwen_api_key: str,
                 qwen_base_url: Optional[str] = None,
                 enable_vision_search: bool = True):
        """
        初始化语义规划器
        
        Args:
            api: AirSim API实例
            avoidance_planner: 避障规划器
            qwen_api_key: 千问API密钥
            qwen_base_url: 千问API基础URL（可选）
            enable_vision_search: 是否启用视觉搜索（需要YOLO）
        """
        self.api = api
        self.avoidance_planner = avoidance_planner
        
        # 初始化LLM客户端
        if qwen_base_url:
            self.qwen_client = QwenClient(qwen_api_key, qwen_base_url)
        else:
            self.qwen_client = QwenClient(qwen_api_key)
        
        # 初始化任务解析器
        self.task_parser = TaskParser()
        
        # 初始化视觉搜索执行器（如果可用，用于TaskManager）
        self.vision_search_executor = None
        if enable_vision_search and HAS_VISION_SEARCH:
            try:
                self.vision_search_executor = VisionSearchExecutor(
                    api=api,
                    avoidance_planner=avoidance_planner
                )
                logger.info("✓ 视觉搜索模块已启用")
            except Exception as e:
                logger.warning(f"视觉搜索模块初始化失败: {e}，将使用坐标导航模式")
        elif enable_vision_search and not HAS_VISION_SEARCH:
            logger.warning("视觉搜索模块不可用（缺少依赖），将使用坐标导航模式")
        
        # 🔥 新架构：初始化ActionExecutor（用于TaskManager执行INSPECT任务）
        self.action_executor = None
        if HAS_TASK_MANAGER:
            try:
                # 需要检测器，从vision_search_executor获取或创建
                detector = None
                if self.vision_search_executor:
                    detector = getattr(self.vision_search_executor, 'detector', None)
                
                if detector is None:
                    # 如果没有detector，创建一个简单的（用于ActionExecutor）
                    try:
                        from modules.vision.yoloworld_detector import YOLOWorldDetector
                        detector = YOLOWorldDetector(confidence_threshold=0.05)
                    except Exception as e:
                        logger.warning(f"无法创建检测器: {e}")
                
                if detector:
                    self.action_executor = ActionExecutor(
                        api=api,
                        detector=detector,
                        use_visual_servoing=True,  # 启用视觉伺服（使用新C阶段）
                        use_new_c_stage=True  # 🔥 使用新C阶段
                    )
                    logger.info("✓ ActionExecutor已初始化（使用新C阶段）")
            except Exception as e:
                logger.warning(f"ActionExecutor初始化失败: {e}")
        
        logger.info("语义规划器初始化完成")
    
    def execute_natural_language_command(self, 
                                       user_command: str,
                                       start_position: Optional[Tuple[float, float, float]] = None) -> bool:
        """
        执行自然语言指令
        
        完整流程：
        1. 自然语言 → LLM解析 → 结构化任务
        2. 提取目标点
        3. 执行导航
        
        Args:
            user_command: 用户自然语言指令
            start_position: 起始位置（用于相对坐标计算，如果为None则使用当前位置）
        
        Returns:
            是否成功执行
        """
        logger.info(f"收到自然语言指令: {user_command}")
        
        try:
            # 步骤1: LLM解析自然语言
            logger.info("正在调用千问API解析任务...")
            llm_output = self.qwen_client.parse_natural_language_task(user_command)
            
            # 步骤2: 解析任务结构
            parsed_task = self.task_parser.parse_task(llm_output)
            
            # 显示任务信息
            task_desc = self.task_parser.get_task_description(parsed_task)
            logger.info(f"任务解析结果:\n{task_desc}")
            
            # 步骤3: 检查是否需要视觉搜索
            sub_tasks = parsed_task.get('sub_tasks', [])
            has_vision_search = False
            
            for sub_task in sub_tasks:
                if sub_task.get('requires_vision_search', False):
                    has_vision_search = True
                    break
            
            # 🔥 新架构：使用TaskManager和TaskBuilder执行完整流程
            if has_vision_search and HAS_TASK_MANAGER and self.vision_search_executor and self.action_executor:
                logger.info("检测到需要视觉搜索的任务，使用TaskManager执行完整流程（SEARCH → APPROACH → INSPECT）")
                return self._execute_with_task_manager(parsed_task, start_position)
            elif has_vision_search and self.vision_search_executor:
                # 回退：使用旧的视觉搜索模式
                logger.info("检测到需要视觉搜索的任务，使用视觉搜索模式（旧实现）")
                return self._execute_with_vision_search(parsed_task, start_position)
            elif has_vision_search and not self.vision_search_executor:
                logger.error(
                    "子任务标记了 requires_vision_search，但视觉搜索模块未初始化。"
                    "常见原因：缺少依赖（如 ultralytics）、或 modules/vision 下文件不完整。"
                    "请安装: pip install ultralytics opencv-python，并查看启动阶段是否有 ImportError。"
                )
                return False
            else:
                # 传统坐标导航模式
                waypoints = self.task_parser.extract_waypoints(parsed_task)

                # LLM 常返回「无坐标 + 未显式标 requires_vision_search」；若有语义目标且视觉可用则回退
                if (
                    len(waypoints) == 0
                    and self.vision_search_executor
                    and sub_tasks
                    and any(st.get("semantic_target") for st in sub_tasks)
                ):
                    logger.warning(
                        "未解析到航点，但存在 semantic_target；改用视觉搜索流程（LLM 未给坐标时的回退）"
                    )
                    return self._execute_with_vision_search(parsed_task, start_position)

                if len(waypoints) == 0:
                    logger.error(
                        "未找到有效的目标点：estimated_goal_points 为空，且当前无法走视觉搜索。"
                        "若任务依赖「找绿房子/门」等语义目标，请安装视觉依赖并保证 VisionSearchExecutor 能加载；"
                        "或在提示词中让模型输出已知地图坐标到 estimated_goal_points。"
                    )
                    return False
                
                # 如果提供了起始位置，且目标点是相对坐标，进行转换
                if start_position:
                    waypoints = self._adjust_relative_coordinates(waypoints, start_position)
                
                # 执行导航
                logger.info(f"开始执行导航，共 {len(waypoints)} 个目标点")
                return self._execute_waypoints(waypoints, parsed_task)
        
        except Exception as e:
            logger.error(f"执行自然语言指令失败: {e}")
            import traceback
            logger.exception("详细错误信息")
            return False
    
    def _adjust_relative_coordinates(self, 
                                    waypoints: List[Tuple[float, float, float]],
                                    start_position: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
        """
        调整相对坐标（如果目标点距离起点很近，可能是相对坐标）
        
        Args:
            waypoints: 原始航点列表
            start_position: 起始位置
        
        Returns:
            调整后的航点列表
        """
        adjusted = []
        for wp in waypoints:
            # 如果目标点距离原点很近（<100m），可能是相对坐标
            dist_from_origin = (wp[0]**2 + wp[1]**2)**0.5
            if dist_from_origin < 100.0:
                # 转换为绝对坐标
                adjusted_wp = (
                    start_position[0] + wp[0],
                    start_position[1] + wp[1],
                    wp[2]  # 高度保持原值
                )
                logger.info(f"相对坐标转换: {wp} → {adjusted_wp} (起点: {start_position})")
                adjusted.append(adjusted_wp)
            else:
                adjusted.append(wp)
        
        return adjusted
    
    def _execute_waypoints(self, 
                          waypoints: List[Tuple[float, float, float]],
                          task_info: Dict) -> bool:
        """
        执行航点导航
        
        Args:
            waypoints: 航点列表
            task_info: 任务信息
        
        Returns:
            是否成功
        """
        success_count = 0
        
        for i, waypoint in enumerate(waypoints, 1):
            logger.info(f"执行航点 {i}/{len(waypoints)}: ({waypoint[0]:.2f}, {waypoint[1]:.2f}, {waypoint[2]:.2f})")
            
            try:
                # 使用避障规划器执行导航
                success = self.avoidance_planner.move_to_goal_with_avoidance(
                    goal_pos=waypoint,
                    max_speed=5.0,
                    arrival_threshold=1.5,
                    timeout=120.0
                )
                
                if success:
                    logger.info(f"✓ 成功到达航点 {i}")
                    success_count += 1
                else:
                    logger.warning(f"⚠️ 航点 {i} 执行失败或超时")
            
            except Exception as e:
                logger.error(f"执行航点 {i} 时发生异常: {e}")
                continue
        
        # 判断整体成功
        if success_count == len(waypoints):
            logger.info(f"✓ 所有航点执行成功 ({success_count}/{len(waypoints)})")
            return True
        elif success_count > 0:
            logger.warning(f"部分航点执行成功 ({success_count}/{len(waypoints)})")
            return True  # 部分成功也算成功
        else:
            logger.error("所有航点执行失败")
            return False
    
    def _execute_with_vision_search(self,
                                   parsed_task: Dict,
                                   start_position: Optional[Tuple[float, float, float]]) -> bool:
        """
        使用视觉搜索执行任务
        
        Args:
            parsed_task: 解析后的任务
            start_position: 起始位置
        
        Returns:
            是否成功
        """
        if not self.vision_search_executor:
            logger.error("视觉搜索执行器未初始化")
            return False
        
        sub_tasks = parsed_task.get('sub_tasks', [])
        success_count = 0
        
        for i, sub_task in enumerate(sub_tasks, 1):
            requires_search = sub_task.get('requires_vision_search', False)
            semantic_target = sub_task.get('semantic_target', '')
            action = sub_task.get('action', 'inspect')
            
            logger.info(f"执行子任务 {i}/{len(sub_tasks)}: {semantic_target}")
            
            if requires_search and semantic_target:
                # 视觉搜索模式
                direction_hint = sub_task.get('direction_hint', None)
                if direction_hint:
                    logger.info(f"开始视觉搜索: {semantic_target}（方向提示: {direction_hint}）")
                else:
                    logger.info(f"开始视觉搜索: {semantic_target}")
                
                # 🔥 如果提供了方向提示，更新搜索策略
                if direction_hint and self.vision_search_executor:
                    self.vision_search_executor.search_strategy.direction_hint = direction_hint
                
                found, target_pos = self.vision_search_executor.search_for_target(
                    semantic_target=semantic_target,
                    start_position=start_position,
                    max_search_time=300.0,
                    max_search_waypoints=20,
                    approach_distance=5.0,
                    action=action or "inspect",
                    action_context={"semantic_target": semantic_target, "sub_task": sub_task}
                )
                
                if found and target_pos:
                    logger.info(f"✓ 找到目标: {target_pos}")
                    success_count += 1
                    
                    # 更新起始位置为当前目标位置
                    start_position = target_pos
                    
                    # 执行动作（如果有）
                    if action and action != 'inspect':
                        logger.info(f"执行动作: {action}")
                        # 这里可以添加具体的动作执行逻辑
                else:
                    logger.warning(f"未找到目标: {semantic_target}")
            else:
                # 坐标导航模式（如果提供了坐标）
                waypoints = self.task_parser.extract_waypoints({'sub_tasks': [sub_task]})
                if waypoints:
                    logger.info(f"使用坐标导航模式")
                    success = self._execute_waypoints(waypoints, {'sub_tasks': [sub_task]})
                    if success:
                        success_count += 1
                else:
                    logger.warning(f"子任务 {i} 既不需要视觉搜索也没有坐标")
        
        # 判断整体成功
        if success_count == len(sub_tasks):
            logger.info(f"✓ 所有子任务执行成功 ({success_count}/{len(sub_tasks)})")
            return True
        elif success_count > 0:
            logger.warning(f"部分子任务执行成功 ({success_count}/{len(sub_tasks)})")
            return True
        else:
            logger.error("所有子任务执行失败")
            return False
    
    def _execute_with_task_manager(self,
                                   parsed_task: Dict,
                                   start_position: Optional[Tuple[float, float, float]]) -> bool:
        """
        🔥 新架构：使用TaskManager和TaskBuilder执行完整流程
        
        流程：
        1. TaskBuilder构建任务链（SEARCH → APPROACH → INSPECT）
        2. TaskManager执行任务链
        3. INSPECT任务会调用C阶段并拍照
        
        Args:
            parsed_task: 解析后的任务
            start_position: 起始位置
        
        Returns:
            是否成功
        """
        if not HAS_TASK_MANAGER:
            logger.error("TaskManager不可用，回退到旧实现")
            return self._execute_with_vision_search(parsed_task, start_position)
        
        try:
            # 步骤1: 构建任务链
            logger.info("构建任务链...")
            task_builder = TaskBuilder()
            tasks = task_builder.build_tasks_from_llm_output(parsed_task)
            
            if not tasks:
                logger.error("未生成任何任务")
                return False
            
            # 🔥 最小改动：将instruction传递到task.metadata
            user_command = parsed_task.get('instruction') or parsed_task.get('user_command')
            if user_command:
                for task in tasks:
                    if not hasattr(task, 'metadata') or task.metadata is None:
                        task.metadata = {}
                    task.metadata['instruction'] = user_command
            
            logger.info(f"✓ 构建完成，共 {len(tasks)} 个任务")
            for task in tasks:
                logger.info(f"  - {task.id}: {task.type.value} ({task.semantic_target})")
            
            # 步骤2: 初始化TaskManager
            logger.info("初始化TaskManager...")
            task_manager = TaskManager(
                vision_search_executor=self.vision_search_executor,
                avoidance_planner=self.avoidance_planner,
                action_executor=self.action_executor,
                task_builder=task_builder
            )
            
            # 步骤3: 添加任务并执行
            logger.info("添加任务到队列...")
            for task in tasks:
                task_manager.add_task(task)
            
            # 步骤4: 执行任务链
            logger.info("开始执行任务链...")
            stats = task_manager.run()
            
            # 步骤5: 检查结果
            success = stats.get("completed", 0) > 0
            if success:
                logger.info(f"✓ 任务执行成功（完成 {stats.get('completed', 0)} 个任务）")
            else:
                logger.warning(f"⚠️ 任务执行失败（完成 {stats.get('completed', 0)} 个任务）")
            
            return success
            
        except Exception as e:
            logger.error(f"TaskManager执行失败: {e}")
            import traceback
            logger.exception("详细错误信息")
            # 回退到旧实现
            logger.info("回退到旧视觉搜索实现...")
            return self._execute_with_vision_search(parsed_task, start_position)
    
    def get_current_position(self) -> Optional[Tuple[float, float, float]]:
        """
        获取当前位置
        
        Returns:
            当前位置 (x, y, z)，如果获取失败返回None
        """
        try:
            pos = self.api.get_position()
            return tuple(pos)
        except Exception as e:
            logger.error(f"获取当前位置失败: {e}")
            return None

