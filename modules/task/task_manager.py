"""
任务管理器（TaskManager）
只管调度，不管执行

职责：
1. 管理任务队列
2. 检查任务依赖
3. 根据任务类型调用相应的执行器
4. 更新任务状态

不改变现有执行器的逻辑，只是决定"什么时候调用它们"
"""

from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import time
from api.airsim_api import safe_wait_future
from .task import Task, TaskType, TaskStatus
from utils.logger import get_logger

logger = get_logger()


class TaskManager:
    """
    任务管理器（最小版）
    
    只负责：
    - 任务队列管理
    - 状态转换
    - 依赖检查
    - 执行器调用（委托）
    """
    
    def __init__(self,
                 vision_search_executor=None,
                 avoidance_planner=None,
                 action_executor=None,
                 task_builder=None):
        """
        初始化任务管理器
        
        Args:
            vision_search_executor: 视觉搜索执行器（可选）
            avoidance_planner: 避障规划器（可选）
            action_executor: 动作执行器（可选）
            task_builder: 任务构建器（可选，用于 runtime task expansion）
        """
        self.vision_search_executor = vision_search_executor
        self.avoidance_planner = avoidance_planner
        self.action_executor = action_executor
        self.task_builder = task_builder  # 🔧 runtime task expansion 接口
        
        # 任务队列
        self.task_queue: List[Task] = []
        
        # 已完成的任务ID（用于依赖检查）
        self.completed_task_ids: List[str] = []
        
        # 当前执行的任务
        self.current_task: Optional[Task] = None
    
    def add_task(self, task: Task) -> bool:
        """
        添加任务到队列
        
        Args:
            task: 要添加的任务
        
        Returns:
            是否添加成功
        """
        # 检查任务ID是否已存在
        if any(t.id == task.id for t in self.task_queue):
            logger.warning(f"任务 {task.id} 已存在，跳过添加")
            return False
        
        self.task_queue.append(task)
        logger.info(f"添加任务到队列: {task}")
        return True
    
    def add_tasks(self, tasks: List[Task]) -> int:
        """
        批量添加任务
        
        Args:
            tasks: 任务列表
        
        Returns:
            成功添加的任务数
        """
        count = 0
        for task in tasks:
            if self.add_task(task):
                count += 1
        return count
    
    def get_ready_tasks(self) -> List[Task]:
        """
        获取所有就绪的任务（依赖已满足且状态为pending）
        
        Returns:
            就绪的任务列表
        """
        ready_tasks = []
        for task in self.task_queue:
            if task.status == TaskStatus.PENDING:
                if task.is_ready(self.completed_task_ids):
                    ready_tasks.append(task)
        return ready_tasks
    
    def get_next_task(self) -> Optional[Task]:
        """
        获取下一个要执行的任务
        
        Returns:
            下一个任务，如果没有则返回None
        """
        # 如果当前有任务在执行，不返回新任务
        if self.current_task and self.current_task.status == TaskStatus.RUNNING:
            return None
        
        # 获取就绪的任务
        ready_tasks = self.get_ready_tasks()
        if not ready_tasks:
            return None
        
        # 返回第一个就绪的任务
        return ready_tasks[0]
    
    def start_task(self, task: Task) -> bool:
        """
        开始执行任务（更新状态为RUNNING）
        
        Args:
            task: 要开始的任务
        
        Returns:
            是否成功开始
        """
        if task.status != TaskStatus.PENDING:
            logger.warning(f"任务 {task.id} 状态不是 PENDING，无法开始")
            return False
        
        if not task.is_ready(self.completed_task_ids):
            logger.warning(f"任务 {task.id} 依赖未满足，无法开始")
            return False
        
        task.status = TaskStatus.RUNNING
        self.current_task = task
        logger.info(f"开始执行任务: {task}")
        return True
    
    def complete_task(self, task: Task, success: bool = True, failure_reason: Optional[str] = None):
        """
        完成任务（更新状态为SUCCESS或FAILED）
        
        Args:
            task: 要完成的任务
            success: 是否成功
            failure_reason: 失败原因（如果失败）
        """
        if task.status != TaskStatus.RUNNING:
            logger.warning(f"任务 {task.id} 状态不是 RUNNING，无法完成")
            return
        
        if success:
            task.status = TaskStatus.SUCCESS
            self.completed_task_ids.append(task.id)
            logger.info(f"任务完成（成功）: {task.id}")
        else:
            task.status = TaskStatus.FAILED
            if failure_reason:
                task.metadata["failure_reason"] = failure_reason
            logger.warning(f"任务完成（失败）: {task.id}, 原因: {failure_reason}")
        
        # 如果这是当前任务，清空
        if self.current_task and self.current_task.id == task.id:
            self.current_task = None
    
    def execute_task(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        执行任务（根据任务类型调用相应的执行器）
        
        注意：这只是"调用"，不改变执行器的逻辑
        
        Args:
            task: 要执行的任务
            timeout: 超时时间（秒），如果指定，会传递给执行器
        
        Returns:
            (是否成功, 执行结果)
        """
        logger.info(f"执行任务: {task.id} ({task.type.value})")
        
        # 开始任务
        if not self.start_task(task):
            return False, None
        
        result = None
        success = False
        
        try:
            # 根据任务类型调用相应的执行器
            if task.type == TaskType.SEARCH:
                success, result = self._execute_search(task, timeout=timeout)
            
            elif task.type == TaskType.APPROACH:
                success, result = self._execute_approach(task, timeout=timeout)
            
            elif task.type == TaskType.INSPECT:
                success, result = self._execute_inspect(task, timeout=timeout)
            
            elif task.type == TaskType.CHECK_OCCUPANCY:
                success, result = self._execute_check_occupancy(task, timeout=timeout)
            
            elif task.type == TaskType.TAKE_PHOTO:
                success, result = self._execute_take_photo(task, timeout=timeout)
            
            elif task.type == TaskType.NAVIGATION:
                success, result = self._execute_navigation(task, timeout=timeout)
            
            elif task.type == TaskType.RETURN:
                success, result = self._execute_return(task, timeout=timeout)
            
            else:
                logger.error(f"未知的任务类型: {task.type}")
                success = False
                result = {"error": f"未知的任务类型: {task.type}"}
        
        except Exception as e:
            logger.error(f"执行任务 {task.id} 时发生异常: {e}")
            import traceback
            logger.exception("详细错误信息")
            success = False
            result = {"error": str(e)}
        
        finally:
            # 完成任务
            failure_reason = result.get("failure_reason") if result else None
            self.complete_task(task, success, failure_reason)
            # 🔥 保存执行结果到任务的metadata中（用于后续分析）
            if result:
                task.metadata["execution_result"] = result
        
        return success, result
    
    def _execute_search(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        执行搜索任务
        
        重要：SEARCH 只负责"找"，不决定后续 action
        - 找到 → 返回位置和置信度
        - 找不到 → 返回失败
        - 后续的 APPROACH / INSPECT 由 TaskBuilder runtime expansion 决定
        
        🔧 Runtime Task Expansion 接口：
        - SEARCH 成功后，如果 TaskBuilder 存在，自动生成后续任务
        - 这是系统最亮的点：adaptive task graph expansion
        
        🔥 步骤5：任务分类逻辑
        - 简单任务（无anchor/relation）：直接A→B→C导航
        - 复杂任务（有anchor/relation）：两阶段搜索策略
        """
        if not self.vision_search_executor:
            logger.error("视觉搜索执行器未初始化")
            return False, {"error": "视觉搜索执行器未初始化"}
        
        if not task.semantic_target:
            logger.error("搜索任务缺少 semantic_target")
            return False, {"error": "搜索任务缺少 semantic_target"}
        
        # 🔥 步骤5：任务分类逻辑
        # 判断是简单任务还是复杂任务（基于TaskGraph：是否有anchor/relation）
        is_complex_task = (task.anchor is not None) or (task.relation is not None)
        
        if is_complex_task:
            logger.info(f"复杂任务：检测到anchor={task.anchor}, relation={task.relation}，使用两阶段搜索策略")
            return self._execute_complex_search(task, timeout=timeout)
        else:
            logger.info("简单任务：无anchor/relation，使用简单导航（A→B→C）")
            return self._execute_simple_search(task, timeout=timeout)
        
        # 🔧 YOLO-World集成：优先从task.metadata读取yolo_query（TaskBuilder已设置）
        # 🔥 分层存储：yolo_query用于召回，constraints用于筛选
        yolo_query = task.metadata.get("yolo_query")
        constraints = task.metadata.get("constraints")
        
        # 向后兼容：如果只有custom_texts，使用custom_texts
        if not yolo_query:
            yolo_query = task.metadata.get("custom_texts")
        
        if not yolo_query:
            # 回退：从task_spec提取（向后兼容）
            task_spec = task.metadata.get("task_spec")
            if task_spec:
                from modules.vision.task_spec_parser import extract_detection_texts
                yolo_query = extract_detection_texts(task_spec, task.semantic_target)
                if yolo_query:
                    logger.info(f"从task_spec提取检测文本: {yolo_query}")
        
        if yolo_query:
            logger.info(f"✓ 使用yolo_query: {yolo_query}")
        if constraints:
            logger.info(f"✓ 使用constraints: {constraints}（用于后验筛选）")
        
        # 为了向后兼容，同时设置custom_texts
        custom_texts = yolo_query
        
        # 🔥 关键修复：优先使用task.direction_hint（TaskBuilder已设置），确保优先使用方向提示而非随机方向
        direction_hint = task.direction_hint
        logger.debug(f"🔍 从task.direction_hint提取: {direction_hint}")
        if not direction_hint and task_spec:
            # 如果task没有direction_hint，从task_spec中提取（向后兼容）
            if "sub_tasks" in task_spec and len(task_spec["sub_tasks"]) > 0:
                first_subtask = task_spec["sub_tasks"][0]
                direction_hint = first_subtask.get("direction_hint")
                logger.debug(f"🔍 从task_spec.sub_tasks[0]提取: {direction_hint}")
            elif "search_params" in task_spec:
                direction_hint = task_spec["search_params"].get("direction_hint")
                logger.debug(f"🔍 从task_spec.search_params提取: {direction_hint}")
        
        if direction_hint:
            logger.info(f"✓ 使用方向提示: {direction_hint}（优先使用，而非随机方向）")
            # 🔥 关键修复：更新搜索策略的direction_hint，确保优先使用方向提示
            if self.vision_search_executor and self.vision_search_executor.search_strategy:
                self.vision_search_executor.search_strategy.direction_hint = direction_hint
                logger.info(f"✓ 已设置搜索策略方向提示: {direction_hint}")
        else:
            logger.info("⚠️  无方向提示，将使用随机搜索方向")
            logger.debug(f"🔍 task对象: id={task.id}, direction_hint={task.direction_hint}, task_spec={task_spec is not None}")
        
        # 🔧 关键修复：SEARCH 只负责找，不传 action
        # 后续的 APPROACH / INSPECT 由 TaskBuilder 或 LLM 根据搜索结果决定
        # 
        # 设计原则：
        # - SEARCH 的职责：找目标，返回位置和置信度
        # - 不负责：执行 inspect / take_photo 等动作
        # - 这些动作应该由独立的 INSPECT / TAKE_PHOTO 任务完成
        #
        # 注意：当前 search_for_target 接口仍需要 action 参数（向后兼容）
        # 理想情况下，SEARCH 任务不应该有 action，但为了兼容现有代码，暂时传 None
        # 如果 search_for_target 支持 action=None 时只搜索不执行，则传 None
        # 否则需要后续修改 search_for_target 接口
        found, target_pos = self.vision_search_executor.search_for_target(
            semantic_target=task.semantic_target,
            start_position=None,  # 使用当前位置
            max_search_time=300.0,
            max_search_waypoints=20,
            approach_distance=task.expected_range[1] if task.expected_range else 5.0,
            action=None,  # ✅ SEARCH 不决定 action，只负责找（理想情况）
            action_context={"task_id": task.id, "task_level": task.task_level},
            custom_texts=custom_texts  # 🔧 YOLO-World集成：传递custom_texts
        )
        
        result = {
            "found": found,
            "target_position": target_pos,
            "semantic_target": task.semantic_target
        }
        
        # 如果找到，记录位置信息（供后续任务使用）
        if found and target_pos:
            result["confidence"] = "high"  # 可以从 search_for_target 返回中提取
            logger.info(f"SEARCH 任务完成：找到目标 {task.semantic_target} 在 {target_pos}")
            
            # ⭐ Runtime Task Expansion：SEARCH 成功后自动生成后续任务
            # 🔧 Step 1 验证：启用 expansion，但 run() 不会立即执行新任务
            if self.task_builder:
                self._expand_tasks_from_search_result(task, result)
        else:
            logger.warning(f"SEARCH 任务完成：未找到目标 {task.semantic_target}")
        
        return found, result
    
    def _execute_simple_search(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        步骤6：执行简单搜索任务（直接A→B→C导航，带VLM验证）
        
        简单任务：无anchor/relation，直接搜索目标
        - 起飞后确定方向（已实现）
        - 生成搜索航点
        - 遍历航点，检测目标（带VLM验证）
        - 找到后进入A/B阶段导航
        """
        if not self.vision_search_executor:
            logger.error("视觉搜索执行器未初始化")
            return False, {"error": "视觉搜索执行器未初始化"}
        
        if not task.semantic_target:
            logger.error("搜索任务缺少 semantic_target")
            return False, {"error": "搜索任务缺少 semantic_target"}
        
        # 🔧 YOLO-World集成：优先从task.metadata读取yolo_query（TaskBuilder已设置）
        # 🔥 分层存储：yolo_query用于召回，constraints用于筛选
        yolo_query = task.metadata.get("yolo_query")
        constraints = task.metadata.get("constraints")
        
        # 向后兼容：如果只有custom_texts，使用custom_texts
        if not yolo_query:
            yolo_query = task.metadata.get("custom_texts")
        
        # 🔥 修复：确保task_spec在使用前被初始化
        task_spec = task.metadata.get("task_spec")
        
        if not yolo_query:
            # 回退：从task_spec提取（向后兼容）
            if task_spec:
                from modules.vision.task_spec_parser import extract_detection_texts
                yolo_query = extract_detection_texts(task_spec, task.semantic_target)
                if yolo_query:
                    logger.info(f"从task_spec提取检测文本: {yolo_query}")
        
        if yolo_query:
            logger.info(f"✓ 使用yolo_query: {yolo_query}")
        if constraints:
            logger.info(f"✓ 使用constraints: {constraints}（用于后验筛选）")
        
        # 为了向后兼容，同时设置custom_texts
        custom_texts = yolo_query
        
        # 🔥 关键修复：优先使用task.direction_hint
        direction_hint = task.direction_hint
        if not direction_hint and task_spec:
            if "sub_tasks" in task_spec and len(task_spec["sub_tasks"]) > 0:
                first_subtask = task_spec["sub_tasks"][0]
                direction_hint = first_subtask.get("direction_hint")
            elif "search_params" in task_spec:
                direction_hint = task_spec["search_params"].get("direction_hint")
        
        if direction_hint:
            logger.info(f"✓ 使用方向提示: {direction_hint}")
            if self.vision_search_executor and self.vision_search_executor.search_strategy:
                self.vision_search_executor.search_strategy.direction_hint = direction_hint
        else:
            logger.info("⚠️  无方向提示，将使用随机搜索方向")
        
        # 🔥 使用传入的超时参数，如果没有则使用默认值300秒
        max_search_time = timeout if timeout is not None else 300.0
        
        # 调用现有的search_for_target（已包含early stopping、VLM验证、A/B阶段导航）
        found, target_pos = self.vision_search_executor.search_for_target(
            semantic_target=task.semantic_target,
            start_position=None,
            max_search_time=max_search_time,  # 🔥 使用传入的超时参数
            max_search_waypoints=20,
            approach_distance=task.expected_range[1] if task.expected_range else 5.0,
            action=None,
            action_context={"task_id": task.id, "task_level": task.task_level},
            custom_texts=custom_texts
        )
        
        result = {
            "found": found,
            "target_position": target_pos,
            "semantic_target": task.semantic_target,
            "search_type": "simple"
        }
        
        if found and target_pos:
            result["confidence"] = "high"
            logger.info(f"简单搜索任务完成：找到目标 {task.semantic_target} 在 {target_pos}")
            if self.task_builder:
                self._expand_tasks_from_search_result(task, result)
        else:
            logger.warning(f"简单搜索任务完成：未找到目标 {task.semantic_target}")
        
        return found, result
    
    def _execute_complex_search(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        步骤7：执行复杂搜索任务（两阶段搜索策略）
        
        复杂任务：有anchor/relation，使用两阶段搜索
        - 阶段1：参照物搜索（搜索anchor）
        - 阶段2：目标搜索（在参照物附近搜索目标，基于relation）
        - 找到后进入A/B阶段导航
        
        参考：task/scripts/test_landmark_search.py
        """
        if not self.vision_search_executor:
            logger.error("视觉搜索执行器未初始化")
            return False, {"error": "视觉搜索执行器未初始化"}
        
        if not task.semantic_target:
            logger.error("搜索任务缺少 semantic_target")
            return False, {"error": "搜索任务缺少 semantic_target"}
        
        if not task.anchor:
            logger.error("复杂搜索任务缺少 anchor")
            return False, {"error": "复杂搜索任务缺少 anchor"}
        
        logger.info(f"开始两阶段搜索：目标={task.semantic_target}, 参照物={task.anchor}, 关系={task.relation}")
        
        # 🔧 YOLO-World集成：优先从task.metadata读取yolo_query（TaskBuilder已设置）
        # 🔥 分层存储：yolo_query用于召回，constraints用于筛选
        yolo_query = task.metadata.get("yolo_query")
        constraints = task.metadata.get("constraints")
        
        # 向后兼容：如果只有custom_texts，使用custom_texts
        if not yolo_query:
            yolo_query = task.metadata.get("custom_texts")
        
        if not yolo_query:
            # 回退：从task_spec提取（向后兼容）
            task_spec = task.metadata.get("task_spec")
            if task_spec:
                from modules.vision.task_spec_parser import extract_detection_texts
                yolo_query = extract_detection_texts(task_spec, task.semantic_target)
                if yolo_query:
                    logger.info(f"从task_spec提取检测文本: {yolo_query}")
        
        if yolo_query:
            logger.info(f"✓ 使用yolo_query: {yolo_query}")
        if constraints:
            logger.info(f"✓ 使用constraints: {constraints}（用于后验筛选）")
        
        # 为了向后兼容，同时设置custom_texts
        custom_texts = yolo_query
        
        # 🔥 关键修复：在阶段1（搜索参照物）也设置direction_hint
        # 🔥 优先使用task.direction_hint（TaskBuilder已设置）
        direction_hint = task.direction_hint
        logger.debug(f"🔍 从task.direction_hint提取: {direction_hint}")
        if not direction_hint:
            # 向后兼容：从task_spec提取
            task_spec = task.metadata.get("task_spec")
            if task_spec and "sub_tasks" in task_spec and len(task_spec["sub_tasks"]) > 0:
                first_subtask = task_spec["sub_tasks"][0]
                direction_hint = first_subtask.get("direction_hint")
                logger.debug(f"🔍 从task_spec.sub_tasks[0]提取: {direction_hint}")
        
        if direction_hint and self.vision_search_executor and self.vision_search_executor.search_strategy:
            self.vision_search_executor.search_strategy.direction_hint = direction_hint
            logger.info(f"✓ 阶段1：已设置搜索策略方向提示: {direction_hint}（用于搜索参照物 {task.anchor}）")
        else:
            logger.info(f"⚠️  阶段1：无方向提示，将使用随机搜索方向（搜索参照物 {task.anchor}）")
        
        # 🔥 使用传入的超时参数，如果没有则使用默认值
        # 如果有超时，将时间分配给两个阶段（每个阶段使用 timeout / 2）
        stage1_timeout = (timeout / 2.0) if timeout is not None else 180.0
        
        # 阶段1：参照物搜索
        logger.info(f"阶段1：搜索参照物 {task.anchor}...")
        landmark_found, landmark_pos = self.vision_search_executor.search_for_target(
            semantic_target=task.anchor,
            start_position=None,
            max_search_time=stage1_timeout,  # 🔥 使用传入的超时参数
            max_search_waypoints=15,
            approach_distance=20.0,  # 参照物不需要太近
            action=None,
            action_context={"task_id": task.id, "task_level": "A", "is_landmark": True},
            custom_texts=None  # 参照物使用默认检测文本
        )
        
        if not landmark_found or not landmark_pos:
            logger.warning(f"阶段1失败：未找到参照物 {task.anchor}")
            return False, {
                "error": f"未找到参照物 {task.anchor}",
                "search_type": "complex",
                "stage": 1
            }
        
        logger.info(f"✓ 阶段1成功：找到参照物 {task.anchor} 在 {landmark_pos}")
        
        # 阶段2：目标搜索（在参照物附近，基于relation）
        logger.info(f"阶段2：在参照物附近搜索目标 {task.semantic_target}（关系: {task.relation}）...")
        
        # 🔥 步骤7完善：根据relation优化搜索方向
        # 根据relation设置direction_hint，优化搜索方向
        target_direction_hint = None
        if task.relation == "in_front_of":
            # 在参照物前方搜索：使用"ahead"方向提示
            target_direction_hint = "ahead"
            logger.info("关系为'in_front_of'，设置方向提示为'ahead'（参照物前方）")
        elif task.relation == "behind":
            # 在参照物后方搜索：使用"behind"方向提示
            target_direction_hint = "behind"
            logger.info("关系为'behind'，设置方向提示为'behind'（参照物后方）")
        elif task.relation == "near":
            # 在参照物附近搜索：不设置方向提示（全方向搜索）
            logger.info("关系为'near'，不设置方向提示（全方向搜索）")
        else:
            # 其他关系：默认使用"ahead"
            target_direction_hint = "ahead"
            logger.info(f"关系为'{task.relation}'，默认使用方向提示'ahead'")
        
        # 🔥 设置搜索策略的方向提示（如果提供了）
        if target_direction_hint and self.vision_search_executor and self.vision_search_executor.search_strategy:
            self.vision_search_executor.search_strategy.direction_hint = target_direction_hint
            logger.info(f"✓ 已设置搜索策略方向提示: {target_direction_hint}")
        
        # 🔥 计算阶段2的剩余超时时间
        stage2_timeout = (timeout / 2.0) if timeout is not None else 180.0
        
        # 在参照物附近搜索目标
        target_found, target_pos = self.vision_search_executor.search_for_target(
            semantic_target=task.semantic_target,
            start_position=landmark_pos,  # 从参照物位置开始搜索
            max_search_time=stage2_timeout,  # 🔥 使用传入的超时参数
            max_search_waypoints=15,
            approach_distance=task.expected_range[1] if task.expected_range else 5.0,
            action=None,
            action_context={
                "task_id": task.id,
                "task_level": "B",
                "landmark_pos": landmark_pos,
                "relation": task.relation
            },
            custom_texts=custom_texts
        )
        
        if not target_found or not target_pos:
            logger.warning(f"阶段2失败：未找到目标 {task.semantic_target}")
            return False, {
                "error": f"未找到目标 {task.semantic_target}",
                "search_type": "complex",
                "stage": 2,
                "landmark_pos": landmark_pos
            }
        
        logger.info(f"✓ 阶段2成功：找到目标 {task.semantic_target} 在 {target_pos}")
        
        result = {
            "found": True,
            "target_position": target_pos,
            "semantic_target": task.semantic_target,
            "search_type": "complex",
            "landmark_pos": landmark_pos,
            "relation": task.relation,
            "confidence": "high"
        }
        
        logger.info(f"复杂搜索任务完成：找到目标 {task.semantic_target} 在 {target_pos}（参照物: {task.anchor} 在 {landmark_pos}）")
        
        if self.task_builder:
            self._expand_tasks_from_search_result(task, result)
        
        return True, result
    
    def _expand_tasks_from_search_result(self, search_task: Task, search_result: Dict[str, Any]):
        """
        Runtime Task Expansion：根据搜索结果生成后续任务
        
        这是 TaskManager ↔ TaskBuilder 的 runtime 接口
        
        设计原则：
        - TaskManager 负责：调度、状态管理
        - TaskBuilder 负责：任务构建、依赖关系
        - 接口职责：SEARCH 成功后，自动生成 APPROACH + INSPECT
        
        这是系统最亮的点：adaptive task graph expansion
        """
        if not self.task_builder:
            logger.debug("TaskBuilder 未初始化，跳过 runtime task expansion")
            return
        
        if not search_result.get("found"):
            logger.debug("搜索未找到目标，不进行 task expansion")
            return
        
        # 调用 TaskBuilder 生成后续任务
        new_tasks = self.task_builder.build_tasks_from_search_result(
            search_task=search_task,
            search_result=search_result
        )
        
        if not new_tasks:
            logger.info("TaskBuilder 未生成后续任务")
            return
        
        # 将生成的任务添加到队列
        added_count = self.add_tasks(new_tasks)
        logger.info(f"⭐ Runtime Task Expansion: SEARCH 成功后生成 {added_count} 个后续任务")
        
        # 记录 expansion 信息（用于调试和论文）
        search_task.metadata["runtime_expansion"] = {
            "triggered": True,
            "generated_tasks": [t.id for t in new_tasks],
            "timestamp": search_result.get("timestamp")
        }
    
    def _execute_approach(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """执行靠近任务"""
        if not self.avoidance_planner:
            logger.error("避障规划器未初始化")
            return False, {"error": "避障规划器未初始化"}
        
        if not task.goal_position:
            logger.error("靠近任务缺少 goal_position")
            return False, {"error": "靠近任务缺少 goal_position"}
        
        # 🔥 修复：收紧APPROACH阶段的到达阈值，防止飞过目标
        # expected_range[0] 是5.0m（太宽松），改为2.0m（更精确）
        # 如果距离已经很近（<3m），使用更严格的阈值1.5m
        arrival_threshold = 2.0  # 默认2.0m
        if task.expected_range:
            # 如果expected_range[0] < 3.0，说明已经很近了，使用更严格的阈值
            if task.expected_range[0] < 3.0:
                arrival_threshold = 1.5
            else:
                # 否则使用2.0m（比expected_range[0]更严格）
                arrival_threshold = 2.0
        
            # 🔥 关键修复：根据距离选择导航模式
            # 获取当前位置，计算距离
            distance = None  # 🔥 修复：初始化distance，防止UnboundLocalError
            nav_mode = "auto"  # 默认auto模式
            allow_c_stage = True  # 🔥 APPROACH阶段允许C阶段，因为需要精确接近目标进行检查

            try:
                current_pos = self.avoidance_planner.api.get_position()
                if current_pos and task.goal_position:
                    distance = np.linalg.norm(np.array(current_pos[:2]) - np.array(task.goal_position[:2]))
                    logger.info(f"APPROACH阶段：目标位置={task.goal_position}, 当前距离={distance:.1f}m, 到达阈值={arrival_threshold}m")
                    logger.info(f"  ✓ APPROACH阶段：允许C阶段（需要精确接近目标进行检查任务）")
                else:
                    logger.info(f"APPROACH阶段：目标位置={task.goal_position}, 到达阈值={arrival_threshold}m（无法获取距离，使用auto模式）")
            except Exception as e:
                logger.warning(f"无法计算距离: {e}，使用auto模式")
        
        # 🔥 优化：分段导航 + 实时位置更新
        # 如果距离较远（>10m），使用分段导航，每段完成后重新检测并更新位置
        # 如果距离较近（<10m），直接导航到目标（进入C阶段视觉伺服）
        success = False
        current_goal = task.goal_position
        max_segments = 5  # 最多分5段
        segment_distance = 10.0  # 每段10m
        
        # 🔥 修复：如果distance为None（无法获取位置），直接进入C阶段（假设已经足够近）
        if distance is None:
            logger.warning("⚠️ 无法获取距离（IOLoop死锁），直接进入C阶段（假设已足够近）")
            # 直接导航到目标，进入C阶段
            task_spec = task.metadata.get("task_spec") if hasattr(task, 'metadata') and task.metadata else None
            custom_texts = task_spec.get('custom_texts') if task_spec else None
            semantic_target = task.semantic_target or task.target
            
            # 🔥 P0修复：使用TransitionController（新设计）
            from modules.avoidance.transition_controller import TransitionController
            from modules.avoidance.hierarchical_navigator import HierarchicalNavigator
            from modules.avoidance.b_to_c_transition import BToCTransitionState
            
            detector_facade = self.vision_search_executor.detector_facade if self.vision_search_executor and hasattr(self.vision_search_executor, 'detector_facade') else None
            
            if detector_facade:
                # 使用TransitionController
                transition_controller = TransitionController(
                    api=self.avoidance_planner.api,
                    detector_facade=detector_facade
                )
                
                snapshot = transition_controller.execute_transition(
                    semantic_target=semantic_target,
                    target_position_estimate=task.goal_position,
                    custom_texts=custom_texts,
                    task_description=task.type.value if task.type else "approach",
                    evidence_target=task.evidence_target,
                    task_intent=task.task_intent,
                    recommended_height=task.recommended_height  # 🔥 使用LLM推荐的高度
                )
                
                if snapshot:
                    logger.info("✓ B->C过渡成功，进入C阶段")
                    # 转换为BToCTransitionState（向后兼容）
                    transition_state = BToCTransitionState(
                        target_bbox=snapshot.target_bbox,
                        best_view=snapshot.best_view,
                        target_position_estimate=snapshot.target_position_estimate,
                        detection_confidence=snapshot.detection_confidence,
                        area_ratio=snapshot.area_ratio,
                        current_position=snapshot.current_position,
                        current_yaw=snapshot.current_yaw,
                        current_height=snapshot.current_height,
                        semantic_target=snapshot.semantic_target,
                        task_description=snapshot.task_description,
                        custom_texts=snapshot.custom_texts
                    )
                    
                    navigator = HierarchicalNavigator(
                        api=self.avoidance_planner.api,
                        avoidance=self.avoidance_planner.minimal_avoidance,
                        config=self.avoidance_planner.config
                    )
                    # 🔥 获取detector_facade和custom_texts
                    detector_facade = self.avoidance_planner.detector_facade if hasattr(self.avoidance_planner, 'detector_facade') else None
                    success = navigator._execute_phase_c(
                        goal=np.array(task.goal_position),
                        overall_timeout=20.0,
                        start_time=time.time(),
                        transition_state=transition_state,
                        detector_facade=detector_facade,
                        semantic_target=task.semantic_target,
                        custom_texts=custom_texts,
                        task_description=task.type.value if task.type else "approach"
                    )
                else:
                    logger.warning("⚠️ B->C过渡失败（Gate未通过），使用直接导航")
                    success = self.avoidance_planner.move_to_goal_with_avoidance(
                        goal_pos=task.goal_position,
                        max_speed=2.0,
                        arrival_threshold=arrival_threshold,
                        timeout=20.0,
                        mode=nav_mode,
                        allow_c_stage=False,  # 🔥 APPROACH阶段禁用C阶段
                        detector_facade=detector_facade,
                        semantic_target=semantic_target,
                        custom_texts=custom_texts,
                        task_description=task.type.value if task.type else "approach"
                    )
            else:
                # 没有检测器，使用直接导航
                logger.warning("⚠️ 没有检测器，使用直接导航")
                success = self.avoidance_planner.move_to_goal_with_avoidance(
                    goal_pos=task.goal_position,
                    max_speed=2.0,
                    arrival_threshold=arrival_threshold,
                    timeout=20.0,
                    mode=nav_mode,
                    allow_c_stage=False,  # 🔥 APPROACH阶段禁用C阶段
                    detector_facade=None,
                    semantic_target=semantic_target,
                    custom_texts=custom_texts,
                    task_description=task.type.value if task.type else "approach"
                )
            
            return success, {"distance": None, "method": "direct_c_stage"}
        
        if distance > 10.0:  # 🔥 从15m降低到10m（C阶段视觉伺服需要更近距离）
            logger.info(f"🔍 距离较远（{distance:.1f}m > 10m），使用分段导航 + 实时位置更新")
            
            for segment_idx in range(max_segments):
                # 计算当前段的目标位置
                current_pos = self.avoidance_planner.api.get_position()
                if not current_pos:
                    logger.warning("无法获取当前位置，使用原始目标位置")
                    break
                
                current_pos_array = np.array(current_pos[:2])
                goal_pos_array = np.array(current_goal[:2])
                remaining_dist = np.linalg.norm(goal_pos_array - current_pos_array)
                
                if remaining_dist <= arrival_threshold:
                    logger.info(f"✓ 已到达目标位置（剩余距离: {remaining_dist:.1f}m）")
                    success = True
                    break
                
                # 计算本段的目标位置（向目标方向前进segment_distance）
                direction = (goal_pos_array - current_pos_array) / max(remaining_dist, 0.1)
                segment_goal_2d = current_pos_array + direction * min(segment_distance, remaining_dist)
                segment_goal = (float(segment_goal_2d[0]), float(segment_goal_2d[1]), current_goal[2])
                
                logger.info(f"📍 分段 {segment_idx+1}/{max_segments}: 导航到 {segment_goal} (剩余距离: {remaining_dist:.1f}m)")
                
                # 导航到本段目标
                # 🔥 修复：Task对象使用metadata存储task_spec
                task_spec = task.metadata.get("task_spec") if hasattr(task, 'metadata') and task.metadata else None
                custom_texts = task_spec.get('custom_texts') if task_spec else None
                semantic_target = task.semantic_target or task.target
                segment_success = self.avoidance_planner.move_to_goal_with_avoidance(
                    goal_pos=segment_goal,
                    max_speed=3.5,
                    arrival_threshold=2.0,  # 本段使用2m阈值
                    timeout=15.0,
                    mode=nav_mode,
                    allow_c_stage=allow_c_stage,  # 🔥 传递C阶段禁用标志
                    detector_facade=self.vision_search_executor.detector_facade if self.vision_search_executor and hasattr(self.vision_search_executor, 'detector_facade') else None,
                    semantic_target=semantic_target,
                    custom_texts=custom_texts,
                    task_description=task.type.value if task.type else "inspect"
                )
                
                if not segment_success:
                    logger.warning(f"⚠️ 分段 {segment_idx+1} 导航失败，继续尝试")
                
                # 🔥 关键优化：本段完成后，重新检测目标并更新位置
                if self.vision_search_executor:
                    try:
                        # 🔥 修复：Task对象使用metadata存储task_spec
                        task_spec = task.metadata.get("task_spec") if hasattr(task, 'metadata') and task.metadata else None
                        custom_texts = task_spec.get('custom_texts') if task_spec else None
                        semantic_target = task.semantic_target or task.target
                        
                        logger.info(f"🔍 分段 {segment_idx+1} 完成后，重新检测目标...")
                        detection_result = self.vision_search_executor._detect_at_waypoint(
                            semantic_target=semantic_target,
                            multi_frame=2,  # 2帧检测，快速响应
                            frame_interval=0.1,
                            custom_texts=custom_texts
                        )
                        
                        if detection_result:
                            # 重新估计目标位置
                            current_pos_for_est = self.avoidance_planner.api.get_position()
                            if current_pos_for_est:
                                updated_position = self.vision_search_executor._estimate_target_position(
                                    detection_result,
                                    current_pos_for_est
                                )
                                
                                if updated_position:
                                    # 检查位置更新是否显著（>2m）
                                    pos_diff = np.linalg.norm(np.array(updated_position[:2]) - np.array(current_goal[:2]))
                                    if pos_diff > 2.0:
                                        logger.info(f"✓ 检测到目标，更新位置: {current_goal} → {updated_position} (差异: {pos_diff:.1f}m)")
                                        current_goal = updated_position
                                    else:
                                        logger.info(f"✓ 检测到目标，位置更新较小 (差异: {pos_diff:.1f}m)，继续使用原目标")
                        else:
                            logger.debug(f"分段 {segment_idx+1} 完成后未检测到目标，继续使用原目标位置")
                    except Exception as e:
                        logger.warning(f"分段 {segment_idx+1} 重新检测失败: {e}，继续使用原目标位置")
                
                # 如果已经接近目标，提前结束
                current_pos_after = self.avoidance_planner.api.get_position()
                if current_pos_after:
                    remaining_dist_after = np.linalg.norm(np.array(current_pos_after[:2]) - np.array(current_goal[:2]))
                    if remaining_dist_after <= arrival_threshold:
                        logger.info(f"✓ 已到达目标位置（剩余距离: {remaining_dist_after:.1f}m）")
                        success = True
                        break
        else:
            # 距离较近，使用auto模式，会自动进入B→C转换流程
            # 🔥 关键：C阶段触发条件基于B→C转换准备的结果（area_ratio > 0.0003），不是固定的10m
            logger.info(f"📍 距离较近（{distance:.1f}m <= 10m），使用auto模式，将根据B→C转换准备结果决定是否进入C阶段")
            # 🔥 修复：Task对象使用metadata存储task_spec
            task_spec = task.metadata.get("task_spec") if hasattr(task, 'metadata') and task.metadata else None
            custom_texts = task_spec.get('custom_texts') if task_spec else None
            semantic_target = task.semantic_target or task.target
            success = self.avoidance_planner.move_to_goal_with_avoidance(
                goal_pos=current_goal,
                max_speed=3.5,
                arrival_threshold=arrival_threshold,
                timeout=30.0,
                mode="auto",  # 使用auto模式，但禁用C阶段
                allow_c_stage=False,  # 🔥 APPROACH阶段禁用C阶段
                detector_facade=self.vision_search_executor.detector_facade if self.vision_search_executor and hasattr(self.vision_search_executor, 'detector_facade') else None,
                semantic_target=semantic_target,
                custom_texts=custom_texts,
                task_description=task.type.value if task.type else "inspect"
            )
        
        # 🔥 关键修复：APPROACH阶段到达估计位置后，重新检测目标验证
        # 这是为了解决"失去了精准的目标"的问题：估计位置可能不准确，需要视觉验证
        verified_position = None
        target_detected = False
        
        if success:
            logger.info("✓ APPROACH阶段到达估计位置，重新检测目标验证...")
            
            # 重新检测目标，验证是否真的在目标附近
            if self.vision_search_executor:
                try:
                    # 获取检测文本
                    # 🔥 修复：Task对象使用metadata存储task_spec
                    task_spec = task.metadata.get("task_spec") if hasattr(task, 'metadata') and task.metadata else None
                    custom_texts = task_spec.get('custom_texts') if task_spec else None
                    semantic_target = task.semantic_target or task.target
                    
                    # 重新检测目标
                    detection_result = self.vision_search_executor._detect_at_waypoint(
                        semantic_target=semantic_target,
                        multi_frame=3,  # 多帧检测，提高可靠性
                        frame_interval=0.1,
                        custom_texts=custom_texts
                    )
                    
                    if detection_result:
                        # ✅ 检测到目标，说明真的在目标附近
                        logger.info("✓ APPROACH阶段验证成功：检测到目标")
                        target_detected = True
                        
                        # 重新估计更精确的位置（基于更近的距离和更准确的检测）
                        current_pos = self.avoidance_planner.api.get_position()
                        if current_pos:
                            # 🔥 添加超时保护，防止_estimate_target_position卡住
                            import threading
                            verified_position = None
                            estimation_error = None
                            
                            def estimate_with_timeout():
                                nonlocal verified_position, estimation_error
                                try:
                                    verified_position = self.vision_search_executor._estimate_target_position(
                                        detection_result,
                                        current_pos
                                    )
                                except Exception as e:
                                    estimation_error = e
                                    logger.error(f"位置估计异常: {e}")
                            
                            estimation_thread = threading.Thread(target=estimate_with_timeout, daemon=True)
                            estimation_thread.start()
                            estimation_thread.join(timeout=10.0)  # 10秒超时
                            
                            if estimation_thread.is_alive():
                                logger.warning("⚠️ 位置估计超时（10秒），跳过重新估计")
                                verified_position = None
                            elif estimation_error:
                                logger.warning(f"⚠️ 位置估计失败: {estimation_error}")
                                verified_position = None
                            
                            if verified_position:
                                logger.info(f"✓ 重新估计目标位置: {verified_position}")
                                
                                # 🔥 关键优化：如果重新估计的位置与原始估计位置差异较大（>2m），
                                # 说明原始估计不准确，记录警告
                                original_pos = np.array(task.goal_position)
                                verified_pos = np.array(verified_position)
                                position_diff = np.linalg.norm(verified_pos[:2] - original_pos[:2])
                                
                                if position_diff > 2.0:
                                    logger.warning(f"⚠️ 重新估计位置与原始估计差异较大: {position_diff:.2f}m")
                                    logger.warning(f"   原始估计: {task.goal_position}")
                                    logger.warning(f"   重新估计: {verified_position}")
                                    logger.warning("   建议：原始位置估计可能不准确，但已检测到目标，继续执行")
                                else:
                                    logger.info(f"✓ 重新估计位置与原始估计一致（差异: {position_diff:.2f}m）")
                            else:
                                logger.warning("⚠️ 重新估计目标位置失败")
                        else:
                            logger.warning("⚠️ 无法获取当前位置，跳过重新估计")
                    else:
                        # ❌ 未检测到目标，说明估计位置可能偏差较大
                        logger.warning("⚠️ APPROACH阶段验证失败：未检测到目标，估计位置可能偏差较大")
                        logger.warning(f"   原始估计位置: {task.goal_position}")
                        logger.warning("   建议：可能需要重新搜索或调整搜索策略")
                except Exception as e:
                    logger.error(f"⚠️ APPROACH阶段验证过程出错: {e}，继续执行")
            else:
                logger.warning("⚠️ 视觉搜索执行器未初始化，跳过目标验证")
            
            # 无论验证结果如何，都执行悬停
            logger.info("✓ APPROACH阶段完成，开始悬停...")
            try:
                # 方法1：使用AirSim的hover命令
                hover_future = self.avoidance_planner.api.hover()
                if hover_future:
                    safe_wait_future(hover_future, timeout_sec=2.0)
                    logger.info("✓ 悬停成功（使用hover命令）")
                else:
                    # 方法2：发送零速度命令作为备份
                    self.avoidance_planner.api.move_by_velocity(0.0, 0.0, 0.0, duration=2.0)
                    logger.info("✓ 悬停成功（使用零速度命令）")
            except Exception as e:
                # 方法3：如果hover失败，使用零速度命令
                try:
                    self.avoidance_planner.api.move_by_velocity(0.0, 0.0, 0.0, duration=2.0)
                    logger.info(f"✓ 悬停成功（hover失败，使用零速度命令备份: {e}）")
                except Exception as e2:
                    logger.warning(f"⚠️ 悬停失败: {e2}")
        
        # 构建返回结果，包含验证信息
        result = {
            "reached": success,
            "goal_position": task.goal_position,
            "verified_position": verified_position,  # 重新估计的位置（如果检测到目标）
            "target_detected": target_detected,  # 是否检测到目标
            "verification_success": target_detected,  # 验证是否成功
            "hovered": success  # 标记是否已悬停
        }
        
        return success, result
    
    def _execute_inspect(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """执行检查任务"""
        if not self.action_executor:
            logger.error("动作执行器未初始化")
            return False, {"error": "动作执行器未初始化"}
        
        if not task.goal_position:
            logger.error("检查任务缺少 goal_position")
            return False, {"error": "检查任务缺少 goal_position"}
        
        # 🔧 YOLO-World集成：优先从task.metadata读取yolo_query（TaskBuilder已设置）
        # 🔥 分层存储：yolo_query用于召回，constraints用于筛选
        yolo_query = task.metadata.get("yolo_query")
        constraints = task.metadata.get("constraints")
        
        # 向后兼容：如果只有custom_texts，使用custom_texts
        if not yolo_query:
            yolo_query = task.metadata.get("custom_texts")
        
        if not yolo_query:
            # 回退：从task_spec提取（向后兼容）
            task_spec = task.metadata.get("task_spec")
            if task_spec:
                from modules.vision.task_spec_parser import extract_detection_texts
                yolo_query = extract_detection_texts(task_spec, task.semantic_target)
                if yolo_query:
                    logger.info(f"从task_spec提取检测文本: {yolo_query}")
        
        if yolo_query:
            logger.info(f"✓ 使用yolo_query: {yolo_query}")
        if constraints:
            logger.info(f"✓ 使用constraints: {constraints}（用于后验筛选）")
        
        # 为了向后兼容，同时设置custom_texts
        custom_texts = yolo_query
        
        # 🔧 添加开关：关闭C阶段（只测试A/B阶段）
        disable_c_stage = task.metadata.get("disable_c_stage", False)
        if disable_c_stage:
            logger.info("⚠️ C阶段已禁用，跳过INSPECT任务（仅测试A/B阶段）")
            return True, {"skipped": True, "reason": "C阶段已禁用"}
        
        # 🔥 新架构：传递三层目标结构给C阶段
        result = self.action_executor.execute(
            action="inspect",
            target_pos=task.goal_position,
            context={
                "task_id": task.id,
                # 🔥 新架构：三层目标结构
                "anchor": task.anchor,  # A阶段目标：参照物（如果有）
                "semantic_target": task.semantic_target,  # B阶段目标：目标整体
                "evidence_target": task.evidence_target,  # C阶段目标：局部
                "task_intent": task.task_intent,  # 任务意图
                "expected_value": task.metadata.get("expected_value"),  # 🔥 期望值（如"123456"用于车牌验证）
                "vlm_question": task.vlm_question,  # 🔥 最终要问VLM的问题
                "answer_type": task.answer_type,  # 🔥 VLM答案类型
                "custom_texts": custom_texts,  # 🔧 YOLO-World集成
                "task_spec": task_spec  # 传递task_spec用于fallback
            }
        )
        
        success = result.get("success", False)
        return success, result
    
    def _execute_check_occupancy(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """执行检查占用任务"""
        if not self.action_executor:
            logger.error("动作执行器未初始化")
            return False, {"error": "动作执行器未初始化"}
        
        if not task.goal_position:
            logger.error("检查占用任务缺少 goal_position")
            return False, {"error": "检查占用任务缺少 goal_position"}
        
        # 调用现有的 execute
        result = self.action_executor.execute(
            action="check_occupancy",
            target_pos=task.goal_position,
            context={"task_id": task.id, "semantic_target": task.semantic_target}
        )
        
        success = result.get("success", False)
        return success, result
    
    def _execute_take_photo(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """执行拍照任务"""
        if not self.action_executor:
            logger.error("动作执行器未初始化")
            return False, {"error": "动作执行器未初始化"}
        
        if not task.goal_position:
            logger.error("拍照任务缺少 goal_position")
            return False, {"error": "拍照任务缺少 goal_position"}
        
        # 调用现有的 execute
        result = self.action_executor.execute(
            action="take_photo",
            target_pos=task.goal_position,
            context={"task_id": task.id, "semantic_target": task.semantic_target}
        )
        
        success = result.get("success", False)
        return success, result
    
    def _execute_navigation(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """执行坐标导航任务"""
        if not self.avoidance_planner:
            logger.error("避障规划器未初始化")
            return False, {"error": "避障规划器未初始化"}
        
        if not task.goal_position:
            logger.error("导航任务缺少 goal_position")
            return False, {"error": "导航任务缺少 goal_position"}
        
        # 调用现有的 move_to_goal_with_avoidance
        success = self.avoidance_planner.move_to_goal_with_avoidance(
            goal_pos=task.goal_position,
            max_speed=3.5,
            arrival_threshold=2.0,
            timeout=30.0,
            mode="auto"
        )
        
        result = {
            "reached": success,
            "goal_position": task.goal_position
        }
        
        return success, result
    
    def _execute_return(self, task: Task, timeout: Optional[float] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """执行返回任务"""
        if not self.avoidance_planner:
            logger.error("避障规划器未初始化")
            return False, {"error": "避障规划器未初始化"}
        
        if not task.goal_position:
            logger.error("返回任务缺少 goal_position")
            return False, {"error": "返回任务缺少 goal_position"}
        
        # 调用现有的 move_to_goal_with_avoidance
        success = self.avoidance_planner.move_to_goal_with_avoidance(
            goal_pos=task.goal_position,
            max_speed=3.5,
            arrival_threshold=2.0,
            timeout=30.0,
            mode="auto"
        )
        
        result = {
            "reached": success,
            "goal_position": task.goal_position
        }
        
        return success, result
    
    def run(self, max_iterations: Optional[int] = None, stop_after_expansion: bool = False, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        运行任务管理器（执行所有就绪的任务）
        
        Args:
            max_iterations: 最大迭代次数（None表示执行所有任务）
            stop_after_expansion: Step 1 验证用 - 如果任务扩展后立即停止（不执行新任务）
            timeout: 超时时间（秒），如果指定，在超时后停止执行
        
        Returns:
            执行结果统计
        """
        iteration = 0
        initial_queue_size = len(self.task_queue)
        completed_count = 0
        failed_count = 0
        start_time = time.time() if timeout else None
        
        logger.info(f"开始执行任务队列，共 {initial_queue_size} 个任务")
        
        while True:
            # 🔥 检查超时
            if timeout and start_time:
                elapsed = time.time() - start_time
                if elapsed >= timeout:
                    logger.warning(f"⏰ 任务执行超时（{elapsed:.2f}秒 >= {timeout}秒），停止执行")
                    break
            
            # 检查是否达到最大迭代次数
            if max_iterations and iteration >= max_iterations:
                logger.info(f"达到最大迭代次数 {max_iterations}，停止执行")
                break
            
            # 获取下一个任务
            next_task = self.get_next_task()
            if not next_task:
                # 没有就绪的任务了
                if all(t.status in [TaskStatus.SUCCESS, TaskStatus.FAILED, TaskStatus.CANCELLED] 
                       for t in self.task_queue):
                    logger.info("所有任务已完成")
                    break
                else:
                    logger.warning("没有就绪的任务，但仍有未完成的任务（可能有依赖问题）")
                    break
            
            # 记录执行前的队列大小
            queue_size_before = len(self.task_queue)
            
            # 🔥 在执行任务前再次检查超时
            if timeout and start_time:
                elapsed = time.time() - start_time
                if elapsed >= timeout:
                    logger.warning(f"⏰ 任务执行超时（{elapsed:.2f}秒 >= {timeout}秒），停止执行")
                    break
            
            # 🔥 计算剩余超时时间，传递给execute_task
            remaining_timeout = None
            if timeout and start_time:
                elapsed = time.time() - start_time
                remaining_timeout = max(0.0, timeout - elapsed)
                if remaining_timeout <= 0:
                    logger.warning(f"⏰ 剩余超时时间为0，跳过任务执行")
                    break
            
            # 执行任务（传递剩余超时时间）
            success, result = self.execute_task(next_task, timeout=remaining_timeout)
            
            if success:
                completed_count += 1
            else:
                failed_count += 1
            
            # 迭代计数（在执行任务之后）
            iteration += 1
            
            # 🔧 Step 1 验证：如果任务扩展了（队列大小增加），立即停止
            if stop_after_expansion:
                queue_size_after = len(self.task_queue)
                if queue_size_after > queue_size_before:
                    logger.info(f"Step 1: 检测到任务扩展（队列从 {queue_size_before} 增加到 {queue_size_after}），立即停止")
                    break
        
        # 统计结果
        stats = {
            "total_tasks": initial_queue_size,
            "completed": completed_count,
            "failed": failed_count,
            "pending": sum(1 for t in self.task_queue if t.status == TaskStatus.PENDING),
            "queue_size_after": len(self.task_queue),
            "iterations": iteration
        }
        
        logger.info(f"任务执行完成: {stats}")
        return stats
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取任务管理器状态
        
        Returns:
            状态字典
        """
        return {
            "queue_size": len(self.task_queue),
            "completed_count": len(self.completed_task_ids),
            "current_task": self.current_task.id if self.current_task else None,
            "ready_tasks": [t.id for t in self.get_ready_tasks()],
            "task_statuses": {
                t.id: t.status.value for t in self.task_queue
            }
        }

