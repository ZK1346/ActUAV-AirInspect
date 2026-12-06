"""
任务定义模块
显式定义任务结构，让逻辑更清晰
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum


class TaskType(Enum):
    """任务类型"""
    SEARCH = "search"           # 视觉搜索
    APPROACH = "approach"       # 靠近目标
    INSPECT = "inspect"         # 检查目标
    CHECK_OCCUPANCY = "check_occupancy"  # 检查占用
    TAKE_PHOTO = "take_photo"   # 拍照
    RETURN = "return"          # 返回
    NAVIGATION = "navigation"   # 坐标导航


class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"    # 等待执行
    RUNNING = "running"    # 执行中
    SUCCESS = "success"    # 成功
    FAILED = "failed"      # 失败
    CANCELLED = "cancelled"  # 已取消


@dataclass
class Task:
    """
    任务定义
    
    显式表示一个任务的所有信息，让逻辑更清晰
    """
    # 基础信息
    id: str                          # 任务ID（唯一标识）
    type: TaskType                   # 任务类型
    
    # 目标信息（三层结构：A=参照物，B=目标整体，C=局部）
    anchor: Optional[str] = None           # 🔥 A阶段目标：参照物（如 "building", "lake"）
    semantic_target: Optional[str] = None  # 🔥 B阶段目标：目标整体（如 "red_car", "person"）
    evidence_target: Optional[str] = None  # 🔥 C阶段目标：需要识别的局部（如 "license_plate", "left_rear_wheel"）
    task_intent: Optional[str] = None      # 🔥 任务意图（如 "inspect_license_plate", "check_tire"）
    vlm_question: Optional[str] = None    # 🔥 最终要问VLM的问题（如 "车牌号码是否是123456", "垃圾桶有没有满溢出来"）
    answer_type: Optional[str] = None     # 🔥 VLM答案类型（"binary", "ternary", "count", "reasoning", "text"）
    recommended_height: Optional[float] = None  # 🔥 推荐高度（米），用于B→C过渡
    
    # 执行范围
    expected_range: Optional[Tuple[float, float]] = None  # 预期距离范围 (min_m, max_m)
    
    # 状态管理
    status: TaskStatus = TaskStatus.PENDING  # 当前状态
    
    # 依赖关系
    dependencies: List[str] = field(default_factory=list)  # 依赖的任务ID列表
    
    # 阶段语义（用于策略选择）
    task_level: Optional[str] = None  # "A" / "B" / "C" - long-range / mid-range / close-range
    
    # 执行参数（可选）
    action: Optional[str] = None      # 动作（如 "inspect", "take_photo"）
    goal_position: Optional[Tuple[float, float, float]] = None  # 目标位置（坐标导航用）
    direction_hint: Optional[str] = None  # 方向提示（如 "north", "ahead"）
    
    # v2.0新增：语义关系（用于Hard任务）
    relation: Optional[str] = None    # 关系类型：behind | in_front_of | near | opposite | null
    anchor: Optional[str] = None       # 关系锚点（如果有，如 "house", "car"）
    requires_search: bool = False      # 是否需要主动搜索（初始不可见）
    
    # v2.0新增：可见性条件
    visibility_condition: Optional[str] = None  # initially_visible | initially_invisible
    
    # v2.0新增：阶段感知的多视角使用
    active_views: Optional[Dict[str, List[str]]] = None  # {"SEARCH": ["front"], "APPROACH": ["front", "down"], ...}
    
    # 元数据（用于存储额外信息）
    # 约定：metadata["failure_reason"] = "perception_fail | occlusion | navigation_fail"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        # 确保 id 是字符串
        self.id = str(self.id)
        
        # 确保 type 是 TaskType
        if isinstance(self.type, str):
            self.type = TaskType(self.type)
        
        # 确保 status 是 TaskStatus
        if isinstance(self.status, str):
            self.status = TaskStatus(self.status)
        
        # 🔥 确保 semantic_target 是字符串且不为None
        if self.semantic_target is not None:
            if not isinstance(self.semantic_target, str):
                self.semantic_target = str(self.semantic_target)
            self.semantic_target = self.semantic_target.strip()
            if not self.semantic_target:
                self.semantic_target = None
    
    def is_ready(self, completed_task_ids: List[str]) -> bool:
        """
        检查任务是否就绪（所有依赖已完成）
        
        Args:
            completed_task_ids: 已完成的任务ID列表
        
        Returns:
            是否就绪
        """
        if not self.dependencies:
            return True
        return all(dep_id in completed_task_ids for dep_id in self.dependencies)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（用于序列化）"""
        result = {
            "id": self.id,
            "type": self.type.value,
            "semantic_target": self.semantic_target,
            "expected_range": self.expected_range,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "task_level": self.task_level,
            "action": self.action,
            "goal_position": self.goal_position,
            "direction_hint": self.direction_hint,
            "metadata": self.metadata
        }
        # 🔥 新架构：三层目标结构
        if self.anchor is not None:
            result["anchor"] = self.anchor
        if self.evidence_target is not None:
            result["evidence_target"] = self.evidence_target
        if self.task_intent is not None:
            result["task_intent"] = self.task_intent
        if self.vlm_question is not None:
            result["vlm_question"] = self.vlm_question
        if self.answer_type is not None:
            result["answer_type"] = self.answer_type
        if self.recommended_height is not None:
            result["recommended_height"] = self.recommended_height
        # v2.0新增字段
        if self.relation is not None:
            result["relation"] = self.relation
        if self.requires_search:
            result["requires_search"] = self.requires_search
        if self.visibility_condition is not None:
            result["visibility_condition"] = self.visibility_condition
        if self.active_views is not None:
            result["active_views"] = self.active_views
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Task":
        """从字典创建任务"""
        # 提取基础字段
        task_id = data.get("id", "")
        task_type = TaskType(data.get("type", "navigation"))
        
        # 创建任务
        task = cls(
            id=task_id,
            type=task_type,
            anchor=data.get("anchor"),  # 🔥 新架构：A阶段目标
            semantic_target=data.get("semantic_target"),  # 🔥 B阶段目标
            evidence_target=data.get("evidence_target"),  # 🔥 C阶段目标
            task_intent=data.get("task_intent"),  # 🔥 任务意图
            vlm_question=data.get("vlm_question"),  # 🔥 最终要问VLM的问题
            answer_type=data.get("answer_type"),  # 🔥 VLM答案类型
            recommended_height=data.get("recommended_height"),  # 🔥 推荐高度
            expected_range=tuple(data["expected_range"]) if data.get("expected_range") else None,
            status=TaskStatus(data.get("status", "pending")),
            task_level=data.get("task_level"),
            dependencies=data.get("dependencies", []),
            action=data.get("action"),
            goal_position=tuple(data["goal_position"]) if data.get("goal_position") else None,
            direction_hint=data.get("direction_hint"),
            metadata=data.get("metadata", {})
        )
        # v2.0新增字段
        task.relation = data.get("relation")
        task.requires_search = data.get("requires_search", False)
        task.visibility_condition = data.get("visibility_condition")
        task.active_views = data.get("active_views")
        return task
    
    def __repr__(self) -> str:
        """字符串表示"""
        deps_str = f", deps=[{','.join(self.dependencies)}]" if self.dependencies else ""
        target_str = f", target={self.semantic_target}" if self.semantic_target else ""
        relation_str = f", relation={self.relation}@{self.anchor}" if self.relation else ""
        search_str = f", requires_search={self.requires_search}" if self.requires_search else ""
        return f"Task(id={self.id}, type={self.type.value}, status={self.status.value}{target_str}{relation_str}{search_str}{deps_str})"

