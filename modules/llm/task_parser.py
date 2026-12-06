"""
任务解析器
将LLM输出的结构化任务转换为系统可执行的任务。

难度协议（唯一主协议）：
- difficulty_vcr: {"V":"V0|V1","C":"C0|C1","R":"R0|R1"}
- difficulty_bucket: "Vx_Cx_Rx"
"""

import re
from typing import Dict, List, Tuple, Optional, Any
from utils.logger import get_logger
from utils.exceptions import ConfigurationError

logger = get_logger()

# L-T-E：宏观参照物 vs 显微目标（与 natural_language_runner 细粒度词表对齐）
_FINE_GRAINED_PARTS = ("roof", "door", "window", "crack", "edge", "panel")
_MACRO_STRUCTURES = frozenset({"house", "building", "structure", "facade", "home"})
# 中文常见表述 → 统一映射到英文显微类别，供 haystack 扫描
_CN_TO_FINE: Tuple[Tuple[str, str], ...] = (
    ("roof", "屋顶"),
    ("door", "门"),
    ("door", "大门"),
    ("window", "窗"),
    ("window", "窗户"),
    ("crack", "裂缝"),
    ("crack", "裂痕"),
    ("edge", "边缘"),
    ("panel", "板"),
)


class TaskParser:
    """任务解析器"""
    
    def __init__(self):
        """初始化任务解析器"""
        pass
    
    def parse_task(self, llm_output: Dict) -> Dict:
        """
        解析LLM输出的任务结构
        
        Args:
            llm_output: LLM返回的任务结构（可能包含language_meta字段）
        
        Returns:
            解析后的任务字典
        """
        task_type = llm_output.get("task_type", "navigation")
        sub_tasks = llm_output.get("sub_tasks", [])
        estimated_goal_points = llm_output.get("estimated_goal_points", [])
        
        # v2.0新增：解析language_meta字段
        language_meta = llm_output.get("language_meta", {})
        
        # 🔥 新增：一致性校验和修复
        sub_tasks = self._validate_and_fix_sub_tasks(sub_tasks)
        
        # 验证目标点格式
        validated_points = []
        for point in estimated_goal_points:
            if isinstance(point, (list, tuple)) and len(point) >= 3:
                validated_points.append(tuple(point[:3]))
            else:
                logger.warning(f"无效的目标点格式: {point}")
        
        if len(validated_points) == 0:
            requires_vision_search = any(
                bool(isinstance(t, dict) and t.get("requires_vision_search"))
                for t in sub_tasks
            )
            if requires_vision_search:
                logger.info(
                    "[TaskParser] 本任务为视觉搜索，无预设全局目标点，交由 L-T-E 管线处理。"
                )
            else:
                logger.warning("未找到有效的目标点")
        
        result = {
            "task_type": task_type,
            "sub_tasks": sub_tasks,
            "goal_points": validated_points,
            "metadata": {
                "total_sub_tasks": len(sub_tasks),
                "total_waypoints": len(validated_points)
            }
        }

        # V/C/R 难度主协议（兼容旧字段，最终统一产出 difficulty_vcr + difficulty_bucket）
        vcr = self._resolve_difficulty_vcr(llm_output, sub_tasks)
        bucket = f"{vcr['V']}_{vcr['C']}_{vcr['R']}"
        result["difficulty_vcr"] = vcr
        result["difficulty_bucket"] = bucket
        result["metadata"]["difficulty_bucket"] = bucket
        result["metadata"]["difficulty_vcr"] = dict(vcr)
        # 子任务也挂载同一难度标签，便于下游按子任务日志筛选
        for t in sub_tasks:
            if isinstance(t, dict):
                t["difficulty_vcr"] = dict(vcr)
                t["difficulty_bucket"] = bucket
        
        # v2.0新增：添加language_meta信息到结果中
        if language_meta:
            result["language_meta"] = language_meta
            logger.debug(f"解析到language_meta: {language_meta}")
        
        return result

    def _resolve_difficulty_vcr(self, llm_output: Dict, sub_tasks: List[Dict]) -> Dict[str, str]:
        """
        解析顺序：
        1) llm_output.difficulty_vcr（推荐）
        2) llm_output.difficulty 为 dict/字符串（如 V1_C1_R1、L3）
        3) 基于 sub_tasks 启发式推断
        """
        raw_vcr = llm_output.get("difficulty_vcr")
        parsed = self._normalize_vcr(raw_vcr)
        if parsed is not None:
            return parsed

        raw_diff = llm_output.get("difficulty")
        parsed = self._normalize_vcr(raw_diff)
        if parsed is not None:
            return parsed

        inferred = self._infer_vcr_from_sub_tasks(sub_tasks)
        logger.info("[TaskParser] 未提供有效 difficulty_vcr，已启发式推断为 %s_%s_%s", inferred["V"], inferred["C"], inferred["R"])
        return inferred

    def _normalize_vcr(self, value: Any) -> Optional[Dict[str, str]]:
        if value is None:
            return None
        # case 1: {"V":1,"C":0,"R":1} / {"V":"V1","C":"C0","R":"R1"}
        if isinstance(value, dict):
            v = self._coerce_vcr_axis(value.get("V"), axis="V")
            c = self._coerce_vcr_axis(value.get("C"), axis="C")
            r = self._coerce_vcr_axis(value.get("R"), axis="R")
            if v and c and r:
                return {"V": v, "C": c, "R": r}
            return None

        s = str(value).strip().upper()
        if not s:
            return None
        # case 2: "V1_C1_R1" / "V1C1R1"
        m = re.search(r"V\s*([01]).*C\s*([01]).*R\s*([01])", s)
        if m:
            return {"V": f"V{m.group(1)}", "C": f"C{m.group(2)}", "R": f"R{m.group(3)}"}

        # case 3: 兼容旧 L1-L4
        legacy_map = {
            "L1": {"V": "V0", "C": "C0", "R": "R0"},
            "L2": {"V": "V1", "C": "C0", "R": "R0"},
            "L3": {"V": "V1", "C": "C1", "R": "R0"},
            "L4": {"V": "V1", "C": "C1", "R": "R1"},
        }
        if s in legacy_map:
            return dict(legacy_map[s])
        return None

    def _coerce_vcr_axis(self, v: Any, axis: str) -> Optional[str]:
        if v is None:
            return None
        sv = str(v).strip().upper()
        if sv in (f"{axis}0", f"{axis}1"):
            return sv
        if sv in ("0", "1"):
            return f"{axis}{sv}"
        return None

    def _infer_vcr_from_sub_tasks(self, sub_tasks: List[Dict]) -> Dict[str, str]:
        hay_chunks: List[str] = []
        has_relation_nav = False
        for st in sub_tasks:
            if not isinstance(st, dict):
                continue
            rel = st.get("spatial_relation")
            if isinstance(rel, dict):
                rel_name = str(rel.get("relation") or "").lower()
                if rel_name in ("behind", "opposite", "beside", "left", "right", "around"):
                    has_relation_nav = True
            hint = str(st.get("direction_hint") or "").lower()
            if any(k in hint for k in ("behind", "opposite", "right side", "left side", "绕", "后")):
                has_relation_nav = True
            if bool(st.get("requires_vision_search")):
                has_relation_nav = True
            for k in ("goal", "task_intent", "vlm_question", "evidence_target", "semantic_target", "anchor"):
                vv = st.get(k)
                if vv is not None and str(vv).strip():
                    hay_chunks.append(str(vv))
        hay = " ".join(hay_chunks).lower()

        # V：是否需要导航后才见目标/anchor
        v = "V1" if has_relation_nav else "V0"

        # C：证据尺度与观测严苛度
        c_hard_tokens = (
            "ocr", "serial", "plate", "small text", "tiny", "fine", "crack", "weld",
            "screw", "inside", "armrest", "read", "反光", "小字", "细裂纹", "序列号", "内部",
        )
        c = "C1" if any(t in hay for t in c_hard_tokens) else "C0"

        # R：是否组合/比较/条件推理
        r_hard_tokens = (
            "both", "compare", "consistent", "within radius", "in radius", "and", "or",
            "是否都", "比较", "一致", "半径", "同时", "且",
        )
        r = "R1" if any(t in hay for t in r_hard_tokens) else "R0"

        return {"V": v, "C": c, "R": r}
    
    def _validate_and_fix_sub_tasks(self, sub_tasks: List[Dict]) -> List[Dict]:
        """
        🔥 一致性校验和规范化：确保action/task_intent一致，并分离yolo_query和constraints
        
        规则：
        1. 如果task_intent包含license_plate/ocr/count/compare/verify，action必须是"inspect"
        2. 如果task_intent是verify_*，必须确保expected_value存在
        3. 如果task_intent是check_occupancy，action可以是"check_occupancy"
        4. 规范化yolo_query和constraints：从attributes提取constraints，生成简洁的yolo_query
        """
        fixed_tasks = []
        
        for task in sub_tasks:
            task_intent = task.get("task_intent", "").lower() if task.get("task_intent") else ""
            action = task.get("action", "").lower() if task.get("action") else ""
            
            # 规则1：如果task_intent包含license_plate/ocr/count/compare/verify，action必须是"inspect"
            if any(keyword in task_intent for keyword in ["license_plate", "ocr", "count", "compare", "verify", "read", "check"]):
                if action not in ["inspect", "check_occupancy"]:
                    logger.warning(f"修复action：task_intent={task.get('task_intent')}，但action={action}，强制改为'inspect'")
                    task["action"] = "inspect"
            
            # 规则2：如果task_intent是verify_*，必须确保expected_value存在
            if "verify" in task_intent or "equals" in task_intent:
                if not task.get("expected_value"):
                    logger.warning(f"⚠️ task_intent={task.get('task_intent')}是验证任务，但缺少expected_value，无法执行验证")
                    # 不强制失败，但记录警告
            
            # 规则3：如果task_intent是check_occupancy，action可以是"check_occupancy"或"inspect"
            if "occupancy" in task_intent:
                if action not in ["check_occupancy", "inspect"]:
                    logger.warning(f"修复action：task_intent={task.get('task_intent')}，但action={action}，强制改为'check_occupancy'")
                    task["action"] = "check_occupancy"
            
            # 规则3.5：Anchor / semantic_target 同质化纠偏（先于 yolo_query 生成）
            self._fix_macro_target_homogenization(task)

            # --- E 阶段质检补丁：三元状态提问（满/空/半满等）---
            haystack = self._task_haystack_for_fine_scan(task).lower()
            if any(word in haystack for word in ("full", "empty", "half-full", "half full")):
                if task.get("answer_type") != "ternary":
                    task["answer_type"] = "ternary"
                    logger.info(
                        "[TaskParser] 检测到状态描述词（full/empty/half-full 等），强制将 answer_type 纠正为 ternary"
                    )

            # 规则4：规范化yolo_query和constraints（分层存储）
            self._normalize_yolo_and_constraints(task)
            # 规则5：统一任务答案协议标签（count / exist）
            task["task_type"] = self._infer_task_type_label(task)
            
            fixed_tasks.append(task)
        
        return fixed_tasks

    def _infer_task_type_label(self, task: Dict) -> str:
        """
        统一下游协议标签：
        - count：期望数字输出
        - exist：期望 yes/no（或 true/false）
        """
        answer_type = str(task.get("answer_type", "") or "").strip().lower()
        evidence_target = str(task.get("evidence_target", "") or "").strip().lower()
        task_intent = str(task.get("task_intent", "") or "").strip().lower()
        vlm_question = str(task.get("vlm_question", "") or "").strip().lower()
        if answer_type == "count":
            return "count"
        if evidence_target in ("count", "number", "quantity"):
            return "count"
        if any(k in task_intent for k in ("count", "number")):
            return "count"
        if any(k in vlm_question for k in ("how many", "count", "number of", "多少", "几个", "数量")):
            return "count"
        return "exist"

    def _task_haystack_for_fine_scan(self, task: Dict) -> str:
        chunks: List[str] = []
        for key in (
            "task_intent",
            "evidence_target",
            "vlm_question",
            "goal",
        ):
            v = task.get(key)
            if v is not None and str(v).strip():
                chunks.append(str(v))
        return " ".join(chunks)

    def _find_fine_grained_in_haystack(self, haystack: str) -> List[str]:
        """按 _FINE_GRAINED_PARTS 顺序命中，保证 roof 优先于 door 等同句多命中场景。"""
        if not haystack:
            return []
        found: List[str] = []
        low = haystack.lower()
        for part in _FINE_GRAINED_PARTS:
            if part in low and part not in found:
                found.append(part)
        for en, cn in _CN_TO_FINE:
            if cn in haystack and en not in found:
                found.append(en)
        return found

    def _semantic_target_is_macro_structure(self, semantic_target: str) -> bool:
        s = semantic_target.strip().lower()
        if s in _MACRO_STRUCTURES:
            return True
        for tok in s.replace("-", " ").replace("_", " ").split():
            if tok in _MACRO_STRUCTURES:
                return True
        return False

    def _fix_macro_target_homogenization(self, task: Dict) -> None:
        """
        LLM 将整栋 house/building 填进 semantic_target，但 intent/vlm 指向 roof/door 等时，
        将宏观结构降为或补全为 anchor，并把显微部位晋升为 semantic_target。
        """
        sem = task.get("semantic_target")
        if not sem or not isinstance(sem, str) or not sem.strip():
            return
        if not self._semantic_target_is_macro_structure(sem):
            return
        hay = self._task_haystack_for_fine_scan(task)
        found = self._find_fine_grained_in_haystack(hay)
        if not found:
            return
        pick = found[0]
        old_sem = sem.strip()
        cur_anchor = task.get("anchor")
        has_anchor = (
            cur_anchor is not None
            and isinstance(cur_anchor, str)
            and bool(cur_anchor.strip())
        )
        if not has_anchor:
            task["anchor"] = old_sem
        task["semantic_target"] = pick
        logger.info(
            "[TaskParser] 触发语义纠偏：显微目标晋升为 %s（原 semantic_target=%s 视为宏观，anchor=%s）",
            pick,
            old_sem,
            task.get("anchor"),
        )
    
    def _normalize_yolo_and_constraints(self, task: Dict):
        """
        🔥 规范化yolo_query和constraints：分离召回和筛选
        
        原则：
        - yolo_query：只包含基础类别，保持简洁以提高召回率
        - constraints：从attributes提取，用于后验筛选（VLM/规则）
        """
        # 提取constraints（从attributes）
        constraints = {}
        
        # 从semantic_target_attributes提取
        semantic_attrs = task.get("semantic_target_attributes", {})
        if isinstance(semantic_attrs, dict):
            if semantic_attrs.get("color"):
                constraints["color"] = semantic_attrs["color"]
            if semantic_attrs.get("size"):
                constraints["size"] = semantic_attrs["size"]
            # 可以扩展其他属性
        
        # 从anchor_attributes提取
        anchor_attrs = task.get("anchor_attributes", {})
        if isinstance(anchor_attrs, dict):
            if anchor_attrs.get("roof_color"):
                constraints["roof_color"] = anchor_attrs["roof_color"]
            # 可以扩展其他属性
        
        # 保存constraints（如果有）
        if constraints:
            task["constraints"] = constraints
            logger.debug(f"提取constraints: {constraints}")
        elif not task.get("constraints"):
            task["constraints"] = None
        
        # 生成yolo_query（只包含基础类别，不包含颜色/属性）
        yolo_query = task.get("yolo_query")
        if not yolo_query:
            yolo_query = self._generate_yolo_query(task)
            if yolo_query:
                task["yolo_query"] = yolo_query
                logger.debug(f"生成yolo_query: {yolo_query}")
        
        # 向后兼容：如果LLM输出了custom_texts但没有yolo_query，使用custom_texts
        if not yolo_query and task.get("custom_texts"):
            # 从custom_texts中提取基础类别（去掉颜色/属性）
            custom_texts = task.get("custom_texts", [])
            yolo_query = []
            for text in custom_texts:
                # 提取基础类别（去掉颜色前缀）
                base_class = text.split()[-1]  # 取最后一个词（通常是类别）
                if base_class not in yolo_query:
                    yolo_query.append(base_class)
            if yolo_query:
                task["yolo_query"] = yolo_query
                logger.debug(f"从custom_texts提取yolo_query: {yolo_query}")
        
        # 向后兼容：保留custom_texts字段（指向yolo_query）
        if yolo_query and not task.get("custom_texts"):
            task["custom_texts"] = yolo_query
    
    def _generate_yolo_query(self, task: Dict) -> List[str]:
        """
        🔥 生成简洁的yolo_query（只包含基础类别，不包含颜色/属性）
        
        原则：保持简洁以提高召回率，属性信息放在constraints中用于后验筛选
        
        规则：
        1. semantic_target → ["car", "vehicle"]（如果有同义词）
        2. anchor → ["house", "building"]（如果有同义词）
        3. evidence_target → ["license plate", "plate"]（如果有同义词）
        4. 不包含颜色/属性（这些在constraints中）
        """
        yolo_query = []
        
        semantic_target = task.get("semantic_target", "")
        anchor = task.get("anchor", "")
        evidence_target = task.get("evidence_target", "")
        
        # 同义词映射（用于扩展yolo_query）
        synonyms = {
            "car": ["car", "vehicle", "automobile"],
            "house": ["house", "building", "home"],
            "building": ["building", "house", "structure"],
            "license_plate": ["license plate", "plate", "number plate"],
            "plate": ["plate", "license plate"],
            "person": ["person", "people", "human"],
            "lake": ["lake", "water", "pond"],
        }
        
        # 添加semantic_target（只包含基础类别）
        if semantic_target and isinstance(semantic_target, str):
            base_class = semantic_target.lower()
            if base_class in synonyms:
                yolo_query.extend(synonyms[base_class])
            else:
                yolo_query.append(base_class)
        
        # 添加anchor（只包含基础类别）
        if anchor:
            base_class = anchor.lower()
            if base_class in synonyms:
                yolo_query.extend(synonyms[base_class])
            else:
                yolo_query.append(base_class)
        
        # 添加evidence_target（只包含基础类别）
        if evidence_target:
            base_class = evidence_target.lower().replace("_", " ")
            # 处理license_plate的特殊情况
            if "license" in base_class or "plate" in base_class:
                yolo_query.extend(["license plate", "plate", "number plate"])
            elif base_class in synonyms:
                yolo_query.extend(synonyms[base_class])
            else:
                yolo_query.append(base_class)
        
        # 去重并保持顺序
        seen = set()
        unique_query = []
        for item in yolo_query:
            if item not in seen:
                seen.add(item)
                unique_query.append(item)
        
        return unique_query if unique_query else None
    
    def extract_language_meta(self, parsed_task: Dict) -> Dict:
        """
        v2.0新增：从解析的任务中提取语义关系信息
        
        Args:
            parsed_task: 解析后的任务字典
        
        Returns:
            语义关系信息字典，包含：
            - relation: 关系类型（behind/in_front_of/near/opposite/null）
            - anchor: 关系锚点
            - requires_search: 是否需要主动搜索
            - visibility_condition: 可见性条件
        """
        language_meta = parsed_task.get("language_meta", {})
        
        return {
            "relation": language_meta.get("relation"),
            "anchor": language_meta.get("anchor"),
            "requires_search": language_meta.get("requires_search", False),
            "visibility_condition": language_meta.get("visibility_condition", "initially_visible"),
            "semantic_targets": language_meta.get("semantic_targets", []),
            "actions": language_meta.get("actions", [])
        }
    
    def extract_waypoints(self, parsed_task: Dict) -> List[Tuple[float, float, float]]:
        """
        从解析的任务中提取航点列表
        
        Args:
            parsed_task: 解析后的任务字典
        
        Returns:
            航点列表 [(x, y, z), ...]
        """
        return parsed_task.get("goal_points", [])
    
    def get_task_description(self, parsed_task: Dict) -> str:
        """
        获取任务描述（用于日志和显示）
        
        Args:
            parsed_task: 解析后的任务字典
        
        Returns:
            任务描述字符串
        """
        task_type = parsed_task.get("task_type", "unknown")
        sub_tasks = parsed_task.get("sub_tasks", [])
        waypoint_count = len(parsed_task.get("goal_points", []))
        bucket = parsed_task.get("difficulty_bucket") or "V?_C?_R?"
        description = f"任务类型: {task_type}, 难度: {bucket}, 子任务数: {len(sub_tasks)}, 航点数: {waypoint_count}"
        
        if sub_tasks:
            description += "\n子任务:"
            for i, sub_task in enumerate(sub_tasks, 1):
                goal = sub_task.get("goal", "unknown")
                semantic = sub_task.get("semantic_target", "")
                action = sub_task.get("action", "")
                desc = f"  {i}. {goal}"
                if semantic:
                    desc += f" (目标: {semantic})"
                if action:
                    desc += f" [动作: {action}]"
                description += "\n" + desc
        
        return description

