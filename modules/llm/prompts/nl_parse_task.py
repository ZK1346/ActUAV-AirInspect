"""NL 任务解析提示词（与 QwenClient.parse_natural_language_task 共用）。"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple


def build_nl_parse_task_prompt(user_command: str) -> str:
    return f"""Parse the user's natural language command into a structured task format.

User command: {user_command}

Return JSON with:
- task_type: "inspection" | "navigation" | "search"
- difficulty_vcr: {{"V":"V0|V1","C":"C0|C1","R":"R0|R1"}} (required)
- difficulty_bucket: "Vx_Cx_Rx" (required, e.g., "V1_C1_R1") — MUST match difficulty_vcr exactly (e.g., V0_C1_R0).

Difficulty Bucket Classification Rules (MANDATORY — classify from the user command; difficulty_bucket must be the underscore form below):
- V (Visibility): Output V1 if the target is described as hidden behind/under/beyond/inside something (e.g., "behind the tree", "under the bridge", "inside the garage") so it is not in plain line-of-sight from the described viewpoint. Otherwise output V0.
- C (Clarity / scale): Output C1 if the inspection focuses on fine-grained detail (text, crack, bolt, license plate, specific small part, awning edge, OCR, tight alignment, small damage patch). Output C0 if the main inspected entity is a macroscopic whole (entire house, car, bridge, fountain) without the primary ask being such fine-scale sub-part evidence.
- R (Reasoning): Output R1 if the query requires counting, comparing multiple objects, multi-object or conditional logic ("both", "either", "which", "compare"). Output R0 for a simple single-target status check (collapsed?, damaged?, open?, color?, spraying normally?, one yes/no).
- Output format: difficulty_bucket MUST be exactly "V0_C0_R0" style (three tokens joined by underscores, no spaces).

Bilingual summary (must stay consistent with the rules above):
  * V0/V1: 可见性；遮挡/绕航才见 → V1，否则 V0。
  * C0/C1: 宏观整体目标 → C0；细部/文本/OCR/小部件 → C1。
  * R0/R1: 单目标状态判断 → R0；计数/比较/多对象推理 → R1。

Few-shot — bucket lines only (follow the rules):
- "After takeoff, check whether the fountain in front is spraying water normally." → difficulty_vcr {{"V":"V0","C":"C0","R":"R0"}}, difficulty_bucket "V0_C0_R0".
- "Check whether the roof of the house in front is damaged." → difficulty_vcr {{"V":"V0","C":"C1","R":"R0"}}, difficulty_bucket "V0_C1_R0" (roof = fine part on macro house; still single yes/no → R0).
- "Count how many cars are in the parking lot in front." → difficulty_vcr {{"V":"V0","C":"C0","R":"R1"}}, difficulty_bucket "V0_C0_R1".

IMPORTANT: Do NOT output legacy difficulty fields like "L1/L2/L3/L4".
IMPORTANT: Complex commands MUST be decomposed into 1-3 sequential sub_tasks.
- sub_tasks: array of {{
    goal: location description (e.g., "parking_area", "lake_opposite")
    
    anchor: MACRO reference — large, salient scene object the drone uses to localize (e.g., "building", "house", "billboard", "lake") — null ONLY if the task is purely about a small isolated object with no structure anchor
      * L-T-E Landmark phase: this is the BIG referent, NOT the small part you inspect
    anchor_attributes: object with attributes of anchor (e.g., {{"roof_color": "green", "size": "large"}}) - null if no attributes
      * 🔥 必须保留：所有anchor的属性（颜色、大小、形状等）必须保留在这里
    
    semantic_target: MICRO target — the specific part, surface, or object the drone must ultimately approach for inspection (e.g., "roof", "door", "window", "crack", "license_plate", "car")
      * L-T-E Target phase: the SMALL/FINE entity; NEVER use "house"/"building"/"structure"/"facade" here when the user asks about a PART of that structure (roof, door, window, etc.)
      * Use standard COCO-style nouns where possible: "car", "person", "roof", "door", "window", etc.
      * 🔥 注意：不要包含颜色，颜色放在semantic_target_attributes中
    
    🔥🔥 ABSOLUTE RULE — spatial hierarchy (Anchor vs Semantic Target):
    You MUST strictly separate MACRO (anchor) from MICRO (semantic_target).
    - Anchor = whole building, large infrastructure, dominant background object.
    - Semantic_target = the concrete part or object to inspect (roof, door, window, crack, text on a sign, etc.).
    - If the user mentions BOTH a building/house AND a part (roof/door/window), anchor MUST be the building/house (with colors on anchor_attributes if needed), and semantic_target MUST be the PART, never the whole building.
    - If the command is "Find A at the back of B" / "fly to the back of B and find A" / similar: B is ALWAYS the anchor (macro) and A is ALWAYS the semantic_target (micro object to find). DO NOT leave semantic_target as null.
    
    Few-shot corrections (follow this logic):
    - User: "查看绿色房子的大门是否破损" / "check if the green house door is damaged"
      WRONG: semantic_target="green house", anchor=null
      RIGHT: anchor="house" (or "building"), anchor_attributes={{"roof_color": "green"}} if applicable, semantic_target="door", evidence_target or task_intent reflecting damage check, vlm_question about damage
    - User: "检查前方外墙窗户周围是否有细微裂缝" / "check fine cracks around the windows on the facade"
      RIGHT: anchor="building" or "facade", semantic_target="window", evidence_target / task_intent mentioning "crack" or fine damage, vlm_question about cracks
    - User: "检查绿色房子屋顶是否损坏" / "check the green house roof for damage"
      WRONG: semantic_target="house"
      RIGHT: anchor="house", anchor_attributes={{"roof_color": "green"}} if stated, semantic_target="roof", task_intent inspecting roof damage, vlm_question about roof damage
    semantic_target_attributes: object with attributes of semantic_target (e.g., {{"color": "red", "size": "small"}}) - null if no attributes
      * 🔥 必须保留：所有semantic_target的属性（颜色、大小、形状等）必须保留在这里
    
    spatial_relation: object with spatial relationship (e.g., {{"relation": "in_front_of", "reference": "anchor"}}) - null if no relation
      * relation: "in_front_of" | "behind" | "beside" | "opposite" | "near" | null
      * reference: "anchor" | "landmark" | null
    
    evidence_target: local part to inspect (e.g., "license_plate", "left_rear_wheel", "headlight")
      * C阶段目标：需要识别的局部（如"车牌"、"左后轮"、"车灯"）
      * null if inspecting the whole object
    
    task_intent: task intent (e.g., "inspect_license_plate", "verify_license_plate_equals", "check_tire", "inspect_headlight")
      * Describes what to inspect on the semantic_target
      * 🔥 如果涉及验证/比较，使用verify_*格式（如verify_license_plate_equals）
    
    vlm_question: final question to ask VLM (e.g., "车牌号码是否是123456", "垃圾桶有没有满溢出来", "左后轮是否爆胎")
      * 🔥 必须生成：最终要问VLM的问题（中文或英文，清晰明确）
      * 🔥 原则：问题应该可以直接用于VLM判断，不需要额外上下文
      * 🔥 格式：简洁的问题，可以是：
      *   - 二元判断："车牌号码是否是123456" / "垃圾桶有没有满溢出来" / "左后轮是否爆胎"
      *   - 三元判断："垃圾桶状态是满溢、半满还是空" / "车辆颜色是红色、蓝色还是白色"
      *   - 计数："垃圾桶里有几个垃圾袋" / "停车场里有几辆车"
      *   - 轻推理："垃圾桶是否已经满了" / "车辆是否正常停放"
      * 🔥 注意：vlm_question应该基于evidence_target和task_intent生成，如果task_intent是verify_*，应该包含expected_value
      * 示例：
      *   - task_intent="verify_license_plate_equals", expected_value="123456" → vlm_question="车牌号码是否是123456"
      *   - task_intent="check_trash_overflow", evidence_target="trash_bin" → vlm_question="垃圾桶有没有满溢出来"
      *   - task_intent="check_tire_flat", evidence_target="left_rear_wheel" → vlm_question="左后轮是否爆胎"
      * null if no VLM question needed (e.g., simple inspection without judgment)
    
    answer_type: expected answer type for VLM (e.g., "binary", "ternary", "count", "reasoning", "text")
      * 🔥 必须生成：VLM答案类型，用于解析和验证
      * 🔥 类型说明：
      *   - "binary": 二元判断（是/否，有/无）→ 期望答案："是"/"否" 或 "yes"/"no"
      *   - "ternary": 三元判断（A/B/C）→ 期望答案：选项之一
      *   - "count": 计数 → 期望答案：数字
      *   - "reasoning": 轻推理 → 期望答案：简短描述
      *   - "text": 文本提取（如OCR）→ 期望答案：提取的文本
      * 🔥 默认：如果vlm_question包含"是否"、"有没有"等，answer_type="binary"
      * 🔥 若用户明确列举多种互斥状态（如 "full, half-full, or empty" / "空、半满还是全满"），必须设 answer_type="ternary"，且 vlm_question 中写全所有选项供 VLM 三选一。
      * null if no VLM question needed
    
    recommended_height: recommended height in meters for B→C transition (e.g., 1.5, 2.0, 2.5, 3.0)
      * 🔥 必须生成：根据目标类型推荐合适的飞行高度（米）
      * 规则：
      *   - 小目标（车牌、垃圾桶、标志牌等）：1.5m
      *   - 中等目标（车辆、人、长椅等）：2.5m
      *   - 大目标（建筑物、大型车辆等）：3.0-4.0m
      *   - 默认：2.0m
      * 示例：
      *   - license_plate → 1.5m
      *   - trash_bin/trashcan → 1.5m
      *   - car/vehicle → 2.5m
      *   - person → 2.5m
      *   - building → 3.0m
    
    expected_value: expected value for verification tasks (e.g., "123456" for license plate, "flat" for tire) - null if not applicable
      * 🔥 必须保留：所有验证任务的期望值（车牌号、状态等）必须保留在这里
    
    action: "inspect" | "find" | "take_photo"
      * 🔥 规则：如果task_intent包含license_plate/ocr/count/compare/verify，action必须是"inspect"
      * 🔥 规则：如果task_intent是check_occupancy，action可以是"check_occupancy"
      * 🔥 规则：如果只是查找，action是"find"
    
    yolo_query: array of strings for YOLO-World detection (e.g., ["car", "vehicle"])
      * 🔥 必须生成：用于YOLO-World检测的简洁查询文本（只包含基础类别，不包含颜色/属性）
      * 🔥 原则：保持简洁以提高召回率，属性信息放在constraints中用于后验筛选
      * 格式：["base_class", "synonym", ...]
      * 示例：如果semantic_target="car"，则yolo_query=["car", "vehicle"]（即使有color="red"也不加"red car"）
      * 示例：如果anchor="house"，则yolo_query=["house", "building"]（即使有roof_color="green"也不加"green roof"）
    
    constraints: object with filtering constraints (e.g., {{"color": "red", "roof_color": "green"}}) - null if no constraints
      * 🔥 必须保留：所有用于筛选/验证的属性约束（颜色、大小、形状等）
      * 🔥 这些约束不用于YOLO-World检测，而是用于后验筛选（VLM/规则）
      * 格式：{{"color": "red", "size": "small", "roof_color": "green", ...}}
      * 示例：如果semantic_target_attributes={{color: "red"}}，则constraints={{color: "red"}}
      * 示例：如果anchor_attributes={{roof_color: "green"}}，则constraints={{roof_color: "green"}}
    
    requires_vision_search: true if location unknown, false if known
    direction_hint: optional string
      * Prefer landmark descriptions: "lake_opposite", "building_front", "parking_area"
      * Or cardinal: "north", "east", "south", "west"
      * Or relative: "ahead", "left", "right"
      * null if no direction info
  }}
- estimated_goal_points: [[x, y, z], ...] only if location known, empty [] if requires_vision_search

Examples:

Input: "find the red car opposite the lake"
Output:
{{
  "task_type": "search",
  "difficulty_vcr": {{"V":"V1","C":"C1","R":"R0"}},
  "difficulty_bucket": "V1_C1_R0",
  "sub_tasks": [
    {{
      "goal": "lake_opposite",
      "anchor": "lake",
      "anchor_attributes": null,
      "semantic_target": "car",
      "semantic_target_attributes": {{"color": "red"}},
      "spatial_relation": {{"relation": "opposite", "reference": "anchor"}},
      "evidence_target": null,
      "task_intent": null,
      "expected_value": null,
      "action": "find",
      "yolo_query": ["car", "vehicle", "lake"],
      "constraints": {{"color": "red"}},
      "recommended_height": 2.5,
      "requires_vision_search": true,
      "direction_hint": "lake_opposite"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "inspect the car in front of the building"
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V1","C":"C0","R":"R0"}},
  "difficulty_bucket": "V1_C0_R0",
  "sub_tasks": [
    {{
      "goal": "building_front",
      "anchor": "building",
      "anchor_attributes": null,
      "semantic_target": "car",
      "semantic_target_attributes": null,
      "spatial_relation": {{"relation": "in_front_of", "reference": "anchor"}},
      "evidence_target": null,
      "task_intent": "inspect",
      "expected_value": null,
      "action": "inspect",
      "yolo_query": ["car", "building"],
      "constraints": null,
      "recommended_height": 2.5,
      "requires_vision_search": true,
      "direction_hint": "building_front"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "Find the license plate of the red car and output it"
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V1","C":"C1","R":"R1"}},
  "difficulty_bucket": "V1_C1_R1",
  "sub_tasks": [
    {{
      "goal": null,
      "anchor": null,
      "anchor_attributes": null,
      "semantic_target": "car",
      "semantic_target_attributes": {{"color": "red"}},
      "spatial_relation": null,
      "evidence_target": "license_plate",
      "task_intent": "inspect_license_plate",
      "expected_value": null,
      "action": "inspect",
      "yolo_query": ["car", "license plate", "plate"],
      "constraints": {{"color": "red"}},
      "recommended_height": 1.5,
      "requires_vision_search": true,
      "direction_hint": null
    }}
  ],
  "estimated_goal_points": []
}}

Input: "Find the red car behind the building and check its license plate"
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V1","C":"C1","R":"R0"}},
  "difficulty_bucket": "V1_C1_R0",
  "sub_tasks": [
    {{
      "goal": "building_rear",
      "anchor": "building",
      "anchor_attributes": null,
      "semantic_target": "car",
      "semantic_target_attributes": {{"color": "red"}},
      "spatial_relation": {{"relation": "behind", "reference": "anchor"}},
      "evidence_target": "license_plate",
      "task_intent": "inspect_license_plate",
      "vlm_question": "车牌号码是什么",
      "answer_type": "text",
      "expected_value": null,
      "action": "inspect",
      "yolo_query": ["car", "license plate", "plate", "building"],
      "constraints": {{"color": "red"}},
      "recommended_height": 1.5,
      "requires_vision_search": true,
      "direction_hint": "behind"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "Check whether the green house roof has obvious damage"
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V0","C":"C1","R":"R0"}},
  "difficulty_bucket": "V0_C1_R0",
  "sub_tasks": [
    {{
      "goal": "green_house_roof",
      "anchor": "house",
      "anchor_attributes": {{"roof_color": "green"}},
      "semantic_target": "roof",
      "semantic_target_attributes": null,
      "spatial_relation": null,
      "evidence_target": null,
      "task_intent": "inspect_roof_damage",
      "vlm_question": "绿色房屋屋顶是否有明显损坏",
      "answer_type": "binary",
      "expected_value": null,
      "action": "inspect",
      "yolo_query": ["house", "building", "roof"],
      "constraints": {{"roof_color": "green"}},
      "recommended_height": 3.0,
      "requires_vision_search": true,
      "direction_hint": "ahead"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "Look for the red vehicle in front of the house with the green roof. And check if the license plate of the car is 123456."
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V1","C":"C1","R":"R1"}},
  "difficulty_bucket": "V1_C1_R1",
  "sub_tasks": [
    {{
      "goal": "house_front",
      "anchor": "house",
      "anchor_attributes": {{"roof_color": "green"}},
      "semantic_target": "car",
      "semantic_target_attributes": {{"color": "red"}},
      "spatial_relation": {{"relation": "in_front_of", "reference": "anchor"}},
      "evidence_target": "license_plate",
      "task_intent": "verify_license_plate_equals",
      "vlm_question": "车牌号码是否是123456",
      "answer_type": "binary",
      "expected_value": "123456",
      "action": "inspect",
      "yolo_query": ["car", "vehicle", "house", "building"],
      "constraints": {{"color": "red", "roof_color": "green"}},
      "recommended_height": 1.5,
      "requires_vision_search": true,
      "direction_hint": "front"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "Find the trash bin near the bench, and tell me if it is full, half-full, or empty."
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V1","C":"C1","R":"R1"}},
  "difficulty_bucket": "V1_C1_R1",
  "sub_tasks": [
    {{
      "goal": "bench_near",
      "anchor": "bench",
      "anchor_attributes": null,
      "semantic_target": "trash_bin",
      "semantic_target_attributes": null,
      "spatial_relation": {{"relation": "near", "reference": "anchor"}},
      "evidence_target": null,
      "task_intent": "check_trash_fill_level",
      "vlm_question": "Is the trash bin full, half-full, or empty?",
      "answer_type": "ternary",
      "expected_value": null,
      "action": "inspect",
      "yolo_query": ["trash bin", "bin", "bench"],
      "constraints": null,
      "recommended_height": 1.5,
      "requires_vision_search": true,
      "direction_hint": "near"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "Go behind the red house and count the benches"
Output:
{{
  "task_type": "inspection",
  "difficulty_vcr": {{"V":"V1","C":"C1","R":"R1"}},
  "difficulty_bucket": "V1_C1_R1",
  "sub_tasks": [
    {{
      "goal": "house_rear",
      "anchor": "house",
      "anchor_attributes": {{"color": "red"}},
      "semantic_target": "house",
      "semantic_target_attributes": {{"color": "red"}},
      "spatial_relation": {{"relation": "behind", "reference": "anchor"}},
      "evidence_target": null,
      "task_intent": "reposition_behind_anchor",
      "vlm_question": null,
      "answer_type": null,
      "expected_value": null,
      "action": "find",
      "yolo_query": ["house", "building"],
      "constraints": {{"color": "red"}},
      "recommended_height": 3.0,
      "requires_vision_search": true,
      "direction_hint": "behind"
    }},
    {{
      "goal": "house_rear_bench_area",
      "anchor": "house",
      "anchor_attributes": {{"color": "red"}},
      "semantic_target": "bench",
      "semantic_target_attributes": null,
      "spatial_relation": {{"relation": "behind", "reference": "anchor"}},
      "evidence_target": "count",
      "task_intent": "count_benches",
      "vlm_question": "How many benches are visible in this area?",
      "answer_type": "count",
      "expected_value": null,
      "action": "inspect",
      "yolo_query": ["bench", "park bench", "house", "building"],
      "constraints": {{"anchor_color": "red"}},
      "recommended_height": 2.5,
      "requires_vision_search": true,
      "direction_hint": "behind"
    }}
  ],
  "estimated_goal_points": []
}}

Input: "fly to coordinates 123.2, -52.7, -5.0"
Output:
{{
  "task_type": "navigation",
  "difficulty_vcr": {{"V":"V0","C":"C0","R":"R0"}},
  "difficulty_bucket": "V0_C0_R0",
  "sub_tasks": [
    {{"goal": "waypoint_1", "semantic_target": "landmark", "action": "fly_to", "requires_vision_search": false}}
  ],
  "estimated_goal_points": [[123.2, -52.7, -5.0]]
}}

Return JSON only, no other text:"""


def parse_llm_json_task_response(response_text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """去 markdown 围栏后 json.loads；失败返回 (None, cleaned)。"""
    s = (response_text or "").strip()
    if s.startswith("```json"):
        s = s[7:]
    if s.startswith("```"):
        s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    s = s.strip()
    try:
        return json.loads(s), s
    except json.JSONDecodeError:
        return None, s
