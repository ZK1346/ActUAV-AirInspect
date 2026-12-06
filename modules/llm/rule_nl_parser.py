"""
Rule-based Phase-P parser ablation (w/o LLM-P).

Deliberately weak: regex + keyword lexicon only. Output matches LLM JSON schema
so TaskParser + LTE remain unchanged.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_COLORS = (
    "red",
    "green",
    "blue",
    "yellow",
    "white",
    "black",
    "gray",
    "grey",
    "orange",
    "brown",
    "purple",
    "pink",
)
_OBJECTS: Tuple[Tuple[str, str], ...] = (
    ("bench", "bench"),
    ("benches", "bench"),
    ("window", "window"),
    ("windows", "window"),
    ("door", "door"),
    ("house", "house"),
    ("building", "building"),
    ("car", "car"),
    ("cars", "car"),
    ("vehicle", "vehicle"),
    ("trash bin", "trash bin"),
    ("trashbin", "trash bin"),
    ("bin", "bin"),
    ("fountain", "fountain"),
    ("table", "table"),
    ("tables", "table"),
    ("umbrella", "umbrella"),
    ("umbrellas", "umbrella"),
    ("roof", "roof"),
    ("snack stop", "snack stop"),
    ("pavilion", "pavilion"),
    ("stool", "stool"),
    ("drain grate", "drain grate"),
)
_MACRO = frozenset({"house", "building", "snack stop", "pavilion", "fountain"})
_SPATIAL = (
    ("in front of", "in_front_of"),
    ("in front", "in_front_of"),
    ("behind", "behind"),
    ("beside", "beside"),
    ("opposite", "opposite"),
    ("near", "near"),
    ("left of", "beside"),
    ("right of", "beside"),
)
_R1_PAT = re.compile(
    r"\b(count|how many|compare|which|both|either|more than|less than|number of)\b",
    re.I,
)
_V1_PAT = re.compile(
    r"\b(behind|under|beneath|inside|within|beyond|hidden|blocked|occluded)\b",
    re.I,
)
_C1_PAT = re.compile(
    r"\b(crack|text|license plate|bolt|ocr|damage|broken|fine|detail|edge|panel)\b",
    re.I,
)


def _infer_vcr(cmd: str) -> Dict[str, str]:
    v = "V1" if _V1_PAT.search(cmd) else "V0"
    c = "C1" if _C1_PAT.search(cmd) else "C0"
    r = "R1" if _R1_PAT.search(cmd) else "R0"
    return {"V": v, "C": c, "R": r}


def _extract_color(cmd: str) -> Optional[str]:
    low = cmd.lower()
    for c in _COLORS:
        if re.search(rf"\b{re.escape(c)}\b", low):
            return c
    return None


def _extract_objects(cmd: str) -> List[str]:
    low = cmd.lower()
    found: List[str] = []
    for phrase, norm in _OBJECTS:
        if phrase in low and norm not in found:
            found.append(norm)
    return found


def _extract_spatial(cmd: str) -> Optional[Dict[str, str]]:
    low = cmd.lower()
    for phrase, rel in _SPATIAL:
        if phrase in low:
            return {"relation": rel, "reference": "anchor"}
    return None


def _pick_anchor_target(objs: List[str]) -> Tuple[Optional[str], Optional[str]]:
    if not objs:
        return None, None
    macros = [o for o in objs if o in _MACRO]
    micros = [o for o in objs if o not in _MACRO]
    if macros and micros:
        return macros[0], micros[-1]
    if len(objs) == 1:
        o = objs[0]
        if o in _MACRO:
            return o, None
        return None, o
    anchor = macros[0] if macros else objs[0]
    target = micros[-1] if micros else (objs[-1] if objs[-1] != anchor else None)
    return anchor, target


def parse_rule_natural_language_task(user_command: str) -> Dict[str, Any]:
    """
    Weak rule-based NL → structured task JSON (Phase P ablation).
    """
    cmd = str(user_command or "").strip()
    vcr = _infer_vcr(cmd)
    bucket = f"{vcr['V']}_{vcr['C']}_{vcr['R']}"
    color = _extract_color(cmd)
    objs = _extract_objects(cmd)
    anchor, target = _pick_anchor_target(objs)
    spatial = _extract_spatial(cmd)

    attrs: Dict[str, Any] = {}
    if color and target:
        attrs = {"color": color}
    elif color and anchor:
        attrs = {"color": color}

    sub: Dict[str, Any] = {
        "goal": "target_area",
        "anchor": anchor,
        "anchor_attributes": {"color": color} if color and anchor else None,
        "semantic_target": target,
        "semantic_target_attributes": attrs if target else None,
        "spatial_relation": spatial,
        "evidence_target": target,
        "task_intent": "inspect_target",
        "vlm_question": cmd if cmd else "Is the target OK?",
        "answer_type": "binary",
        "recommended_height": -12.0,
        "expected_value": None,
        "action": "fly_to",
        "yolo_query": target or anchor or "object",
        "constraints": {},
        "requires_vision_search": target is None,
        "direction_hint": None,
    }

    return {
        "task_type": "inspection",
        "difficulty_vcr": vcr,
        "difficulty_bucket": bucket,
        "sub_tasks": [sub],
        "estimated_goal_points": [],
        "parser_backend": "rule",
    }
