"""Prompt templates and response parsers for ActUAV's semantic phases and terminal judge."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union

# 须为 DashScope 多模态模型（可传图）。qwen3.7-max 默认为纯文本，会触发 400 url error。
DEFAULT_OFFLINE_AUDIT_MODEL = "qwen-vl-max"

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

# --- JSON 提取（容忍 Markdown 与前后废话）---


def extract_json_object(text: Any) -> Optional[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    if "```json" in raw:
        try:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        except IndexError:
            pass
    elif "```" in raw:
        try:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        except IndexError:
            pass
    m = _JSON_BLOCK_RE.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_gate_json_result(text: Any) -> Tuple[Optional[Union[bool, int]], str]:
    """解析 {\"reason\": \"...\", \"result\": bool|int}。"""
    obj = extract_json_object(text)
    if not obj:
        return None, str(text or "")[:240]
    reason = str(obj.get("reason", "")).strip()
    if "result" not in obj:
        return None, reason
    rv = obj.get("result")
    if isinstance(rv, bool):
        return rv, reason
    if isinstance(rv, (int, float)):
        return int(rv), reason
    if isinstance(rv, str):
        s = rv.strip().lower()
        if s in ("true", "yes", "1"):
            return True, reason
        if s in ("false", "no", "0"):
            return False, reason
        m = re.search(r"\d+", s)
        if m:
            return int(m.group(0)), reason
    return None, reason


def parse_visible_check_json(text: Any) -> Tuple[Optional[bool], str]:
    """T 相早停：{\"reason\": \"...\", \"visible\": true/false}。"""
    obj = extract_json_object(text)
    if not obj:
        return None, str(text or "")[:240]
    reason = str(obj.get("reason", "")).strip()
    vis = obj.get("visible")
    if isinstance(vis, bool):
        return vis, reason
    if isinstance(vis, str):
        return vis.strip().lower() in ("true", "yes", "1"), reason
    return None, reason


_QUICK_GLANCE_ACTIONS = frozenset({"TURN_LEFT", "TURN_RIGHT", "DESCEND"})


def parse_quick_glance_json(text: Any) -> Tuple[Optional[str], str]:
    """L 相 Quick-Glance：{\"reason\": \"...\", \"action\": \"TURN_LEFT\"|...}。"""
    obj = extract_json_object(text)
    if not obj:
        return None, str(text or "")[:240]
    reason = str(obj.get("reason", "")).strip()
    act = str(obj.get("action", "")).strip().upper().replace(" ", "_")
    if act in _QUICK_GLANCE_ACTIONS:
        return act, reason
    return None, reason


def parse_semantic_takeover_json(text: Any) -> Dict[str, Any]:
    fallback = {"reasoning": "", "action": "move_backward", "distance": 2.0}
    obj = extract_json_object(text)
    if not obj:
        return dict(fallback)
    act = str(obj.get("action", "move_backward")).strip().lower()
    if act not in ("move_lateral", "move_forward", "move_backward", "change_altitude"):
        act = "move_backward"
    try:
        dist = float(obj.get("distance", 2.0))
    except (TypeError, ValueError):
        dist = 2.0
    return {
        "reasoning": str(obj.get("reasoning", obj.get("reason", ""))),
        "action": act,
        "distance": dist,
    }


def safe_parse_audit_json(text: Any) -> Dict[str, Any]:
    """离线审计 JSON；reason 优先键；缺字段保守填 false/unclear。"""
    fail = {
        "image_quality_ok": False,
        "task_evidence_ok": False,
        "predicted_answer": "unclear",
        "reason": "json extraction or decode failed",
    }
    obj = extract_json_object(text)
    if not obj:
        fail["reason"] = "json regex extraction failed"
        return fail

    def _bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return False

    out = {
        "reason": str(obj.get("reason", "")).strip() or "no reason",
        "image_quality_ok": _bool(obj.get("image_quality_ok")),
        "task_evidence_ok": _bool(obj.get("task_evidence_ok")),
        "predicted_answer": str(obj.get("predicted_answer", "unclear")).strip() or "unclear",
    }
    return out


# --- Online terminal judge ---


def build_online_oracle_judge_prompt(nl_command: str) -> str:
    cmd = (nl_command or "").strip() or "(empty command)"
    return (
        "You are an objective evaluator for a UAV navigation-and-evidence benchmark.\n"
        f"User command: {cmd}\n\n"
        "You see ONE front-facing evidence image from the UAV. Judge ONLY from this image.\n\n"
        "VERDICT: YES when ALL hold:\n"
        "  1) Scene is interpretable (not blank, not extreme blur/overexposure).\n"
        "  2) Content relevant to the command is visible (object, place, state, or count cues).\n"
        "  3) A careful human could answer the command from this frame.\n"
        "Strict centering is NOT required; off-center or partial views are OK if evidence is clear.\n\n"
        "VERDICT: NO when: wrong scene, target/state absent, too occluded/blurry, or evidence insufficient.\n\n"
        "Output EXACTLY two lines, following this strict format:\n"
        "ANSWER: <short phrase answering the command; use yes/no for binary checks; "
        "use a word/number for attribute/count tasks; use unclear if not decidable>\n"
        "VERDICT: <YES or NO>\n\n"
        "Example Output:\n"
        "ANSWER: yes\n"
        "VERDICT: YES"
    )


def parse_online_verdict(vlm_answer: str) -> bool:
    return "verdict: yes" in (vlm_answer or "").lower()


def parse_online_gt_match(vlm_answer: str, gt_answer: str) -> bool:
    ga = (gt_answer or "").strip().lower()
    return bool(ga) and (ga in (vlm_answer or "").lower())


# --- 离线强模型审计 ---


def build_offline_quality_audit_prompt(nl_command: str) -> str:
    cmd = (nl_command or "").strip() or "(empty command)"
    return (
        "You are an independent post-hoc auditor for UAV evidence images. "
        "Judge ONLY from this single image and the user mission below.\n\n"
        f"User mission: {cmd}\n\n"
        "[image_quality_ok] Technical quality sufficient for formal evidence?\n"
        "  true — subject recognizable; no severe blur, blown highlights, crushed blacks, or block artifacts.\n"
        "  false — quality too poor to use as evidence.\n\n"
        "[task_evidence_ok] Mission-relevant evidence sufficient?\n"
        "  true — scene content supports a responsible answer (centering not required).\n"
        "  false — wrong scene, missing target/state, or too occluded/blurry to judge.\n\n"
        "[predicted_answer] Short answer to the mission (yes/no for binary; word/number for attribute/count; "
        "unclear if not decidable).\n\n"
        "Analyze the image carefully. You MUST output reason BEFORE conclusions (chain-of-thought).\n"
        "Respond with a JSON object (markdown code fence allowed). Required keys in this order:\n"
        "{\n"
        '  "reason": "Brief analysis of visibility, occlusion, and quality (<=60 words).",\n'
        '  "image_quality_ok": true,\n'
        '  "task_evidence_ok": true,\n'
        '  "predicted_answer": "yes"\n'
        "}"
    )


# --- LTE 门控 / 中途接管（英文 JSON，reason 在前）---

_GATE_JSON_SUFFIX = (
    "Output ONLY one JSON object (markdown fence allowed). "
    'Put "reason" FIRST, then the decision field:\n'
    '{"reason": "<step-by-step observation>", "result": <value>}'
)


def build_t_gate_prompt(target_label: str) -> str:
    tgt = (target_label or "target object").replace("_", " ").strip()
    return (
        f"Does this UAV front-view image clearly show: {tgt}?\n"
        f"{_GATE_JSON_SUFFIX.replace('<value>', 'true or false')}"
    )


def build_evidence_count_prompt(nl_command: str) -> str:
    cmd = (nl_command or "").strip() or "mission"
    return (
        f"Count target objects relevant to this mission: {cmd}\n"
        f"{_GATE_JSON_SUFFIX.replace('<value>', 'non-negative integer')}"
    )


def build_evidence_bool_prompt(question: str) -> str:
    q = (question or "").strip() or "Answer the inspection question from this image."
    return f"{q}\n{_GATE_JSON_SUFFIX.replace('<value>', 'true or false')}"


def build_l_quick_glance_prompt(target: str) -> str:
    tgt = (target or "target").replace("_", " ").strip()
    return (
        f"You are helping a UAV search for: {tgt}. Based on this front-view image, "
        "choose ONE recovery action to improve visibility.\n"
        "Output ONLY one JSON object (markdown allowed). Put reasoning FIRST:\n"
        '{"reason": "<what you see and why this action helps>", "action": "TURN_LEFT"}\n'
        "action must be exactly one of: TURN_LEFT, TURN_RIGHT, DESCEND."
    )


def build_t_visible_check_prompt(target_name: str) -> str:
    tgt = (target_name or "target").replace("_", " ").strip()
    return (
        f"Is {tgt} clearly visible in this UAV front-view image right now?\n"
        "Output ONLY one JSON object (markdown allowed). Put reasoning FIRST:\n"
        '{"reason": "<what you see>", "visible": true}\n'
        "visible must be boolean true or false."
    )


def build_semantic_takeover_prompt(target_desc: str) -> str:
    td = (target_desc or "target").strip()
    return (
        f"You are the UAV navigation commander. The system is searching for: [{td}] "
        "but low-level vision is stuck or occluded.\n"
        "Observe the image and output ONE macro escape step.\n"
        "Allowed action values only:\n"
        "  move_lateral — sidestep (distance >0 right, <0 left)\n"
        "  move_forward — close distance\n"
        "  move_backward — retreat for wider view\n"
        "  change_altitude — altitude change (distance >0 descend, <0 climb)\n"
        "Output ONLY JSON (markdown allowed). Put reasoning FIRST:\n"
        '{"reasoning": "Target may be behind the left wall", "action": "move_lateral", "distance": -5.0}'
    )


def build_spatial_vector_prompt(relation_text: str) -> str:
    rt = (relation_text or "").strip() or "bypass the reference obstacle"
    return (
        f"Observe the image. To execute [{rt}], output a 3D NED displacement in meters "
        "(Z positive = down).\n"
        "Output ONLY JSON (markdown allowed). Put reasoning FIRST:\n"
        '{"reasoning": "...", "action": "bypass", "vector_x": 10.0, "vector_y": 0.0, "vector_z": -2.0}'
    )


def build_micro_adjust_prompt(evidence_target: str) -> str:
    te = (evidence_target or "evidence subject").strip()
    return (
        f"Observe the image for photographing [{te}]. If framing is poor, output a micro-adjustment.\n"
        "adjust must be one of: move_left, move_right, move_forward, move_backward, descend, pass.\n"
        "Output ONLY JSON (markdown allowed). Put reasoning FIRST:\n"
        '{"reasoning": "...", "adjust": "move_left", "distance": 1.5}'
    )


