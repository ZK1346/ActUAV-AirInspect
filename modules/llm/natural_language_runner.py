"""
自然语言任务运行器
提供命令行接口，接收自然语言指令并执行。

执行管线（新）：Qwen 解析 → TaskParser → YOLO-World + LTEStateMachine（L-T-E）。
已移除对 SemanticPlanner / VisionSearchExecutor / 闭集 YOLOv8n 执行链的依赖。
"""

from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

# 直接运行本文件时 sys.path[0] 是 modules/llm，需把项目根目录加入路径
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from modules.avoidance.avoidance_planner import AvoidancePlanner
from api.airsim_api import safe_wait_future
from modules.llm.qwen_client import QwenClient
from modules.llm.task_parser import TaskParser
from modules.llm.vlm_client import VLMClient
from modules.vision.yoloworld_detector import YOLOWorldDetector
from modules.control.control_lease import acquire_lease, release_lease
from scheduler.lte_state_machine import LTEStateMachine
from utils.config_manager import get_config_manager
from utils.logger import get_logger, setup_logging

logger = get_logger()

# 细粒度视觉目标：远距离易检不出，需保证有宏观 anchor 以便 L 相先锁建筑再 Proxy 逼近
FINE_GRAINED_TARGETS = frozenset(
    {"roof", "door", "window", "crack", "handle", "edge"}
)
MACRO_ANCHOR_FALLBACK = ["building", "house", "structure"]


def _semantic_target_is_fine_grained(semantic_target: Optional[str]) -> bool:
    if not semantic_target or not isinstance(semantic_target, str):
        return False
    s = semantic_target.strip().lower()
    if s in FINE_GRAINED_TARGETS:
        return True
    normalized = s.replace("-", "_")
    for part in normalized.split("_"):
        p = part.strip()
        if p in FINE_GRAINED_TARGETS:
            return True
    return False


def _read_ned_position_robust(api) -> Optional[Tuple[float, float, float]]:
    """
    读取 NED 位置：优先 get_state_safe（允许过期缓存），避免 get_position 在节流窗口返回 None。
    """
    try:
        st = api.get_state_safe(max_age_s=0.5)
        p = st.kinematics_estimated.position
        return (float(p.x_val), float(p.y_val), float(p.z_val))
    except RuntimeError:
        pos = api.get_position()
        if pos is None:
            return None
        return tuple(float(x) for x in pos[:3])


def _dedupe_queries(seq: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in seq:
        s = str(x).strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def build_anchor_and_target_queries(sub_task: Dict[str, Any]) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    """
    从 LLM 子任务构造 YOLO-World 文本查询列表。
    anchor: anchor + anchor_attributes。
    target: 仅 semantic_target + semantic_target_attributes（如 color），不把 yolo_query / anchor / task 泛化词混入，
    避免 YOLO 锁到大物体而误判 Pan Search。
    """
    anchor_queries: List[str] = []
    target_queries: List[str] = []

    anchor = sub_task.get("anchor")
    aa = sub_task.get("anchor_attributes")
    if anchor and isinstance(anchor, str) and anchor.strip():
        aa = aa if isinstance(aa, dict) else {}
        rc = aa.get("roof_color") or aa.get("color")
        anchor_clean = anchor.strip().replace("_", " ")
        anchor_l = anchor_clean.lower()
        if rc:
            rc_l = str(rc).strip().lower()
            # 避免 "blue blue house" 这类重复前缀，保留更干净的短语
            if rc_l and rc_l not in anchor_l:
                anchor_queries.append(f"{rc} {anchor_clean}")
        anchor_queries.append(anchor_clean)
        al = anchor_l
        if al in ("house", "building", "home"):
            anchor_queries.extend(["house", "building"])

    sem = sub_task.get("semantic_target")
    sa = sub_task.get("semantic_target_attributes")
    sa = sa if isinstance(sa, dict) else {}
    if sem and isinstance(sem, str) and sem.strip():
        c = sa.get("color")
        if c:
            target_queries.append(f"{c} {sem.strip()}")
        target_queries.append(sem.strip())
        sem_lower = sem.strip().lower()
        if sem_lower == "door":
            for extra in ("gate", "entrance", "doorway"):
                target_queries.append(extra)
        elif sem_lower == "roof":
            for extra in ("rooftop", "top of building", "roof covering"):
                target_queries.append(extra)

    aq = _dedupe_queries(anchor_queries)
    tq = _dedupe_queries(target_queries)

    if _semantic_target_is_fine_grained(sem if isinstance(sem, str) else None) and not aq:
        aq = _dedupe_queries(list(MACRO_ANCHOR_FALLBACK))
        logger.info(
            "[NLRunner] 细粒度语义目标，LLM 未提供 anchor：注入宏观 anchor_query=%s",
            aq,
        )

    return (aq if aq else None, tq if tq else None)


# 前视深度 Planar：米制，过滤玻璃/空洞/无效渲染
_DEPTH_VALID_MIN_M = 1.2  # 近场鲁棒性（略放宽，减少中心 patch 全灭）
_DEPTH_VALID_MAX_M = 100.0
_DEPTH_PATCH_RADIUS = 5  # 11×11
# 深度融合生死线
_DEPTH_DEADLINE_FAR_M = 20.0
_DEPTH_DEADLINE_NEAR_M = 10.0
_DEPTH_BLEND_MAX_BIAS_M = 5.0
_DEPTH_SMOOTH_WINDOW = 3
# 深度不可信时沿机头方向生成意向点，启动 L-T-E（米）
_SEMANTIC_INTENT_RANGE_M = 15.0
_SEMANTIC_INTENT_MIN_RANGE_M = 3.0
_SEMANTIC_INTENT_STATE: Dict[str, Dict[str, Any]] = {}
_GLOBAL_DEPTH_INVALID_COUNTER = 0
_EVIDENCE_DIR = _root / "debug_evidence"


def _median_depth_in_roi(
    depth_roi: np.ndarray,
) -> Optional[np.ndarray]:
    """ROI 内有效深度一维数组；无有效值返回 None。"""
    roi = np.asarray(depth_roi, dtype=np.float64)
    if roi.size == 0:
        return None
    flat = roi.reshape(-1)
    valid = flat[
        (flat > _DEPTH_VALID_MIN_M)
        & (flat < _DEPTH_VALID_MAX_M)
        & np.isfinite(flat)
    ]
    return valid if valid.size > 0 else None


def _build_roi30(
    bbox_xyxy: Tuple[int, int, int, int],
    w: int,
    h: int,
) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = bbox_xyxy
    x1, x2 = sorted((int(x1), int(x2)))
    y1, y2 = sorted((int(y1), int(y2)))
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    if bw <= 4 or bh <= 4:
        return None
    rw = max(3, int(round(bw * 0.30)))
    rh = max(3, int(round(bh * 0.30)))
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    rx1 = max(0, min(cx - rw // 2, w - 1))
    ry1 = max(0, min(cy - rh // 2, h - 1))
    rx2 = max(rx1 + 1, min(w, rx1 + rw))
    ry2 = max(ry1 + 1, min(h, ry1 + rh))
    return (rx1, ry1, rx2, ry2)


def _estimate_pseudo_distance_from_bbox(
    bbox_xyxy: Tuple[int, int, int, int],
    image_hw: Tuple[int, int],
    area_ratio: float,
    task: str,
) -> float:
    h, w = int(image_hw[0]), int(image_hw[1])
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, float(abs(x2 - x1)))
    bh = max(1.0, float(abs(y2 - y1)))
    wr = min(1.0, bw / float(max(1, w)))
    hr = min(1.0, bh / float(max(1, h)))
    ar = max(1e-6, float(area_ratio))
    if task == "search":
        # 大目标（anchor）使用更保守的远距估计
        d_area = 5.0 / math.sqrt(ar)
        d_w = 4.0 / max(1e-3, wr)
        d_h = 3.0 / max(1e-3, hr)
    else:
        # 细粒度目标（bench等）使用更激进近距估计
        d_area = 0.35 / math.sqrt(ar)
        d_w = 0.6 / max(1e-3, wr)
        d_h = 0.5 / max(1e-3, hr)
    d = float(np.median([d_area, d_w, d_h]))
    return float(np.clip(d, 2.0, 60.0))


def _save_debug_evidence(
    img: np.ndarray,
    *,
    phase: str,
    event: str,
    dist_m: float,
    method: str,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
    roi_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    if img is None or cv2 is None:
        return
    try:
        _EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        canvas = img.copy()
        if bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if roi_xyxy is not None:
            rx1, ry1, rx2, ry2 = [int(v) for v in roi_xyxy]
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 165, 255), 2)
        cv2.putText(
            canvas,
            f"{phase}/{event} d={dist_m:.1f}m {method}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        ts = int(time.time() * 1000)
        fname = f"{phase}_{event}_{int(round(dist_m))}m_{method}_{ts}.jpg"
        fpath = (_EVIDENCE_DIR / fname).resolve()
        logger.info("[ImageSave] 准备保存证据图到: %s", str(fpath))
        ok = cv2.imwrite(str(fpath), canvas)
        if ok:
            logger.info("[ImageSave] 证据图保存成功: %s", str(fpath))
        else:
            logger.error("[ImageSave] 证据图保存失败（cv2.imwrite 返回 False）: %s", str(fpath))
    except Exception as e:
        logger.error("[ImageSave] 证据图保存异常: %s", e)


def _ground_plane_world_from_bbox(
    pos_arr: np.ndarray,
    yaw: float,
    pitch: float,
    bbox_xyxy: Tuple[int, int, int, int],
    image_hw: Tuple[int, int],
    *,
    task: str = "inspect",
) -> Optional[Tuple[float, float, float]]:
    h, w = int(image_hw[0]), int(image_hw[1])
    if h <= 0 or w <= 0:
        return None
    x1, y1, x2, y2 = bbox_xyxy
    # 使用 bbox 底边中心作为反投影锚点（地面目标更贴近真实接地点）
    cx = 0.5 * (float(x1) + float(x2))
    cy = float(y2)
    dx = (cx / float(w)) - 0.5
    dy = (cy / float(h)) - 0.5
    # 近似前视相机 FOV
    hfov = math.radians(90.0)
    vfov = math.radians(60.0)
    yaw_total = float(yaw + dx * hfov)
    pitch_total = float(pitch + dy * vfov)
    dir_x = math.cos(yaw_total) * math.cos(pitch_total)
    dir_y = math.sin(yaw_total) * math.cos(pitch_total)
    dir_z = math.sin(pitch_total)  # NED: 向下为正
    if dir_z <= 1e-3:
        return None
    pz = float(pos_arr[2])
    t = -pz / dir_z  # 目标地面 z=0
    if t <= 0.5:
        return None
    max_t = 35.0 if task == "inspect" else 50.0
    t = float(np.clip(t, 2.0, max_t))
    return (
        float(pos_arr[0] + dir_x * t),
        float(pos_arr[1] + dir_y * t),
        0.0,
    )


def _should_use_ground_plane_for_query(queries_repr: str) -> bool:
    """
    仅地面目标启用地平面反投影。
    避免 roof/window/sign 等高处目标被错误“压到地面”导致距离抖动和伺服卡死。
    """
    q = str(queries_repr or "").lower()
    ground_tokens = (
        "bench",
        "chair",
        "trash",
        "bin",
        "trash_can",
        "can",
        "car",
        "vehicle",
        "sports field",
        "sports_field",
        "field",
        "road",
        "parking",
    )
    elevated_tokens = (
        "roof",
        "rooftop",
        "window",
        "door",
        "facade",
        "sign",
        "billboard",
        "lamp",
        "lantern",
    )
    if any(t in q for t in elevated_tokens):
        return False
    return any(t in q for t in ground_tokens)


def robust_median_depth_in_patch(
    depth: np.ndarray,
    cy: int,
    cx: int,
    queries_repr: str,
    *,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Optional[float], Optional[Tuple[int, int, int, int]]]:
    """ROI 30% 中值深度；失败回退到中心Patch。返回 (depth, roi_rect)。"""
    if depth is None or depth.size == 0:
        return (None, None)
    h, w = int(depth.shape[0]), int(depth.shape[1])
    if bbox_xyxy is not None:
        roi30 = _build_roi30(bbox_xyxy, w=w, h=h)
        if roi30 is not None:
            rx1, ry1, rx2, ry2 = roi30
            roi = np.asarray(depth[ry1:ry2, rx1:rx2], dtype=np.float64)
            valid_roi = _median_depth_in_roi(roi)
            if valid_roi is not None:
                return (float(np.median(valid_roi)), roi30)
    y0 = max(0, cy - _DEPTH_PATCH_RADIUS)
    y1 = min(h, cy + _DEPTH_PATCH_RADIUS + 1)
    x0 = max(0, cx - _DEPTH_PATCH_RADIUS)
    x1 = min(w, cx + _DEPTH_PATCH_RADIUS + 1)
    patch = np.asarray(depth[y0:y1, x0:x1], dtype=np.float64)
    valid = _median_depth_in_roi(patch)
    if valid is not None:
        return (float(np.median(valid)), (x0, y0, x1, y1))

    if bbox_xyxy is not None:
        bx1, by1, bx2, by2 = bbox_xyxy
        bx1, bx2 = sorted((int(bx1), int(bx2)))
        by1, by2 = sorted((int(by1), int(by2)))
        bx1 = max(0, min(bx1, w - 1))
        bx2 = max(0, min(bx2, w - 1))
        by1 = max(0, min(by1, h - 1))
        by2 = max(0, min(by2, h - 1))
        if bx2 > bx1 and by2 > by1:
            roi = np.asarray(depth[by1:by2, bx1:bx2], dtype=np.float64)
            valid_b = _median_depth_in_roi(roi)
            if valid_b is not None:
                logger.info(
                    "[Vision] 词表 [%s]：中心 Patch 无效，已回退至 BBox[%d:%d,%d:%d] 内深度中位数。",
                    queries_repr,
                    by1,
                    by2,
                    bx1,
                    bx2,
                )
                return (float(np.median(valid_b)), (bx1, by1, bx2, by2))

    logger.warning(
        "[Vision] 词表 [%s]：框中心 Patch[%d:%d,%d:%d]（%d×%d）内深度全部无效 "
        "且 BBox 回退失败 (有效范围 %.2f–%.2f m)。",
        queries_repr,
        y0,
        y1,
        x0,
        x1,
        y1 - y0,
        x1 - x0,
        _DEPTH_VALID_MIN_M,
        _DEPTH_VALID_MAX_M,
    )
    return (None, None)


def extract_vlm_question(sub_task: Dict[str, Any]) -> str:
    q = sub_task.get("vlm_question")
    if q and str(q).strip():
        return str(q).strip()
    ti = sub_task.get("task_intent")
    if ti:
        return f"请根据当前画面判断任务是否完成或与意图相关：{ti}"
    return "请简要描述画面中与任务相关的关键内容。"


def world_from_yolo_queries(
    api,
    yolo_detector: YOLOWorldDetector,
    custom_texts: Optional[List[str]],
    *,
    conf_threshold: Optional[float] = None,
    min_area_ratio: Optional[float] = None,
    pick_largest_normalized_area: bool = False,
    task: str = "inspect",
    feedback_cb: Optional[
        Callable[
            [Optional[Tuple[float, float, float, float]], float, Tuple[int, int], str, float],
            None,
        ]
    ] = None,
    vlm_client: Optional[Any] = None,
    relation_text: str = "",
) -> Optional[Tuple[float, float, float]]:
    """
    前视 RGB + YOLO-World + Patch 深度中位数 + 机头方向粗推世界坐标。
    Anchor 路径建议：conf_threshold≈0.15、task=search、pick_largest_normalized_area=True。
    深度 ROI 失效时不再使用 bbox 伪距（含 60m 帽）直推世界点；若提供 vlm_client 与 relation_text，
    则调用 VLM 输出 NED 位移提示点。
    """
    if not custom_texts:
        return None
    global _GLOBAL_DEPTH_INVALID_COUNTER
    qstr = ",".join(str(x) for x in custom_texts)
    intent_key = f"{task}|{qstr}"
    state = _SEMANTIC_INTENT_STATE.setdefault(
        intent_key,
        {"count": 0, "last_point": None, "last_range": 0.0, "invalid_streak": 0, "last_area_ratio": 0.0, "depth_hist": []},
    )

    img = api.get_front_rgb()
    if img is None:
        logger.warning("[Vision→Geometry] 词表 [%s]：无 FrontRGB，跳过检测。", qstr)
        return None
    depth = api.get_front_depth()
    ih, iw = int(img.shape[0]), int(img.shape[1])

    try:
        dets = yolo_detector.detect(
            img,
            custom_texts=custom_texts,
            task=task,
            conf_threshold=conf_threshold,
            min_area_ratio=min_area_ratio,
        )
    except Exception as e:
        logger.warning("[Vision→Geometry] 词表 [%s]：YOLO-World detect 异常: %s", qstr, e)
        return None
    if not dets:
        _SEMANTIC_INTENT_STATE.pop(intent_key, None)
        logger.warning("[Vision→Geometry] 词表 [%s]：无通过阈值的检测框（见上方 [Vision] 日志）。", qstr)
        if feedback_cb is not None:
            feedback_cb(None, 0.0, (ih, iw), "none", float("nan"))
        return None

    if pick_largest_normalized_area:
        sorted_dets = sorted(dets, key=lambda x: float(x.get("area_ratio", 0.0)), reverse=True)
    else:
        sorted_dets = sorted(dets, key=lambda x: float(x.get("confidence", 0.0)), reverse=True)

    pos = _read_ned_position_robust(api)
    if pos is None:
        logger.warning("[Vision→Geometry] 词表 [%s]：无法读取机体 NED 位姿。", qstr)
        return None
    pos_arr = np.array(pos, dtype=float)
    try:
        from utils.quaternion_utils import quaternion_to_euler

        ori = api.get_orientation()
        if not ori or len(ori) < 4:
            try:
                st = api.get_state_safe(max_age_s=0.5)
                o = st.kinematics_estimated.orientation
                ori = (o.w_val, o.x_val, o.y_val, o.z_val)
            except Exception:
                ori = None
        if ori and len(ori) >= 4:
            _, pitch_deg, yaw_deg = quaternion_to_euler(ori[0], ori[1], ori[2], ori[3])
            pitch = math.radians(float(pitch_deg))
            yaw = math.radians(float(yaw_deg))
        else:
            pitch, yaw = 0.0, 0.0
    except Exception:
        pitch, yaw = 0.0, 0.0

    def _push_visual_feedback(best_det: Dict[str, Any], method: str = "unknown", dist_m: float = float("nan")) -> None:
        if feedback_cb is None:
            return
        bb = best_det.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        feedback_cb(
            tuple(float(x) for x in bb[:4]) if len(bb) >= 4 else None,
            float(best_det.get("confidence", 0.0)),
            (ih, iw),
            str(method),
            float(dist_m),
        )

    def _world_from_dist(
        bbox_xyxy: Tuple[int, int, int, int],
        dist_m: float,
    ) -> Tuple[float, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        cx = 0.5 * (float(x1) + float(x2))
        dx = (cx / float(max(1, iw))) - 0.5
        yaw_local = float(yaw + dx * math.radians(90.0))
        fx = math.cos(yaw_local)
        fy = math.sin(yaw_local)
        dist_h = float(dist_m * math.cos(pitch))
        target_z = float(pos_arr[2] + dist_m * math.sin(pitch))
        return (float(pos_arr[0] + fx * dist_h), float(pos_arr[1] + fy * dist_h), float(target_z))

    _push_visual_feedback(sorted_dets[0])

    for bi, best in enumerate(sorted_dets):
        bbox = best.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(round(float(t))) for t in bbox[:4]]
        x1 = max(0, min(x1, iw - 1))
        x2 = max(0, min(x2, iw - 1))
        y1 = max(0, min(y1, ih - 1))
        y2 = max(0, min(y2, ih - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        cx = max(0, min((x1 + x2) // 2, iw - 1))
        cy = max(0, min((y1 + y2) // 2, ih - 1))
        area_ratio = float(best.get("area_ratio", 0.0))
        pseudo_dist = _estimate_pseudo_distance_from_bbox((x1, y1, x2, y2), (ih, iw), area_ratio, task=task)

        # 深度 ROI 中值 + 3帧平滑
        depth_raw: Optional[float] = None
        roi_rect: Optional[Tuple[int, int, int, int]] = None
        depth_smooth: Optional[float] = None
        if depth is not None and getattr(depth, "size", 0) > 0:
            depth_raw, roi_rect = robust_median_depth_in_patch(depth, cy, cx, qstr, bbox_xyxy=(x1, y1, x2, y2))
            if depth_raw is not None:
                hist = list(state.get("depth_hist", []))
                hist.append(float(depth_raw))
                hist = hist[-int(_DEPTH_SMOOTH_WINDOW):]
                state["depth_hist"] = hist
                depth_smooth = float(np.median(np.asarray(hist, dtype=float)))
            else:
                state["invalid_streak"] = int(state.get("invalid_streak", 0)) + 1
                _GLOBAL_DEPTH_INVALID_COUNTER += 1
        else:
            state["invalid_streak"] = int(state.get("invalid_streak", 0)) + 1
            _GLOBAL_DEPTH_INVALID_COUNTER += 1

        if depth_smooth is None and (task in ("inspect", "search")) and _should_use_ground_plane_for_query(qstr):
            gp = _ground_plane_world_from_bbox(
                pos_arr,
                yaw,
                pitch,
                (x1, y1, x2, y2),
                (ih, iw),
                task=task,
            )
            if gp is not None:
                logger.warning(
                    "[Vision→Geometry] 词表 [%s]：深度失效，启用地平面几何约束反投影 bi=%d area=%.5f pseudo=%.2f",
                    qstr,
                    bi,
                    area_ratio,
                    pseudo_dist,
                )
                _push_visual_feedback(best, method="ground_plane", dist_m=float(pseudo_dist))
                state["last_point"] = gp
                state["last_range"] = float(pseudo_dist)
                state["last_area_ratio"] = area_ratio
                return gp

        if depth_smooth is None:
            rt = (relation_text or "").strip()
            if vlm_client is not None and rt:
                try:
                    if not hasattr(vlm_client, "call_vlm_for_spatial_vector"):
                        raise AttributeError("no call_vlm_for_spatial_vector")
                    vec = vlm_client.call_vlm_for_spatial_vector(img, rt)
                    vx = float(vec.get("vector_x", 0.0))
                    vy = float(vec.get("vector_y", 0.0))
                    vz = float(vec.get("vector_z", 0.0))
                    mag = float(math.sqrt(vx * vx + vy * vy + vz * vz))
                    if mag > 0.35:
                        cap = 28.0
                        if mag > cap:
                            s = cap / mag
                            vx, vy, vz = vx * s, vy * s, vz * s
                            mag = cap
                        out = (
                            float(pos_arr[0] + vx),
                            float(pos_arr[1] + vy),
                            float(pos_arr[2] + vz),
                        )
                        logger.info(
                            "[Vision→Geometry] 词表 [%s]：深度不可用→VLM NED hint bi=%d conf=%.3f area=%.5f "
                            "Δ=(%.2f,%.2f,%.2f) |d|=%.2f",
                            qstr,
                            bi,
                            float(best.get("confidence", 0.0)),
                            area_ratio,
                            vx,
                            vy,
                            vz,
                            mag,
                        )
                        _push_visual_feedback(best, method="vlm_spatial_hint", dist_m=mag)
                        state["last_point"] = out
                        state["last_range"] = mag
                        state["last_area_ratio"] = area_ratio
                        return out
                except Exception as e:
                    logger.warning("[Vision→Geometry] 词表 [%s]：VLM 空间重定位失败: %s", qstr, e)
            logger.warning(
                "[Vision→Geometry] 词表 [%s]：bi=%d 深度不可用，已拒绝 bbox 伪距推点（无有效几何/VLM）。",
                qstr,
                bi,
            )
            continue

        method = ""
        dist_used = float(pseudo_dist)

        # 20m 深度生死线：远距禁用深度；中距深度一致性校验；近距优先深度
        if pseudo_dist > _DEPTH_DEADLINE_FAR_M:
            method = "bbox_pseudo_far"
            dist_used = float(pseudo_dist)
        elif _DEPTH_DEADLINE_NEAR_M <= pseudo_dist <= _DEPTH_DEADLINE_FAR_M:
            if abs(float(depth_smooth) - float(pseudo_dist)) > _DEPTH_BLEND_MAX_BIAS_M:
                method = "bbox_pseudo_mid"
                dist_used = float(pseudo_dist)
            else:
                method = "depth_mid"
                dist_used = float(depth_smooth)
        else:
            method = "depth_near"
            dist_used = float(depth_smooth)

        out = _world_from_dist((x1, y1, x2, y2), dist_used)
        logger.info(
            "[Vision→Geometry] 词表 [%s]：bi=%d method=%s pseudo=%.2f depth_raw=%s depth_smooth=%s conf=%.3f area=%.5f -> world_ok",
            qstr,
            bi,
            method,
            pseudo_dist,
            "None" if depth_raw is None else f"{float(depth_raw):.2f}",
            "None" if depth_smooth is None else f"{float(depth_smooth):.2f}",
            float(best.get("confidence", 0.0)),
            area_ratio,
        )
        _push_visual_feedback(best, method=method, dist_m=float(dist_used))
        state["last_point"] = out
        state["last_range"] = float(dist_used)
        state["last_area_ratio"] = area_ratio
        return out

    logger.warning("[Vision→Geometry] 词表 [%s]：候选框未能生成有效世界点。", qstr)
    return None


class NaturalLanguageRunner:
    """自然语言任务运行器（L-T-E + YOLO-World，不经旧 VisionSearchExecutor）。"""

    def __init__(
        self,
        config_path: Optional[str] = None,
        *,
        vlm_midflight_rescue_override: Optional[bool] = None,
        e_enable_quality_gate_override: Optional[bool] = None,
        parser_mode: str = "llm",
    ):
        if config_path:
            config_mgr = get_config_manager()
            self.config = config_mgr.load_json(config_path, key="mission")
        else:
            self.config = {
                "avoidance": {
                    "use_hierarchical": True,
                    "use_new_c_stage": True,
                    "c_stage_version": "new_modular",
                    "safe_altitude": 10.0,
                },
                "llm": {},
            }
            logger.warning(
                "使用默认配置（未提供配置文件）：lte_ablation 未加载，"
                "vlm_midflight_rescue 将为 True；论文消融请传 --config 或 vlm_midflight_rescue_override=False"
            )

        if config_path:
            from core.airsim_initializer import AirSimInitializer

            initializer = AirSimInitializer(config_path)
            initializer.load_config()
            initializer.init_airsim()
            self.api = initializer.get_api()
        else:
            from core.airsim_connector import AirSimConnector

            connector = AirSimConnector()
            self.api = connector.connect()
            if not self.api:
                raise ConnectionError("AirSim连接失败")
        
        avoidance_config = self.config.get("avoidance", {})
        self.avoidance_planner = AvoidancePlanner(self.api, {"avoidance": avoidance_config})

        import os

        qwen_api_key = os.getenv("QWEN_LLM_API_KEY") or os.getenv("QWEN_API_KEY")
        if not qwen_api_key:
            qwen_api_key = self.config.get("llm", {}).get("qwen_api_key")
        if not qwen_api_key:
            raise ValueError(
                "未找到千问LLM API密钥，请设置环境变量 QWEN_LLM_API_KEY 或在配置文件中配置"
            )

        self.qwen_client = QwenClient(qwen_api_key)
        self.task_parser = TaskParser()
        self.parser_mode = str(parser_mode or "llm").strip().lower()
        if self.parser_mode not in ("llm", "rule"):
            raise ValueError(f"parser_mode must be 'llm' or 'rule', got {parser_mode!r}")
        if self.parser_mode == "rule":
            logger.warning("【消融】Phase P 使用 rule-based parser（w/o LLM-P）")

        _lte_ab = self.config.get("lte_ablation") or {}
        self._vlm_midflight_rescue = bool(_lte_ab.get("vlm_midflight_rescue", True))
        self._e_enable_quality_gate = bool(_lte_ab.get("e_enable_quality_gate", True))
        self._g_scale_enable = bool(_lte_ab.get("g_scale_enable", True))
        self._g_center_enable = bool(_lte_ab.get("g_center_enable", True))
        self._g_clear_enable = bool(_lte_ab.get("g_clear_enable", True))
        self._e_clear_hover_settle_sec = float(_lte_ab.get("e_clear_hover_settle_sec", 1.5))
        self._e_clear_hover_fut_timeout_sec = float(_lte_ab.get("e_clear_hover_fut_timeout_sec", 2.0))

        # 优先级：构造函数显式覆盖 > 环境变量 > JSON
        if vlm_midflight_rescue_override is not None:
            self._vlm_midflight_rescue = bool(vlm_midflight_rescue_override)
            logger.warning(
                "【消融/覆盖】vlm_midflight_rescue=%s（来自参数 vlm_midflight_rescue_override，已覆盖 JSON）",
                self._vlm_midflight_rescue,
            )
        elif os.getenv("NAV2_ABLATION_NO_VLM_RESCUE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            self._vlm_midflight_rescue = False
            logger.warning(
                "【消融】vlm_midflight_rescue=False（环境变量 NAV2_ABLATION_NO_VLM_RESCUE）"
            )

        if e_enable_quality_gate_override is not None:
            self._e_enable_quality_gate = bool(e_enable_quality_gate_override)
            logger.warning(
                "【消融/覆盖】e_enable_quality_gate=%s（来自参数 e_enable_quality_gate_override，已覆盖 JSON）",
                self._e_enable_quality_gate,
            )
        elif os.getenv("NAV2_ABLATION_NO_QUALITY_GATE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            self._e_enable_quality_gate = False
            logger.warning(
                "【消融】e_enable_quality_gate=False（环境变量 NAV2_ABLATION_NO_QUALITY_GATE / w/o SG）"
            )

        self.yolo_detector = YOLOWorldDetector(confidence_threshold=0.05)
        if self.yolo_detector.model is None:
            logger.warning(
                "YOLO-World 模型未加载（请安装 ultralytics 并确保可下载/本地权重），"
                "检测将失败直至模型可用"
            )

        try:
            self.vlm_client = VLMClient()

            def _vlm_airsim_heartbeat() -> None:
                try:
                    self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.22, owner="NLRunner")
                except Exception:
                    try:
                        safe_wait_future(self.api.hover(owner="NLRunner"), timeout_sec=1.0)
                    except Exception:
                        pass

            self.vlm_client.heartbeat_callback = _vlm_airsim_heartbeat
        except Exception as e:
            logger.warning(f"VLMClient 初始化失败，E 阶段将仅能走门控占位: {e}")
            self.vlm_client = None

        logger.info(
            "自然语言运行器初始化完成（执行管线: LTE + YOLO-World，已断开旧视觉搜索链）"
            "；vlm_midflight_rescue=%s；e_enable_quality_gate=%s"
            "；g_scale=%s g_center=%s g_clear=%s；e_clear_hover_settle_sec=%.2f",
            self._vlm_midflight_rescue,
            self._e_enable_quality_gate,
            self._g_scale_enable,
            self._g_center_enable,
            self._g_clear_enable,
            float(self._e_clear_hover_settle_sec),
        )

    def get_current_position(self) -> Optional[Tuple[float, float, float]]:
        try:
            return _read_ned_position_robust(self.api)
        except Exception as e:
            logger.error(f"获取当前位置失败: {e}")
            return None

    def _calculate_reposition_target_from_anchor(
        self,
        current_pos: Tuple[float, float, float],
        current_yaw_deg: float,
        direction_hint: str,
        anchor_bbox: Optional[Tuple[float, float, float, float]] = None,
        image_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[float, float, float]:
        """
        基于 anchor bbox 动态估计重定位推移距离与高度（供重定位逻辑复用）：
        - area_ratio > 0.10: push=25m, z=-15
        - 0.02 <= area_ratio <= 0.10: push=15m, z=-10
        - area_ratio < 0.02: push=8m, z=-6
        """
        area_ratio = 0.05
        if anchor_bbox is not None and image_hw is not None:
            try:
                h, w = int(image_hw[0]), int(image_hw[1])
                if h > 0 and w > 0:
                    x1, y1, x2, y2 = [float(v) for v in anchor_bbox]
                    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    area_ratio = float(area / float(max(1, w * h)))
            except Exception:
                area_ratio = 0.05
        if area_ratio > 0.10:
            push_dist, target_z = 25.0, -15.0
        elif area_ratio < 0.02:
            push_dist, target_z = 8.0, -6.0
        else:
            push_dist, target_z = 15.0, -10.0
        yaw = float(current_yaw_deg)
        hint = str(direction_hint or "").lower()
        if "left" in hint or "左" in hint:
            yaw -= 90.0
        elif "right" in hint or "右" in hint:
            yaw += 90.0
        elif "back" in hint or "behind" in hint or "后" in hint:
            yaw += 180.0
        yaw_rad = math.radians(yaw)
        tx = float(current_pos[0] + math.cos(yaw_rad) * push_dist)
        ty = float(current_pos[1] + math.sin(yaw_rad) * push_dist)
        tz = float(target_z)
        return (tx, ty, tz)

    def execute_natural_language_command(
        self,
        user_command: str,
        start_position: Optional[Tuple[float, float, float]] = None,
        *,
        skip_semantic_precheck: bool = False,
        external_deadline_wall: Optional[float] = None,
    ) -> bool:
        """
        解析自然语言并运行 LTE 状态机。
        start_position 保留签名以兼容旧调用方；当前 LTE 管线未使用相对航点转换。
        skip_semantic_precheck: 为 True 时跳过租约内 **第二次 takeoff**（供 experiments/run_actuav.py 在
        _setup 已 takeoff/hover 后调用），但仍会 **爬升至语义观测高度**（NED Z≈-9~-15），
        避免批量任务停在低空导致几乎「没进入工作高度」、感知全挂。
        external_deadline_wall: 批量评测 soft deadline（time.time()），到点 LTE 自行 FAILED 并保留诊断。
        """
        _ = start_position
        self._last_lte_diagnostics: Dict[str, Any] = {}
        self._external_deadline_wall = (
            float(external_deadline_wall) if external_deadline_wall is not None else None
        )
        logger.info(f"收到自然语言指令: {user_command}")
        if self.parser_mode == "rule":
            from modules.llm.rule_nl_parser import parse_rule_natural_language_task

            logger.info("Phase P: rule-based parser（消融 w/o LLM-P）")
            llm_output = parse_rule_natural_language_task(user_command)
        else:
            logger.info("正在调用千问API解析任务...")
            llm_output = self.qwen_client.parse_natural_language_task(user_command)
        try:
            parsed_task = self.task_parser.parse_task(llm_output)
            desc = self.task_parser.get_task_description(parsed_task)
            logger.info(f"任务解析结果:\n{desc}")
        except Exception as e:
            logger.error(f"任务解析失败: {e}")
            self._last_lte_diagnostics = {
                "fail_hint": "phase_p_parse_failed",
                "lte_phase": "PHASE_P",
            }
            return False

        sub_tasks = parsed_task.get("sub_tasks") or []
        if not sub_tasks:
            logger.error("解析结果无子任务，无法执行")
            self._last_lte_diagnostics = {
                "fail_hint": "phase_p_empty_subtasks",
                "lte_phase": "PHASE_P",
            }
            return False

        api = self.api
        yolo = self.yolo_detector

        def run_vlm(img: np.ndarray, question: str) -> str:
            if self.vlm_client is None:
                return ""
            return self.vlm_client.call_vlm({"front": img}, question, temperature=0.1)

        def _select_semantic_takeoff_z(tasks: List[Dict[str, Any]], cmd: str) -> float:
            """按语义选择起飞观测高度（NED Z，负值越大表示越高）。"""
            large_tokens = (
                "house", "building", "roof", "rooftop", "tower", "warehouse", "stadium", "factory",
            )
            small_tokens = (
                "bench", "chair", "umbrella", "trash", "can", "plate", "license",
                "screw", "bolt", "person", "bottle", "cone", "box",
            )
            hay_parts: List[str] = [str(cmd or "")]
            for st in tasks:
                if not isinstance(st, dict):
                    continue
                for k in ("semantic_target", "evidence_target", "anchor", "task_intent", "goal", "direction_hint"):
                    v = st.get(k)
                    if v is not None:
                        hay_parts.append(str(v))
            hay = " ".join(hay_parts).lower()
            has_large = any(tok in hay for tok in large_tokens)
            has_small = any(tok in hay for tok in small_tokens)
            if has_large and not has_small:
                return -15.0
            if has_small and not has_large:
                return -9.0
            if has_large and has_small:
                return -12.0
            return -10.0

        lease_owner = "NLRunner"
        semantic_takeoff_z = float(_select_semantic_takeoff_z(sub_tasks, user_command))
        logger.info(
            "========== 语义观测高度: AirSim NED Z=%.1f ==========",
            semantic_takeoff_z,
        )
        if acquire_lease(lease_owner, ttl=120.0):
            try:
                if not skip_semantic_precheck:
                    fut_to = api.takeoff(owner=lease_owner)
                    if fut_to is not None:
                        safe_wait_future(fut_to, timeout_sec=10.0)
                else:
                    logger.info(
                        "批量路径：跳过二次 takeoff（_setup 已起飞），随后仍爬升至语义高度 Z=%.1f",
                        semantic_takeoff_z,
                    )
                current_pos: Optional[Tuple[float, float, float]] = None
                for _ in range(40):
                    current_pos = _read_ned_position_robust(api)
                    if current_pos is not None:
                        break
                    time.sleep(0.15)
                if current_pos is None:
                    logger.warning("爬升前无法读取当前位置，跳过高空平移（L-T-E 可能效果变差）")
                else:
                    logger.info(
                        "爬升：当前 NED=(%.2f, %.2f, %.2f) → Z=%.1f",
                        float(current_pos[0]),
                        float(current_pos[1]),
                        float(current_pos[2]),
                        semantic_takeoff_z,
                    )
                    fut_mv = api.move_to_position(
                        float(current_pos[0]),
                        float(current_pos[1]),
                        semantic_takeoff_z,
                        velocity=2.0,
                        owner=lease_owner,
                    )
                    if fut_mv is not None:
                        safe_wait_future(fut_mv, timeout_sec=20.0)
                time.sleep(2)
            except Exception as e:
                logger.warning(f"起飞/爬升阶段异常（仍尝试启动 L-T-E）: {e}")
            finally:
                release_lease(lease_owner)
        else:
            logger.warning("无法获取控制租约，跳过起飞/爬升（L-T-E 内仍会尝试爬升）")

        def _expand_queries(anchor_query: Optional[List[str]], target_query: Optional[List[str]]) -> Tuple[Optional[List[str]], Optional[List[str]]]:
            # --- [宏观语义泛化兜底：生僻 anchor 词零检出时仍可用 building 等召回] ---
            generic_anchors = ["building", "large building", "structure"]
            aq = anchor_query
            tq = target_query
            if not aq:
                aq = list(generic_anchors)
            else:
                aq2 = list(aq)
                have_lower = {str(x).strip().lower() for x in aq2}
                for ga in generic_anchors:
                    if ga.lower() not in have_lower:
                        aq2.append(ga)
                        have_lower.add(ga.lower())
                aq = aq2
            # --- [Target视觉语义增强] 提升远距+遮挡条件下的召回 ---
            if tq:
                enhanced_target_queries: List[str] = []
                for q in list(tq):
                    qs = str(q).strip()
                    if not qs:
                        continue
                    enhanced_target_queries.append(qs)
                    ql = qs.lower()
                    if "roof" in ql or "rooftop" in ql:
                        enhanced_target_queries.extend(
                            ["green roof", "roof edge", "eave", "green pavilion roof"]
                        )
                    synonyms_map = {
                        "sports_field": ["sports field", "football field", "playground", "track"],
                        "green_building": ["green building", "green house", "building with green roof"],
                    }
                    k = ql.replace(" ", "_")
                    if k in synonyms_map:
                        enhanced_target_queries.extend(synonyms_map[k])
                    if "_" in ql:
                        enhanced_target_queries.append(ql.replace("_", " "))
                tq = list(dict.fromkeys(enhanced_target_queries))
            return aq, tq

        total = len(sub_tasks)
        prior_pos = self.get_current_position()
        for idx, st in enumerate(sub_tasks, start=1):
            logger.info("========== 启动 L-T-E 子任务 %d/%d ==========", idx, total)
            if prior_pos is not None:
                logger.info(
                    "[NLRunner] 子任务 %d 起始先验位置: (%.2f, %.2f, %.2f)",
                    idx,
                    float(prior_pos[0]),
                    float(prior_pos[1]),
                    float(prior_pos[2]),
                )

            anchor_query, target_query = build_anchor_and_target_queries(st)
            vlm_question = extract_vlm_question(st)
            if not target_query and not anchor_query:
                logger.error(
                    "子任务 %d 无法构造 anchor_query / target_query（缺少 anchor 与 semantic_target / yolo_query）",
                    idx,
                )
                return False

            anchor_query, target_query = _expand_queries(anchor_query, target_query)
            logger.info(f"[NLRunner][ST{idx}] Anchor Query: {anchor_query}")
            logger.info(f"[NLRunner][ST{idx}] Target Query: {target_query}")

            sm: Optional[LTEStateMachine] = None
            sm_config: Dict[str, Any] = {}

            # 动态中继先验（用于状态机默认前推参数）：基于语义+可用面积先验估计
            cur_for_reposition = prior_pos or self.get_current_position()
            if cur_for_reposition is not None:
                dir_hint = str(st.get("direction_hint") or st.get("goal") or "")
                rep_guess = self._calculate_reposition_target_from_anchor(
                    current_pos=cur_for_reposition,
                    current_yaw_deg=0.0,
                    direction_hint=dir_hint,
                    anchor_bbox=None,
                    image_hw=None,
                )
                push_guess = float(
                    np.linalg.norm(
                        np.asarray([rep_guess[0] - cur_for_reposition[0], rep_guess[1] - cur_for_reposition[1]], dtype=float)
                    )
                )
                sm_config["l_pseudo_proxy_forward_m"] = float(np.clip(push_guess, 8.0, 25.0))
                logger.info(
                    "[NLRunner][ST%d] 动态中继先验: push=%.1fm z=%.1f（direction_hint=%s）",
                    idx,
                    sm_config["l_pseudo_proxy_forward_m"],
                    float(rep_guess[2]),
                    dir_hint or "none",
                )

            sm_config["vlm_midflight_rescue"] = bool(self._vlm_midflight_rescue)
            sm_config["e_enable_quality_gate"] = bool(self._e_enable_quality_gate)
            sm_config["g_scale_enable"] = bool(self._g_scale_enable)
            sm_config["g_center_enable"] = bool(self._g_center_enable)
            sm_config["g_clear_enable"] = bool(self._g_clear_enable)
            sm_config["e_clear_hover_settle_sec"] = float(self._e_clear_hover_settle_sec)
            sm_config["e_clear_hover_fut_timeout_sec"] = float(self._e_clear_hover_fut_timeout_sec)
            if getattr(self, "_external_deadline_wall", None) is not None:
                sm_config["external_deadline_wall"] = float(self._external_deadline_wall)

            # 成组超参：mission_config.json 顶层 lte_state_machine 任意键覆盖进状态机（与 LTEStateMachine.config 对齐）
            _lte_sm = self.config.get("lte_state_machine")
            if isinstance(_lte_sm, dict):
                for _k, _v in _lte_sm.items():
                    if _k == "description" or str(_k).startswith("_"):
                        continue
                    sm_config[str(_k)] = _v

            rel_anchor = (
                f"朝参照物飞行并建立中继，参照: {', '.join(anchor_query or [])}；"
                f"任务摘要: {user_command[:120]}"
            )
            rel_target = (
                f"接近并观察目标: {', '.join(target_query or [])}；"
                f"任务摘要: {user_command[:120]}"
            )

            vlm_for_geometry = self.vlm_client if self._vlm_midflight_rescue else None

            def search_anchor() -> Optional[Tuple[float, float, float]]:
                if not anchor_query:
                    return None
                return world_from_yolo_queries(
                    api,
                    yolo,
                    anchor_query,
                    conf_threshold=0.05,
                    min_area_ratio=0.00005,
                    pick_largest_normalized_area=True,
                    task="search",
                    feedback_cb=sm.update_detection_feedback if sm is not None else None,
                    vlm_client=vlm_for_geometry,
                    relation_text=rel_anchor,
                )

            def search_target() -> Optional[Tuple[float, float, float]]:
                if not target_query:
                    return None
                return world_from_yolo_queries(
                    api,
                    yolo,
                    target_query,
                    conf_threshold=0.03,
                    min_area_ratio=0.00008,
                    pick_largest_normalized_area=False,
                    task="inspect",
                    feedback_cb=sm.update_detection_feedback if sm is not None else None,
                    vlm_client=vlm_for_geometry,
                    relation_text=rel_target,
                )

            def downward_detect(img: np.ndarray) -> Optional[Dict[str, Any]]:
                if img is None or yolo is None or not target_query:
                    return None
                try:
                    dets = yolo.detect(
                        img,
                        custom_texts=target_query,
                        task="inspect",
                        conf_threshold=0.03,
                        min_area_ratio=0.00005,
                    )
                except Exception as e:
                    logger.debug("[NLRunner] downward_detect 异常: %s", e)
                    return None
                if not dets:
                    return None
                best = max(dets, key=lambda d: float(d.get("area_ratio", 0.0)))
                bbox = best.get("bbox")
                if bbox is None or len(bbox) < 4:
                    return None
                h, w = img.shape[:2]
                return {
                    "bbox": (
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    ),
                    "conf": float(best.get("confidence", 0.0)),
                    "image_hw": (int(h), int(w)),
                }

            sm = LTEStateMachine(
                api=self.api,
                search_anchor_fn=search_anchor,
                search_target_fn=search_target,
                run_vlm_fn=run_vlm if self.vlm_client is not None else None,
                vlm_client=self.vlm_client,
                downward_detect_fn=downward_detect,
                vlm_question=vlm_question,
                nl_command=user_command,
                fine_target=str(st.get("semantic_target") or ""),
                evidence_target=str(st.get("evidence_target") or ""),
                direction_hint=str(st.get("direction_hint") or st.get("goal") or ""),
                lease_owner="NLRunner",
                lease_ttl=25.0,
                evidence_snapshot_name=f"Final_Evidence_ST{idx}.jpg",
                config=sm_config,
            )
            is_success = sm.run()
            try:
                self._last_lte_diagnostics = sm.get_run_diagnostics()
            except Exception:
                self._last_lte_diagnostics = {"fail_hint": "diag_read_failed"}
            logger.info("子任务 %d/%d 结束，L-T-E 返回: %s", idx, total, is_success)
            if not is_success:
                return False
            prior_pos = self.get_current_position()

        return True

    def get_last_lte_diagnostics(self) -> Dict[str, Any]:
        return dict(getattr(self, "_last_lte_diagnostics", None) or {})

    def run_interactive(self) -> None:
        print("=" * 60)
        print("自然语言任务执行系统（L-T-E + YOLO-World）")
        print("=" * 60)
        print("\n输入自然语言指令；输入 quit / exit 退出\n")
        
        start_pos = self.get_current_position()
        if start_pos:
            print(f"当前位置: ({start_pos[0]:.2f}, {start_pos[1]:.2f}, {start_pos[2]:.2f})\n")
        
        while True:
            try:
                user_input = input("请输入指令: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ("quit", "exit", "q"):
                    print("退出系统")
                    break
                print(f"\n执行指令: {user_input}")
                success = self.execute_natural_language_command(
                    user_input, start_position=start_pos
                )
                print("✓ 任务执行成功\n" if success else "✗ 任务执行失败\n")
            except KeyboardInterrupt:
                print("\n\n用户中断")
                break
            except Exception as e:
                logger.error(f"执行失败: {e}")
                print(f"✗ 执行失败: {e}\n")
        
        if hasattr(self, "api"):
            try:
                self.api.client.armDisarm(False)
                self.api.client.enableApiControl(False)
            except Exception:
                pass


def main() -> None:
    import argparse
    
    parser = argparse.ArgumentParser(description="自然语言任务执行系统（L-T-E）")
    parser.add_argument("--config", type=str, default=None, help="配置文件 mission_config.json")
    parser.add_argument("--command", type=str, help="非交互：单条指令")
    parser.add_argument(
        "--no-vlm-midflight-rescue",
        action="store_true",
        help="论文消融：关闭飞行途中 VLM 兜底（强制覆盖 JSON lte_ablation.vlm_midflight_rescue）",
    )
    parser.add_argument(
        "--no-quality-gate",
        action="store_true",
        help="论文消融 w/o SG：关闭 E 阶段质量门（覆盖 lte_ablation.e_enable_quality_gate）",
    )
    args = parser.parse_args()
    
    setup_logging(log_dir=Path("logs"), log_level=logging.INFO)

    try:
        runner = NaturalLanguageRunner(
            args.config,
            vlm_midflight_rescue_override=(
                False if args.no_vlm_midflight_rescue else None
            ),
            e_enable_quality_gate_override=(
                False if args.no_quality_gate else None
            ),
        )
        if args.command:
            ok = runner.execute_natural_language_command(args.command)
            sys.exit(0 if ok else 1)
        runner.run_interactive()
    except Exception as e:
        logger.error(f"系统启动失败: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
