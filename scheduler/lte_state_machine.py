"""
L-T-E 节点式状态机：替代臃肿 demo 式 while 逻辑，单一职责分相执行。

不直接改写 AirSim RPC，统一通过注入的 api（AirSimAPI）与租约管理器交互。
"""

from __future__ import annotations

import math
import json
import random
import re
import threading
import time
from pathlib import Path
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

from api.airsim_api import AirSimAPI, safe_wait_future
from modules.control.control_lease import (
    acquire_lease,
    check_lease,
    get_current_lease_owner,
    release_lease,
)
from perception.quality_gates import EvidenceQualityGate, TargetToEvidenceGate
from modules.llm.eval_judge_prompts import (
    build_evidence_bool_prompt,
    build_evidence_count_prompt,
    build_l_quick_glance_prompt,
    build_t_gate_prompt,
    build_t_visible_check_prompt,
    extract_json_object,
    parse_gate_json_result,
    parse_quick_glance_json,
    parse_visible_check_json,
)
from utils.logger import get_logger

logger = get_logger()


class LTEPhase(Enum):
    PHASE_L_SEARCH = auto()
    PHASE_PROXY_APPROACH = auto()
    PHASE_T_SERVO = auto()
    PHASE_E_INSPECT = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class LTEWorldContext:
    """跨相共享的世界系状态（由 L→Proxy→T→E 逐步填充）。"""

    anchor_world: Optional[Tuple[float, float, float]] = None
    target_world: Optional[Tuple[float, float, float]] = None
    proxy_world: Optional[Tuple[float, float, float]] = None
    standoff_m: float = 12.0
    pan_index: int = 0
    proxy_arrived: bool = False
    proxy_retry_count: int = 0
    last_bbox: Optional[Tuple[float, float, float, float]] = None
    last_detection_conf: float = 0.0
    last_area_ratio: float = 0.0
    #: 与 last_bbox 同帧的图像尺寸 (H, W)，供 T 相显式刷新 g_TE 上下文。
    last_image_hw: Optional[Tuple[int, int]] = None
    #: Proxy 终局「锚点降级伺服」后为 True；T 相近场可豁免 g_TE，避免细粒度 query 永无检测框时卡死。
    is_fallback_triggered: bool = False
    #: 当前 target_world 是否主要由“语义意向点”驱动（非真实深度反投影）。
    target_from_intent: bool = False
    #: 最近一次 anchor_world 是否来自真实几何深度（False = 纯意向点，不可信任用于 Proxy 跳转）。
    is_anchor_depth_valid: bool = True
    #: 最近一次几何解算来源（depth_mid/ground_plane/bbox_pseudo_xxx/none...）
    last_geometry_method: str = "unknown"


class LTEStateMachine:
    """
    主线调度：每步获取控制租约 → 执行当前相 → 转移状态。

    可注入：
    - search_anchor_fn / search_target_fn：返回世界系位置或 None
    - pan_search_orientations_deg：Proxy 阶段机头扫描角度列表（假阳性过滤用）
    - run_vlm_fn：E 相最终判决（图像路径或 ndarray 由实现决定）
    """

    def __init__(
        self,
        api: AirSimAPI,
        g_te: Optional[TargetToEvidenceGate] = None,
        g_qual: Optional[EvidenceQualityGate] = None,
        lease_owner: str = "LTEStateMachine",
        lease_ttl: float = 5.0,
        search_anchor_fn: Optional[Callable[[], Optional[Tuple[float, float, float]]]] = None,
        search_target_fn: Optional[Callable[[], Optional[Tuple[float, float, float]]]] = None,
        move_to_fn: Optional[
            Callable[[Tuple[float, float, float], float], bool]
        ] = None,
        get_velocity_fn: Optional[Callable[[], np.ndarray]] = None,
        capture_inspection_image_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        run_vlm_fn: Optional[Callable[[np.ndarray, str], Any]] = None,
        vlm_client: Optional[Any] = None,
        downward_detect_fn: Optional[Callable[[np.ndarray], Optional[Dict[str, Any]]]] = None,
        vlm_question: str = "",
        nl_command: str = "",
        fine_target: str = "",
        evidence_target: str = "",
        direction_hint: str = "",
        pan_search_orientations_deg: Optional[List[float]] = None,
        standoff_m: float = 12.0,
        climb_altitude_m: float = 20.0,
        min_climb_before_search_m: float = 8.0,
        # 状态机调度阈值（支持参数与config双入口）
        l_streak_required: int = 3,
        l_watchdog_sec: float = 45.0,
        t_watchdog_sec: float = 150.0,
        proxy_watchdog_sec: float = 120.0,
        t_blind_frames_limit: int = 30,
        proxy_retry_limit: int = 3,
        l_intent_probe_trigger: int = 2,
        l_intent_probe_limit: int = 6,
        l_intent_probe_step_m: float = 6.0,
        l_area_proxy_threshold: float = 0.0015,
        l_pseudo_proxy_forward_m: float = 15.0,
        proxy_relation_early_pan_trigger: int = 3,
        t_vlm_prescreen_area: float = 0.005,
        t_vlm_prescreen_streak_need: int = 2,
        t_vlm_gate_retry_limit: int = 3,
        t_confirm_max_dist_m: float = 20.0,
        t_blind_approach_stop_dist_m: float = 8.0,
        t_blind_approach_speed_mps: float = 2.0,
        t_relation_probe_interval_frames: int = 8,
        t_null_target_recovery_limit: int = 5,
        max_l_escapes: int = 4,
        evidence_snapshot_name: str = "Final_Evidence_ST1.jpg",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config: Dict[str, Any] = dict(config or {})
        self.api = api
        self.g_te = g_te or TargetToEvidenceGate()
        self.g_qual = g_qual or EvidenceQualityGate()
        self._owner = lease_owner
        self._lease_ttl = float(lease_ttl)
        self._search_anchor = search_anchor_fn
        self._search_target = search_target_fn
        self._move_to = move_to_fn
        self._get_velocity = get_velocity_fn or self._default_get_velocity
        self._capture_image = capture_inspection_image_fn
        self._run_vlm = run_vlm_fn
        self._vlm_client = vlm_client
        self._downward_detect = downward_detect_fn
        self._vlm_question = vlm_question
        self._nl_command = str(nl_command or "").strip()
        self._fine_target = str(fine_target or "").strip()
        self._evidence_target = str(evidence_target or "").strip()
        self._direction_hint = str(direction_hint or "").strip().lower()
        self._pan_orientations = pan_search_orientations_deg or [-30.0, 0.0, 30.0, 60.0, -60.0]
        self.ctx = LTEWorldContext(standoff_m=standoff_m)
        self.state = LTEPhase.PHASE_L_SEARCH
        self._climb_altitude_m = float(climb_altitude_m)
        self._min_climb_m = float(min_climb_before_search_m)
        # T 相紧急直通 E：深度+YOLO 推点常在 ~1.0m 附近徘徊，严格 dist<1.0 会恒假
        self._t_emergency_snap_m = 1.2
        # IBVS：画面占比足够大且连续多帧稳定则进 E（不依赖米制 dist）
        self._t_ibvs_area_force = 0.08
        self._t_ibvs_streak_need = 5
        self._t_ibvs_large_streak = 0
        self._t_prev_area_ratio = 0.0
        self._t_blind_frames = 0
        # 可配置阈值（优先使用config覆盖）
        self._l_streak_required = int(self.config.get("l_streak_required", l_streak_required))
        self._l_watchdog_sec = float(self.config.get("l_watchdog_sec", l_watchdog_sec))
        self._t_watchdog_sec = float(self.config.get("t_watchdog_sec", 40.0))
        self._proxy_watchdog_sec = float(max(300.0, float(self.config.get("proxy_watchdog_sec", proxy_watchdog_sec))))
        self._t_blind_frames_limit = int(self.config.get("t_blind_frames_limit", t_blind_frames_limit))
        self._proxy_retry_limit = int(self.config.get("proxy_retry_limit", proxy_retry_limit))
        self._l_intent_probe_trigger = int(
            self.config.get("l_intent_probe_trigger", l_intent_probe_trigger)
        )
        self._l_intent_probe_limit = int(
            self.config.get("l_intent_probe_limit", l_intent_probe_limit)
        )
        self._l_intent_probe_step_m = float(
            self.config.get("l_intent_probe_step_m", l_intent_probe_step_m)
        )
        self._l_area_proxy_threshold = float(
            self.config.get("l_area_proxy_threshold", l_area_proxy_threshold)
        )
        self._l_pseudo_proxy_forward_m = float(
            self.config.get("l_pseudo_proxy_forward_m", l_pseudo_proxy_forward_m)
        )
        self._proxy_relation_early_pan_trigger = int(
            self.config.get("proxy_relation_early_pan_trigger", proxy_relation_early_pan_trigger)
        )
        self._t_vlm_prescreen_area = float(
            self.config.get("t_vlm_prescreen_area", t_vlm_prescreen_area)
        )
        self._t_vlm_prescreen_streak_need = int(
            self.config.get("t_vlm_prescreen_streak_need", t_vlm_prescreen_streak_need)
        )
        self._t_vlm_gate_retry_limit = int(
            self.config.get("t_vlm_gate_retry_limit", t_vlm_gate_retry_limit)
        )
        self._t_confirm_max_dist_m = float(
            self.config.get("t_confirm_max_dist_m", t_confirm_max_dist_m)
        )
        self._t_blind_approach_stop_dist_m = float(
            self.config.get("t_blind_approach_stop_dist_m", t_blind_approach_stop_dist_m)
        )
        self._t_blind_approach_speed_mps = float(
            self.config.get("t_blind_approach_speed_mps", t_blind_approach_speed_mps)
        )
        self._t_relation_probe_interval_frames = int(
            self.config.get("t_relation_probe_interval_frames", t_relation_probe_interval_frames)
        )
        self._t_null_target_recovery_limit = int(
            self.config.get("t_null_target_recovery_limit", t_null_target_recovery_limit)
        )
        self._max_l_escapes = int(self.config.get("max_l_escapes", max_l_escapes))
        #: 飞行途中 VLM 兜底（关则保留 T→E / E→DONE / E 内 CDQG）
        self._vlm_midflight_rescue = bool(self.config.get("vlm_midflight_rescue", True))
        #: 批量评测 soft deadline（time.time()）；到点后 FAILED 并带回诊断，避免父进程硬杀丢位姿
        self._external_deadline_wall: Optional[float] = None
        try:
            _ed = self.config.get("external_deadline_wall")
            if _ed is not None:
                self._external_deadline_wall = float(_ed)
        except Exception:
            self._external_deadline_wall = None
        #: 失败诊断计数（不改变控制律，只记账）
        self._diag_vli_calls = 0
        self._diag_sg_adjusts = 0
        self._diag_fail_hint = ""
        self._diag_deadline_hit = False
        # E 相兜底参数
        self.e_max_refine_steps = int(self.config.get("e_max_refine_steps", 5))
        self.e_best_shot_fallback = bool(self.config.get("e_best_shot_fallback", True))
        # E 相消融：是否启用质量门驱动的微调闭环（默认启用）
        self._e_enable_quality_gate = bool(self.config.get("e_enable_quality_gate", True))
        # E 相细粒度门控（论文 G_scale / G_center / G_clear）；默认全开，与 e_enable_quality_gate 组合使用
        self._g_scale_enable = bool(self.config.get("g_scale_enable", True))
        self._g_center_enable = bool(self.config.get("g_center_enable", True))
        self._g_clear_enable = bool(self.config.get("g_clear_enable", True))
        #: G_clear：hover 到位后额外 sleep 秒数（抑制运动模糊）；超参组 1 可扫此值
        self._e_clear_hover_settle_sec = float(self.config.get("e_clear_hover_settle_sec", 1.5))
        self._e_clear_hover_fut_timeout_sec = float(self.config.get("e_clear_hover_fut_timeout_sec", 2.0))
        # L相防抖：连续命中计数（迟滞环）
        self._l_target_streak = 0
        self._l_anchor_streak = 0
        # Phase watchdog 计时基准
        self._phase_start_mono = time.monotonic()
        self._l_phase_start_time = time.time()
        # T相防抖：死区 + yaw_rate 动量平滑（EMA）
        self._t_deadband_x = 0.05
        self._t_yaw_ema_alpha = 0.6
        self._last_yaw_rate = 0.0
        # Global debounce and stuck-state detection.
        self._collision_guard_time_s = 8.0
        self._consecutive_collisions = 0
        self._last_pos_for_stuck: Optional[np.ndarray] = None
        self._time_last_pos_recorded = time.time()
        # 定期心跳，缓解「感知耗时过长 → API call was not received → 安全悬停」
        self._lte_keepalive_interval_s = 0.5
        self._lte_last_keepalive_mono: float = 0.0
        # T->E VLM 门控重试计数；通过后归零
        self._t_vlm_gate_retry_count = 0
        # E 结算 VLM 原始答案，便于日志与上层对接
        self._final_vlm_answer = ""
        self._t_step_counter = 0
        self._t_null_target_recoveries = 0
        self._l_escape_count = 0
        self._l_intent_invalid_count = 0
        self._l_intent_probe_count = 0
        self._t_vlm_prescreen_streak = 0
        self._proxy_relation_reposition_done = False
        self._debug_evidence_dir = Path("debug_evidence")
        self._evidence_snapshot_name = str(evidence_snapshot_name or "Final_Evidence_ST1.jpg")
        self._t_force_downward_mode = False
        self._t_front_lost_since: Optional[float] = None
        self._t_spiral_step = 0
        self._t_last_locked_bbox: Optional[Tuple[float, float, float, float]] = None
        self._visual_lock_engaged = False
        self._visual_lock_target_world: Optional[Tuple[float, float, float]] = None
        self._t_enter_mono: Optional[float] = None
        self._t_settle_sec = 1.5
        self._t_ready_stable_streak = 0
        # T相感知-控制解耦：检测低频更新，控制高频复用缓存
        self._t_perception_interval_s = float(self.config.get("t_perception_interval_s", 0.5))
        self._t_last_perception_mono = 0.0
        # T相 target_world 丢失时的主动微动作脱困状态
        self._t_null_target_since: Optional[float] = None
        self._t_micro_escape_step = 0
        self._t_micro_last_mono = 0.0
        # T相无框盲搜监控与主动抢断
        self._t_no_bbox_since: Optional[float] = None
        self._t_last_vlm_early_gate_mono = 0.0
        self._t_last_head_sweep_mono = 0.0
        self._t_head_sweep_dir = 1.0
        # T 相：水平转角累计后下视 RGB 抢断；E 相：是否由下视发现
        self._t_horizon_yaw_accum_deg = 0.0
        self._t_last_yaw_sample_deg: Optional[float] = None
        self._t_downward_rgb_scan_attempted = False
        self.found_via_downward = False
        self._t_start_z: Optional[float] = None
        self._t_area_stag_max = 0.0
        self._t_area_stag_last_improve_mono = 0.0
        # L相 VLM 快瞥（仅在前期无检出时触发，避免无效大扫视）
        self._l_quick_glance_interval_s = float(self.config.get("l_quick_glance_interval_s", 10.0))
        self._l_last_quick_glance_mono = 0.0
        self._l_quick_glance_count = 0
        self._l_quick_glance_max = int(self.config.get("l_quick_glance_max", 2))
        # L 相：高于该 NED Z（更负=越高）且前视双无检出时，触发一次下视+阶梯下降（多摄矩阵）
        self._l_multiview_z_threshold = float(self.config.get("l_multiview_z_threshold", -8.0))
        #: 进入 L 后至少经过此时长才允许多摄，避免首帧即下降打乱节奏
        self._l_multiview_min_phase_sec = float(self.config.get("l_multiview_min_phase_sec", 12.0))
        #: 下视结果只有达到该置信度才写入 last_bbox，防止地面纹理假阳污染 Proxy/前探
        self._l_downward_feedback_min_conf = float(self.config.get("l_downward_feedback_min_conf", 0.22))
        self._l_high_alt_multiview_done = False
        # L/Proxy 旋转收益熔断：连续旋转无收益后执行一次小幅视差平移（Parallax）
        self._rotation_yield_fuse_steps = int(self.config.get("rotation_yield_fuse_steps", 2))
        self._parallax_dx_m = float(self.config.get("parallax_dx_m", 3.0))
        self._parallax_dy_m = float(self.config.get("parallax_dy_m", 3.0))
        self._rigid_conf_threshold = float(self.config.get("rigid_conf_threshold", 0.08))
        # 软化门控：L->Proxy 更早放行，Proxy->T 维持严格
        self._transition_target_min_conf = float(self._rigid_conf_threshold)
        self._transition_anchor_min_conf = float(self.config.get("transition_anchor_min_conf", 0.05))
        self._transition_anchor_center_drift_px = float(
            self.config.get("transition_anchor_center_drift_px", 18.0)
        )
        self._transition_anchor_min_area = float(self.config.get("transition_anchor_min_area", 0.004))
        self._relation_initial_lateral_dy_m = float(self.config.get("relation_initial_lateral_dy_m", 5.0))
        # Neuro-Symbolic 快慢级联：YOLO停滞计数与VLM统帅抢断
        self.stagnation_counter = 0
        self._stagnation_takeover_threshold = int(self.config.get("stagnation_takeover_threshold", 2))
        self._stagnation_takeover_interval_s = float(self.config.get("stagnation_takeover_interval_s", 8.0))
        self._stagnation_last_takeover_mono = 0.0
        self._stagnation_prev_bbox: Optional[Tuple[float, float, float, float]] = None
        self._stagnation_prev_area_ratio = 0.0
        self._takeover_triggered_this_tick = False
        self._takeover_tiny_motion_streak = 0
        # L/Proxy 信息增益评分与“平移优先”编排状态
        self._info_gain_best_conf = 0.0
        self._info_gain_prev_area = 0.0
        self._info_gain_no_gain_streak = 0
        self._l_translation_stage = 0
        self._l_pipeline_rounds = 0
        self._proxy_translation_stage = 0
        self._l_anchor_prev_center: Optional[Tuple[float, float]] = None
        # L 相顺序管线完成后，经过一段无发现时间才允许 Watchdog 兜底介入
        self._l_pipeline_exhausted_since: Optional[float] = None
        self._l_watchdog_arm_after_pipeline_sec = float(
            self.config.get("l_watchdog_arm_after_pipeline_sec", 12.0)
        )
        self._l_watchdog_log_counter = 0
        # T相：VLM空间提示点平滑，抑制 target_world 横跳导致 IBVS streak 始终归零
        self._ema_vlm_target_world: Optional[Tuple[float, float, float]] = None
        self._ema_vlm_alpha = float(self.config.get("ema_vlm_alpha", 0.4))
        self._vlm_target_step_clip_xy_m = float(self.config.get("vlm_target_step_clip_xy_m", 3.0))
        self._vlm_target_step_clip_z_m = float(self.config.get("vlm_target_step_clip_z_m", 2.0))
        self._proxy_rotation_no_yield_count = 0
        self._watchdog_rotation_no_yield_count = 0
        self._proxy_relation_initial_lateral_done = False
        self._last_reposition_used_vlm_vector = False

    def _has_collision(self) -> bool:
        try:
            info = self.api._rpc_state(self.api.client_state.simGetCollisionInfo)
            return bool(getattr(info, "has_collided", False))
        except Exception:
            return False

    def _check_collision_armor(self, start_mono: float) -> bool:
        """
        返回 True 表示触发致命碰撞（应终止任务）。
        规则：8s防抖后，连续碰撞>=3 且 1.5s位移<0.3m。
        """
        now_mono = time.monotonic()
        if (now_mono - start_mono) <= float(self._collision_guard_time_s):
            return False
        pos = self.api.get_position()
        if pos is None or len(pos) < 3:
            return False
        curr = np.asarray([float(pos[0]), float(pos[1]), float(pos[2])], dtype=float)
        if self._has_collision():
            self._consecutive_collisions += 1
        else:
            self._consecutive_collisions = 0

        now_wall = time.time()
        if self._last_pos_for_stuck is None:
            self._last_pos_for_stuck = curr
            self._time_last_pos_recorded = now_wall
            return False
        if (now_wall - self._time_last_pos_recorded) >= 1.5:
            dist_moved = float(np.linalg.norm(curr - self._last_pos_for_stuck))
            self._last_pos_for_stuck = curr
            self._time_last_pos_recorded = now_wall
            if self._consecutive_collisions >= 3 and dist_moved < 0.3:
                logger.error("💥 状态机确认发生致命碰撞，任务终止！(1.5s位移=%.2fm)", dist_moved)
                return True
        return False

    @property
    def PAN_ANGLES(self) -> List[float]:
        """Proxy 相原地扫视偏航角序列（度），相对机头指向 Anchor 的基准航向。"""

        return self._pan_orientations

    def _default_get_velocity(self) -> np.ndarray:
        try:
            v = self.api.get_velocity()
            if v is None:
                return np.zeros(3, dtype=float)
            return np.array(v[:3], dtype=float)
        except Exception:
            return np.zeros(3, dtype=float)

    def _current_yaw_deg(self) -> Optional[float]:
        try:
            from utils.quaternion_utils import quaternion_to_yaw

            ori = self.api.get_orientation()
            if ori is None or len(ori) < 4:
                return None
            return float(quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=True))
        except Exception:
            return None

    @staticmethod
    def _angle_diff_deg(a_deg: float, b_deg: float) -> float:
        """最小角差（-180, 180]。"""
        d = (float(b_deg) - float(a_deg) + 180.0) % 360.0 - 180.0
        return d

    def _reset_e_refine_cache(self) -> None:
        """重置 E 阶段历史最佳缓存，避免跨轮次状态污染。"""
        self._e_best_score = -float("inf")
        self._e_best_img = None
        self._e_refine_attempts = 0

    def _capture_current_image(self) -> Optional[np.ndarray]:
        img = None
        if self._capture_image is not None:
            img = self._capture_image()
        if img is None:
            try:
                img = self.api.get_front_rgb()
            except Exception:
                img = None
        return img

    def _save_debug_evidence_frame(
        self,
        phase: str,
        event: str,
        dist_m: Optional[float] = None,
        method: str = "",
        rejected_bbox: Optional[Tuple[float, float, float, float]] = None,
        kept_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        if cv2 is None:
            return
        img = self._capture_current_image()
        if img is None:
            return
        try:
            self._debug_evidence_dir.mkdir(parents=True, exist_ok=True)
            canvas = img.copy()
            if self.ctx.last_bbox is not None:
                x1, y1, x2, y2 = [int(round(float(v))) for v in self.ctx.last_bbox]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if kept_bbox is not None:
                kx1, ky1, kx2, ky2 = [int(round(float(v))) for v in kept_bbox]
                cv2.rectangle(canvas, (kx1, ky1), (kx2, ky2), (0, 255, 0), 2)
            if rejected_bbox is not None:
                rx1, ry1, rx2, ry2 = [int(round(float(v))) for v in rejected_bbox]
                cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
            text = f"{phase}/{event}"
            if dist_m is not None:
                text += f" d={float(dist_m):.1f}m"
            if method:
                text += f" {method}"
            cv2.putText(
                canvas,
                text,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            ts = int(time.time() * 1000)
            if dist_m is None:
                fname = f"{phase}_{event}_{method}_{ts}.jpg"
            else:
                fname = f"{phase}_{event}_{int(round(float(dist_m)))}m_{method}_{ts}.jpg"
            fpath = (self._debug_evidence_dir / fname).resolve()
            logger.info("[ImageSave] 准备保存证据图到: %s", str(fpath))
            ok = cv2.imwrite(str(fpath), canvas)
            if ok:
                logger.info("[ImageSave] 证据图保存成功: %s", str(fpath))
            else:
                logger.error("[ImageSave] 证据图保存失败（cv2.imwrite 返回 False）: %s", str(fpath))
        except Exception as e:
            logger.error("[ImageSave] 证据图保存异常: %s", e)

    def _save_e_vlm_input_snapshot(
        self,
        img: np.ndarray,
        *,
        dist_m: float,
        area_ratio: float,
        method: str,
    ) -> None:
        """仅在 E->VLM 前保存一张干净证据图。"""
        if cv2 is None or img is None:
            return
        try:
            self._debug_evidence_dir.mkdir(parents=True, exist_ok=True)
            canvas = img.copy()
            if self.ctx.last_bbox is not None:
                x1, y1, x2, y2 = [int(round(float(v))) for v in self.ctx.last_bbox]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"Dist: {float(dist_m):.1f}m, Area: {float(area_ratio):.4f}, Method: {str(method)}"
            cv2.putText(
                canvas,
                text,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            fpath = (self._debug_evidence_dir / self._evidence_snapshot_name).resolve()
            logger.info("[ImageSave] 准备保存证据图到: %s", str(fpath))
            ok = cv2.imwrite(str(fpath), canvas)
            if ok:
                logger.info("[ImageSave] 证据图保存成功: %s", str(fpath))
            else:
                logger.error("[ImageSave] 证据图保存失败（cv2.imwrite 返回 False）: %s", str(fpath))
        except Exception as e:
            logger.error("[ImageSave] 证据图保存异常: %s", e)

    def _wait_future_with_keepalive(
        self,
        fut: Any,
        timeout_sec: float,
        poll_s: float = 0.1,
        control_heartbeat: bool = True,
    ) -> bool:
        """等待 Future 期间保活；可选仅续租避免覆盖当前机动指令。"""
        if fut is None:
            return True
        t0 = time.monotonic()
        while (time.monotonic() - t0) < float(timeout_sec):
            if control_heartbeat:
                self._lte_pulse_keepalive_if_due()
            else:
                # 仅续租，不额外发 move/hover 指令，避免打断正在执行的旋转/盲飞动作
                acquire_lease(self._owner, ttl=self._lease_ttl)
            try:
                done_m = getattr(fut, "is_done", None)
                has_res = getattr(fut, "has_result", None)
                if (callable(done_m) and done_m()) or (callable(has_res) and has_res()):
                    return True
            except Exception:
                pass
            time.sleep(float(poll_s))
        return False

    def _run_vlm_with_keepalive(
        self,
        img: np.ndarray,
        question: str,
        timeout_sec: float = 25.0,
    ) -> Any:
        """VLM 阻塞请求改为线程轮询，轮询期间持续 keepalive。"""
        if self._run_vlm is None:
            return ""
        holder: Dict[str, Any] = {"ans": None, "err": None}

        def _worker() -> None:
            try:
                holder["ans"] = self._run_vlm(img, question)
            except Exception as e:
                holder["err"] = e

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        t0 = time.monotonic()
        while th.is_alive():
            self._lte_pulse_keepalive_if_due()
            if (time.monotonic() - t0) > float(timeout_sec):
                raise TimeoutError(f"VLM request timeout>{timeout_sec:.1f}s")
            time.sleep(0.2)
        if holder["err"] is not None:
            raise holder["err"]
        return holder["ans"]

    def _extract_first_json_block(self, text: str) -> Optional[str]:
        obj = extract_json_object(text)
        if obj is None:
            return None
        try:
            return json.dumps(obj, ensure_ascii=False)
        except Exception:
            return None

    def _coerce_vlm_result(self, ans: Any) -> Optional[bool]:
        parsed, _ = parse_gate_json_result(ans)
        if isinstance(parsed, bool):
            return parsed
        txt_raw = str(ans or "").strip()
        if not txt_raw:
            return None
        blk = self._extract_first_json_block(txt_raw)
        if not blk:
            return None
        try:
            obj = json.loads(blk)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        if "result" not in obj:
            return None
        rv = obj.get("result")
        if isinstance(rv, bool):
            return bool(rv)
        if isinstance(rv, str):
            lv = rv.strip().lower()
            if lv in ("true", "yes", "y", "是", "存在"):
                return True
            if lv in ("false", "no", "n", "否", "不存在"):
                return False
        return None

    def _is_vlm_yes(self, ans: Any) -> bool:
        # 1) JSON 结构化结果优先
        parsed = self._coerce_vlm_result(ans)
        if parsed is not None:
            return bool(parsed)
        # 2) 严格正则兜底（避免全量字符串精确匹配）
        txt = str(ans or "").strip().lower()
        if not txt:
            return False
        if re.search(r"\b(no|false)\b|否|不存在|看不|不清楚|无法", txt):
            return False
        return re.search(r"\b(yes|true)\b|是的|存在|看到了|可以看到", txt) is not None

    def _build_t_gate_question(self) -> str:
        tgt = (self._fine_target or self._evidence_target or "target object")
        return build_t_gate_prompt(tgt)

    def _build_evidence_question(self) -> str:
        if self._is_count_task():
            return build_evidence_count_prompt(self._nl_command or self._evidence_target or "")
        if self._vlm_question:
            return build_evidence_bool_prompt(self._vlm_question)
        if self._nl_command:
            return build_evidence_bool_prompt(
                f"Please answer the original mission using only this image: {self._nl_command}"
            )
        if self._evidence_target:
            t = self._evidence_target.replace("_", " ").strip()
            return build_evidence_bool_prompt(f"What is the state of the {t} in this image?")
        return build_evidence_bool_prompt("Please provide the final inspection result for this image.")

    def _is_count_task(self) -> bool:
        ev = str(self._evidence_target or "").strip().lower()
        cmd = str(self._nl_command or "").strip().lower()
        if ev in ("count", "number", "quantity"):
            return True
        keys = ("how many", "count", "number of", "数量", "多少", "几个")
        return any(k in cmd for k in keys)

    def _parse_vlm_count(self, ans: Any) -> Optional[int]:
        parsed, _ = parse_gate_json_result(ans)
        if isinstance(parsed, int):
            return int(max(0, parsed))
        txt_raw = str(ans or "").strip()
        if not txt_raw:
            return None
        blk = self._extract_first_json_block(txt_raw)
        if blk is not None:
            try:
                obj = json.loads(blk)
                if isinstance(obj, dict) and "result" in obj:
                    rv = obj.get("result")
                    if isinstance(rv, (int, float)):
                        return int(max(0, round(float(rv))))
                    if isinstance(rv, str):
                        m = re.search(r"\d+", rv)
                        if m:
                            return int(m.group(0))
            except Exception:
                pass
        m2 = re.search(r"\b\d+\b", txt_raw)
        if m2:
            return int(m2.group(0))
        word_map = {
            "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        }
        low = txt_raw.lower()
        for w, n in word_map.items():
            if re.search(rf"\b{w}\b", low):
                return n
        return None

    def _stabilize_before_vlm_gate(self) -> None:
        """门控前短暂停稳，避免运动模糊影响 VLM 判决。"""
        pos = self.api.get_position()
        if pos is None or len(pos) < 3:
            return
        try:
            # 优先 hover，满足“门控前悬停”要求
            hf = self.api.hover(owner=self._owner)
            if hf is not None:
                self._wait_future_with_keepalive(hf, timeout_sec=1.0, poll_s=0.1)
        except Exception:
            pass
        try:
            # 再发一条零速体轴指令作为兜底稳态
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=0.0,
                vy_body=0.0,
                z_target=float(pos[2]),
                yaw_rate=0.0,
                duration=0.4,
                tag="VLM_Gate_Hold",
                owner=self._owner,
            )
            if fut is not None:
                self._wait_future_with_keepalive(fut, timeout_sec=1.0, poll_s=0.1)
        except Exception:
            pass

    def _t_gate_explore_step(self) -> None:
        """T->E 被否决后的小幅探索动作：轻微左右摆头。"""
        pos = self.api.get_position()
        if pos is None or len(pos) < 3:
            return
        yaw_rate = 0.35 if (self._t_vlm_gate_retry_count % 2 == 1) else -0.35
        try:
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=0.0,
                vy_body=0.0,
                z_target=float(pos[2]),
                yaw_rate=float(yaw_rate),
                duration=0.6,
                tag="T_VLM_Gate_Explore",
                owner=self._owner,
            )
            if fut is not None:
                self._wait_future_with_keepalive(fut, timeout_sec=1.2, poll_s=0.1)
        except Exception:
            pass

    def _compute_glide_z_target(self, dist_xy: float, current_z: float) -> float:
        """
        战术下降（Glide Slope）:
        - dist_xy >= 25m -> 高度 15m
        - dist_xy <= 5m  -> 高度 4.5m
        - 其间线性插值
        """
        if dist_xy >= 25.0:
            desired_alt_m = 15.0
        elif dist_xy <= 5.0:
            desired_alt_m = 4.5
        else:
            # 25m->15m, 5m->4.5m
            k = (dist_xy - 5.0) / 20.0
            desired_alt_m = 4.5 + k * (15.0 - 4.5)
        desired_z = -float(desired_alt_m)  # NED: z<0 表示离地高度
        # 限制单步爬降量，避免抖动
        return float(current_z + np.clip(desired_z - current_z, -0.5, 0.5))

    def _get_downward_rgb(self) -> Optional[np.ndarray]:
        """
        下视图像获取兜底：
        1) 若存在 get_bottom_rgb() 则优先使用
        2) 若存在 get_camera_image("DownwardRGB") 则使用
        3) 否则回退到 get_rgb_images / get_all_rgb_images
        """
        try:
            get_bottom = getattr(self.api, "get_bottom_rgb", None)
            if callable(get_bottom):
                img = get_bottom()
                if img is not None:
                    return img
        except Exception:
            pass
        try:
            get_cam = getattr(self.api, "get_camera_image", None)
            if callable(get_cam):
                img = get_cam("DownwardRGB")
                if img is not None:
                    return img
        except Exception:
            pass
        try:
            rgb_pair = self.api.get_rgb_images()
            if rgb_pair is not None and len(rgb_pair) >= 2 and rgb_pair[1] is not None:
                return rgb_pair[1]
        except Exception:
            pass
        try:
            imgs = self.api.get_all_rgb_images()
            if isinstance(imgs, dict):
                return imgs.get("downward")
        except Exception:
            pass
        return None

    def _try_downward_fallback_track(self, dist_xy: float, z_target: float, force_handover: bool = False) -> bool:
        """
        下视兜底：近场前视丢框时，尝试下视 YOLO 检测并输出平移控制。
        返回 True 表示本 tick 已处理控制指令。
        """
        handover_dist = 10.0 if force_handover else 7.0
        if dist_xy >= handover_dist and float(self.ctx.last_area_ratio) <= 0.015:
            return False
        if self._downward_detect is None:
            return False
        if (not force_handover) and self.ctx.last_area_ratio > 1e-5:
            return False
        if (not force_handover) and self._t_blind_frames < 2:
            return False
        down = self._get_downward_rgb()
        if down is None:
            return False
        try:
            det = self._downward_detect(down)
        except Exception as e:
            logger.debug("LTE T: 下视检测回调异常（%s）", e)
            return False
        if not det:
            return False
        bb = det.get("bbox")
        hw = det.get("image_hw")
        if bb is None or hw is None:
            return False
        h, w = int(hw[0]), int(hw[1])
        if h <= 0 or w <= 0:
            return False
        x1, y1, x2, y2 = bb
        cx = 0.5 * (float(x1) + float(x2)) / float(w)
        cy = 0.5 * (float(y1) + float(y2)) / float(h)
        dx = float(cx - 0.5)
        dy = float(cy - 0.5)
        # 简单 XY 平移律：中心偏差转机体系平移速度
        vx_body = float(np.clip(-dy * 1.8, -1.0, 1.0))
        vy_body = float(np.clip(dx * 1.8, -1.0, 1.0))
        # 强制交接：缓慢下探，促使目标在下视视野中放大
        z_cmd = float(z_target)
        try:
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=vx_body,
                vy_body=vy_body,
                z_target=z_cmd,
                yaw_rate=0.0,
                duration=0.3,
                tag="T_DownwardFallback",
                owner=self._owner,
            )
            if fut is not None:
                self._wait_future_with_keepalive(
                    fut,
                    timeout_sec=0.8,
                    poll_s=0.1,
                    control_heartbeat=False,
                )
            logger.info(
                "[Gate] 下视%s接管：dist_xy=%.2fm, dx=%.3f dy=%.3f -> vx=%.2f vy=%.2f z=%.2f",
                "强制" if force_handover else "兜底",
                dist_xy,
                dx,
                dy,
                vx_body,
                vy_body,
                z_cmd,
            )
            return True
        except Exception as e:
            logger.debug("LTE T: 下视兜底控制失败（%s）", e)
            return False

    def _is_ground_object_task(self) -> bool:
        txt = f"{self._fine_target} {self._evidence_target} {self._nl_command}".lower()
        keys = ("bench", "chair", "trash", "can", "car", "vehicle", "field", "sports", "椅", "长椅", "垃圾桶", "车", "场")
        return any(k in txt for k in keys)

    def _downward_spiral_search_step(self, z_target: float) -> None:
        """下视永久接管后：围绕当前位置做小半径螺旋搜索。"""
        self._t_spiral_step += 1
        k = self._t_spiral_step
        radius = float(min(2.0, 0.25 + 0.08 * k))
        ang = float((k * 37.0) % 360.0)
        ang_r = math.radians(ang)
        vx = float(np.clip(math.cos(ang_r) * radius, -1.0, 1.0))
        vy = float(np.clip(math.sin(ang_r) * radius, -1.0, 1.0))
        try:
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=vx,
                vy_body=vy,
                z_target=float(z_target),
                yaw_rate=0.0,
                duration=0.4,
                tag="T_DownwardSpiral",
                owner=self._owner,
            )
            if fut is not None:
                self._wait_future_with_keepalive(fut, timeout_sec=0.9, poll_s=0.1, control_heartbeat=False)
            logger.info("[Gate] 下视螺旋搜索 step=%d r=%.2f ang=%.1f° v=(%.2f,%.2f) z=%.2f", k, radius, ang, vx, vy, float(z_target))
        except Exception as e:
            logger.warning("LTE T: 下视螺旋搜索失败（%s）", e)

    def _active_spatial_escape(self) -> bool:
        """
        L 阶段主动脱困：
        - 先抬到安全搜索高度（>=15m AGL）
        - 再沿随机方向盲飞约 10~15m
        """
        if self._l_escape_count >= self._max_l_escapes:
            logger.error("❌ [主动脱困] 已达到最大盲飞脱困次数(%d)，确认地图内无目标。", self._max_l_escapes)
            self.state = LTEPhase.FAILED
            return False

        pos = self.api.get_position()
        if pos is None or len(pos) < 3:
            logger.warning("[主动脱困] 无法读取当前位置，放弃本次位移脱困。")
            return False

        # 1) 保高：搜索期至少 15m AGL（NED: z<=-15）
        cur_z = float(pos[2])
        safe_z = min(cur_z, -15.0)
        if safe_z != cur_z:
            try:
                fut_h = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                    vx_body=0.0,
                    vy_body=0.0,
                    z_target=float(safe_z),
                    yaw_rate=0.0,
                    duration=1.2,
                    tag="L_Escape_Climb",
                    owner=self._owner,
                )
                self._wait_future_with_keepalive(fut_h, timeout_sec=2.0, poll_s=0.1)
            except Exception:
                pass

        # 2) 随机方向：基于当前朝向 ±90° 扰动
        yaw_base = 0.0
        try:
            from utils.quaternion_utils import quaternion_to_yaw

            ori = self.api.get_orientation()
            if ori is not None and len(ori) >= 4:
                yaw_base = float(quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=False))
        except Exception:
            yaw_base = 0.0
        escape_yaw = float(yaw_base + random.uniform(-math.pi / 2.0, math.pi / 2.0))

        # 3) 盲飞参数：3m/s * 3.5~4.5s -> 约10~13.5m
        speed = 3.0
        duration = float(random.uniform(3.5, 4.5))
        vx = float(speed * math.cos(escape_yaw))
        vy = float(speed * math.sin(escape_yaw))
        est_dist = float(speed * duration)

        ok = False
        start_pos = self.api.get_position()
        start_vec: Optional[np.ndarray] = None
        if start_pos is not None and len(start_pos) >= 3:
            start_vec = np.asarray([float(start_pos[0]), float(start_pos[1]), float(start_pos[2])], dtype=float)
        try:
            fut = self.api.move_by_velocity_with_yaw(
                vx=vx,
                vy=vy,
                vz=0.0,
                yaw=escape_yaw,
                duration=duration,
                tag="L_Escape_BlindFly",
                owner=self._owner,
            )
            # 盲飞完成判定：位移量优先，不依赖 Future done
            t0 = time.monotonic()
            while (time.monotonic() - t0) < (duration + 0.3):
                acquire_lease(self._owner, ttl=self._lease_ttl)
                try:
                    done_m = getattr(fut, "is_done", None)
                    has_res = getattr(fut, "has_result", None)
                    if (callable(done_m) and done_m()) or (callable(has_res) and has_res()):
                        break
                except Exception:
                    pass
                time.sleep(0.1)
        except Exception:
            pass

        dist_moved = 0.0
        end_pos = self.api.get_position()
        if start_vec is not None and end_pos is not None and len(end_pos) >= 3:
            end_vec = np.asarray([float(end_pos[0]), float(end_pos[1]), float(end_pos[2])], dtype=float)
            dist_moved = float(np.linalg.norm(end_vec - start_vec))
            # 严格验收：仅真实位移超过阈值才判定成功
            if dist_moved > 2.0:
                ok = True

        self._l_escape_count += 1
        if ok:
            logger.warning(
                "🚀 [主动脱困] 原地扫视无果，盲飞验收通过（估计 %.1fm, 实际位移 %.2fm, 第 %d/%d 次），重置 L 阶段时钟并开启新一轮搜索！",
                est_dist,
                dist_moved,
                self._l_escape_count,
                self._max_l_escapes,
            )
        else:
            logger.warning(
                "⚠️ [主动脱困] 盲飞位移不足（实际 %.2fm, 阈值 2.00m，第 %d/%d 次），仍重置 L 阶段时钟继续搜索。",
                dist_moved,
                self._l_escape_count,
                self._max_l_escapes,
            )

        self._l_anchor_streak = 0
        self._l_target_streak = 0
        self.state = LTEPhase.PHASE_L_SEARCH
        self._phase_start_mono = time.monotonic()
        return True

    def _active_intent_anchor_probe(
        self,
        current_pos: Tuple[float, float, float],
        anchor_pos: Tuple[float, float, float],
    ) -> bool:
        """
        L 相意向点前探：
        - 不直接切 Proxy，先朝 anchor 意向方向前探一步，尝试换视角拿到真实深度。
        - 仅靠真实位移验收，避免 Future 假超时造成误判。
        """
        cur = np.asarray(current_pos, dtype=float).reshape(3)
        anc = np.asarray(anchor_pos, dtype=float).reshape(3)
        vec_xy = anc[:2] - cur[:2]
        dist_xy = float(np.linalg.norm(vec_xy))
        if dist_xy < 1e-3:
            logger.warning("[Phase L] 意向点前探取消：方向向量过小。")
            return False

        # 语义前探采用固定步长（默认 6m），不再受意向点瞬时距离缩短影响。
        step_m = float(max(2.5, self._l_intent_probe_step_m))
        speed = 3.0
        duration = float(max(1.0, min(2.5, step_m / speed)))
        # 关键：基于 bbox 中心偏移进行 yaw 对齐，避免“沿当前机头硬推”。
        yaw_cmd = math.atan2(float(vec_xy[1]), float(vec_xy[0]))
        yaw_delta_deg = 0.0
        if self.ctx.last_bbox is not None and self.ctx.last_image_hw is not None:
            try:
                from utils.quaternion_utils import quaternion_to_yaw

                bb = self.ctx.last_bbox
                _, w = int(self.ctx.last_image_hw[0]), int(self.ctx.last_image_hw[1])
                if bb is not None and w > 0:
                    cx = 0.5 * (float(bb[0]) + float(bb[2]))
                    dx_norm = (cx / float(w)) - 0.5
                    # 画面水平偏移 -> yaw 修正（限幅 ±25°）
                    yaw_delta_deg = max(-25.0, min(25.0, float(dx_norm) * 50.0))
                    ori = self.api.get_orientation()
                    if ori is not None and len(ori) >= 4:
                        yaw_now = float(
                            quaternion_to_yaw(
                                ori[0], ori[1], ori[2], ori[3], degrees=False
                            )
                        )
                        yaw_cmd = yaw_now + math.radians(yaw_delta_deg)
            except Exception:
                pass
        tx = float(cur[0] + math.cos(yaw_cmd) * step_m)
        ty = float(cur[1] + math.sin(yaw_cmd) * step_m)
        tz = float(cur[2])

        start_pos = self.api.get_position()
        start_vec: Optional[np.ndarray] = None
        if start_pos is not None and len(start_pos) >= 3:
            start_vec = np.asarray([float(start_pos[0]), float(start_pos[1]), float(start_pos[2])], dtype=float)
        try:
            fut = self.api.move_to_position(
                x=tx,
                y=ty,
                z=tz,
                velocity=4.0,
                yaw=math.degrees(float(yaw_cmd)),
                owner=self._owner,
            )
            t0 = time.monotonic()
            timeout_s = max(8.0, step_m / 2.0 + 2.0)
            while (time.monotonic() - t0) < timeout_s:
                acquire_lease(self._owner, ttl=self._lease_ttl)
                # 前探执行中仅续租，不发零速心跳，避免覆盖 L_IntentProbe 机动指令
                self._lte_pulse_keepalive_if_due(control_heartbeat=False)
                try:
                    done_m = getattr(fut, "is_done", None)
                    has_res = getattr(fut, "has_result", None)
                    if (callable(done_m) and done_m()) or (callable(has_res) and has_res()):
                        break
                except Exception:
                    pass
                time.sleep(0.1)
        except Exception as e:
            logger.warning("[Phase L] 意向点前探执行异常: %s", e)
            return False

        moved = 0.0
        end_pos = self.api.get_position()
        if start_vec is not None and end_pos is not None and len(end_pos) >= 3:
            end_vec = np.asarray([float(end_pos[0]), float(end_pos[1]), float(end_pos[2])], dtype=float)
            moved = float(np.linalg.norm(end_vec - start_vec))
        logger.info("[Phase L] 意向点前探结束：实际位移=%.2fm", moved)
        ok = moved > 1.0
        if ok:
            logger.info(
                "[Phase L] 意向点前探成功：计划步长=%.2fm, 实际位移=%.2fm, yaw修正=%.1f°，继续搜索以获取有效深度。",
                step_m,
                moved,
                yaw_delta_deg,
            )
            self._phase_start_mono = time.monotonic()
        else:
            logger.warning(
                "[Phase L] 意向点前探位移不足：计划步长=%.2fm, 实际位移=%.2fm, yaw修正=%.1f°。",
                step_m,
                moved,
                yaw_delta_deg,
            )
        return ok

    def _attempt_t_to_e_with_vlm_gate(self, reason: str) -> bool:
        """
        Target Confirmation Gate:
        - 先停稳
        - 截图
        - 阻塞式调用 VLM 做 yes/no 复核
        """
        logger.info("[VLM Gate] 正在验证 T->E 切换... reason=%s", reason)
        if self._run_vlm is None:
            logger.warning("[VLM Gate] 未配置 VLM 回调，按兼容路径直接放行 T->E。")
            self._t_vlm_gate_retry_count = 0
            return True

        self._stabilize_before_vlm_gate()
        img = self._capture_current_image()
        if img is None:
            self._t_vlm_gate_retry_count += 1
            logger.warning(
                "[VLM Gate] T->E 验证失败：未获取到图像（retry=%d/%d），保持 T 阶段。",
                self._t_vlm_gate_retry_count,
                self._t_vlm_gate_retry_limit,
            )
            self._t_gate_explore_step()
            return False

        question = self._build_t_gate_question()
        try:
            ans = self._run_vlm_with_keepalive(img, question, timeout_sec=25.0)
        except Exception as e:
            self._t_vlm_gate_retry_count += 1
            logger.warning(
                "[VLM Gate] T->E 验证异常: %s（retry=%d/%d），保持 T 阶段。",
                e,
                self._t_vlm_gate_retry_count,
                self._t_vlm_gate_retry_limit,
            )
            self._t_gate_explore_step()
            return False

        if self._is_vlm_yes(ans):
            logger.info("[VLM Gate] T->E 验证通过：VLM=%s", ans)
            self._t_vlm_gate_retry_count = 0
            return True

        self._t_vlm_gate_retry_count += 1
        logger.warning(
            "[VLM Gate] T->E 验证拒绝：VLM=%s（retry=%d/%d），继续 T 阶段搜索。",
            ans,
            self._t_vlm_gate_retry_count,
            self._t_vlm_gate_retry_limit,
        )
        self._t_gate_explore_step()
        return False

    def _relation_lateral_sign(self) -> float:
        """
        关系侧向符号（机体系 y）：
        - 左侧: -1
        - 右侧: +1
        """
        txt = f"{self._direction_hint} {self._nl_command}".lower()
        if ("left" in txt) or ("left_side" in txt) or ("左" in txt):
            return -1.0
        if ("right" in txt) or ("right_side" in txt) or ("右" in txt):
            return 1.0
        if "side" in txt:
            return -1.0
        return 0.0

    def _blind_approach_or_side_probe(
        self,
        pos: Tuple[float, float, float],
        nav_tgt: Tuple[float, float, float],
        dist_xy: float,
    ) -> None:
        """
        无 bbox 时，执行“先逼近再侧探”：
        - dist > stop_dist：世界系朝 nav_tgt 前推
        - dist <= 20m 且存在 left/right 关系：周期性做小幅侧探
        """
        confirm_dist = float(getattr(self, "_t_confirm_max_dist_m", 20.0))
        stop_dist = float(getattr(self, "_t_blind_approach_stop_dist_m", 8.0))
        if self._has_back_relation_hint():
            # 关系任务下允许更近盲逼近，给下视兜底与近场检出留空间
            stop_dist = min(stop_dist, 4.5)
        speed = float(getattr(self, "_t_blind_approach_speed_mps", 2.0))
        probe_every = int(max(1, getattr(self, "_t_relation_probe_interval_frames", 8)))

        # 近场关系探测：例如 left side / right side
        sign = self._relation_lateral_sign()
        if (
            sign != 0.0
            and dist_xy <= confirm_dist
            and self._t_blind_frames > 0
            and (self._t_blind_frames % probe_every == 0)
        ):
            try:
                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                    vx_body=0.8,
                    vy_body=float(sign) * 1.0,
                    z_target=float(pos[2]),
                    yaw_rate=0.0,
                    duration=0.6,
                    tag="T_Blind_SideProbe",
                    owner=self._owner,
                )
                if fut is not None:
                    safe_wait_future(fut, timeout_sec=1.2)
                logger.info(
                    "[Phase T] 关系侧探触发：hint=%s dist=%.2fm blind_frames=%d",
                    self._direction_hint or "none",
                    dist_xy,
                    self._t_blind_frames,
                )
                return
            except Exception as e:
                logger.debug("LTE T: 关系侧探失败（%s）", e)

        # 中远场盲逼近：恢复位移闭环，避免在 15m 原地空转
        if dist_xy <= stop_dist:
            return
        p = np.asarray([float(pos[0]), float(pos[1]), float(pos[2])], dtype=float)
        t = np.asarray([float(nav_tgt[0]), float(nav_tgt[1]), float(nav_tgt[2])], dtype=float)
        dxy = t[:2] - p[:2]
        nxy = float(np.linalg.norm(dxy))
        if nxy < 1e-3:
            return
        dir_xy = dxy / nxy
        vx = float(dir_xy[0]) * speed
        vy = float(dir_xy[1]) * speed
        vz = float(np.clip((t[2] - p[2]) * 0.6, -0.6, 0.6))
        try:
            fut = self.api.move_by_velocity(vx, vy, vz, duration=0.6, owner=self._owner)
            if fut is not None:
                safe_wait_future(fut, timeout_sec=1.0)
            logger.info(
                "[Phase T] 无视觉框盲逼近：dist=%.2fm -> stop=%.2fm, v=(%.2f, %.2f, %.2f)",
                dist_xy,
                stop_dist,
                vx,
                vy,
                vz,
            )
        except Exception as e:
            logger.debug("LTE T: 盲逼近发送失败（%s）", e)

    # --- 相逻辑（SRP：每相单独方法） ---

    def _ensure_climb_for_search(self) -> bool:
        """L 相：必要时爬升到安全搜索高度（仅用高度启发，避免与 APF 重复）。"""
        pos = self.api.get_position()
        if pos is None:
            return False
        # NED：z<0 为离地高度正
        h = -pos[2] if pos[2] < 0 else 0.0
        if h >= self._min_climb_m:
            return True
        dz = -min(self._climb_altitude_m - h, 3.0)
        try:
            self.api.move_by_velocity(0.0, 0.0, dz, duration=0.5, owner=self._owner)
            time.sleep(0.2)
        except Exception as e:
            logger.warning(f"LTE climb failed: {e}")
            return False
        return True

    def _compute_standoff(
        self,
        anchor: Tuple[float, float, float],
        drone: Tuple[float, float, float],
        standoff_m: Optional[float] = None,
        anchor_area: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        a = np.array(anchor[:3], dtype=float)
        d = np.array(drone[:3], dtype=float)
        # dir_to_anchor: 从无人机指向 anchor 的水平单位向量
        to_anchor = np.array([a[0] - d[0], a[1] - d[1], 0.0], dtype=float)
        dist_to_anchor = float(np.linalg.norm(to_anchor[:2]))
        if dist_to_anchor < 1e-3:
            dir_to_anchor = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            dir_to_anchor = to_anchor / dist_to_anchor

        # 动态 standoff：大目标给更大中继距离，小目标更紧凑
        if standoff_m is not None:
            standoff_dist = float(standoff_m)
        else:
            area = float(self.ctx.last_area_ratio if anchor_area is None else anchor_area)
            if area > 0.10:
                standoff_dist = 18.0
            elif area < 0.02:
                standoff_dist = 8.0
            else:
                standoff_dist = 12.0
            self.ctx.standoff_m = float(standoff_dist)
        min_forward_buffer = 8.0
        safe_standoff = min(standoff_dist, dist_to_anchor - min_forward_buffer)

        if safe_standoff < 0.0:
            # 贴脸场景：不允许“倒退找中继”，直接在当前朝向前推最小缓冲
            proxy_xy = d[:2] + dir_to_anchor[:2] * min_forward_buffer
        else:
            # 常规：anchor 向无人机方向回退 standoff
            proxy_xy = a[:2] - dir_to_anchor[:2] * safe_standoff

        return (float(proxy_xy[0]), float(proxy_xy[1]), float(d[2]))

    def _rotate_to_yaw_world(
        self,
        yaw_deg: float,
        join_timeout_s: float = 3.0,
        sleep_after_s: float = 0.5,
    ) -> None:
        pos = self.api.get_position()
        if pos is None:
            return
        yaw_cur = self._current_yaw_deg()
        if yaw_cur is None:
            return
        remain = self._angle_diff_deg(yaw_cur, float(yaw_deg))
        if abs(remain) < 3.0:
            return
        # True One-Shot Yaw：只打一拍，不做多 loop 原地纠缠
        sign = 1.0 if remain >= 0.0 else -1.0
        pulse_deg = min(max(abs(remain), 12.0), 45.0)
        pulse_rad = math.radians(float(pulse_deg))
        yaw_rate = 0.9 * sign
        duration = float(np.clip(pulse_rad / 0.9, 0.18, 0.9))
        try:
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=0.0,
                vy_body=0.0,
                z_target=float(pos[2]),
                yaw_rate=yaw_rate,
                duration=duration,
                tag="Proxy_YawOneShot",
                owner=self._owner,
            )
            if fut is not None:
                self._wait_future_with_keepalive(
                    fut,
                    timeout_sec=max(0.8, duration + 0.4),
                    poll_s=0.1,
                    control_heartbeat=False,
                )
        except Exception as e:
            logger.warning("[Proxy] yaw one-shot 旋转异常: %s", e)
        if float(sleep_after_s) > 0.0:
            time.sleep(float(sleep_after_s))

    def _yaw_deg_toward_anchor(
        self,
        anchor: Tuple[float, float, float],
        pos: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[float]:
        if pos is None:
            pos = self.api.get_position()
        if pos is None:
            return None
        return math.degrees(math.atan2(anchor[1] - pos[1], anchor[0] - pos[0]))

    def _rotate_toward_anchor(
        self,
        anchor: Tuple[float, float, float],
        offset_yaw_deg: float = 0.0,
    ) -> None:
        base = self._yaw_deg_toward_anchor(anchor)
        if base is None:
            return
        self._rotate_to_yaw_world(base + float(offset_yaw_deg))

    def _has_back_relation_hint(self) -> bool:
        txt = f"{self._direction_hint} {self._nl_command}".lower()
        tokens = ("back", "behind", "rear", "后", "背后", "后面")
        return any(tok in txt for tok in tokens)

    def _preferred_lateral_sign(self) -> int:
        """
        侧向关系偏好：
        -1 表示偏左(y<0)；+1 表示偏右(y>0)；0 表示无偏好。
        """
        txt = f"{self._direction_hint} {self._nl_command}".lower()
        left_tokens = ("left side", "left", "左侧", "左边", "左")
        right_tokens = ("right side", "right", "右侧", "右边", "右")
        if any(t in txt for t in left_tokens):
            return -1
        if any(t in txt for t in right_tokens):
            return 1
        if "side" in txt:
            # 对笼统 side 做一次试探性左偏航（人类先看一眼）
            return -1
        return 0

    def _has_lateral_relation_hint(self) -> bool:
        return self._preferred_lateral_sign() != 0

    def _parallax_explore_shift(
        self,
        *,
        reason: str,
        dy_m: Optional[float] = None,
        dx_m: Optional[float] = None,
        prefer_relation: bool = True,
        force: bool = False,
    ) -> bool:
        """小幅视差平移：用于打断“原地旋转无收益”并刚性改变观测基线。"""
        sign = 0
        if dy_m is None:
            sign = self._preferred_lateral_sign() if prefer_relation else 0
            if sign == 0:
                sign = random.choice([-1, 1])
            dy = float(sign) * float(self._parallax_dy_m)
        else:
            dy = float(dy_m)
        dx = float(self._parallax_dx_m if dx_m is None else dx_m)
        try:
            fut = self.api.move_relative(
                x=float(dx),
                y=float(dy),
                z=0.0,
                velocity=3.0,
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut,
                timeout_sec=8.0,
                poll_s=0.1,
                control_heartbeat=False,
            )
            logger.warning("[Parallax] 执行侧视平移 reason=%s dx=%.2f dy=%.2f", reason, dx, dy)
            return True
        except Exception as e:
            logger.warning("[Parallax] 侧视平移失败 reason=%s err=%s", reason, e)
            return False

    def _smooth_vlm_target_world(
        self,
        raw_target: Tuple[float, float, float],
        old_target: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        """
        对 VLM spatial hint 产生的 target_world 做 EMA + 单步限幅，抑制横跳抖动。
        仅在 last_geometry_method=vlm_spatial_hint 时调用。
        """
        alpha = float(np.clip(self._ema_vlm_alpha, 0.05, 0.95))
        raw = np.asarray(raw_target, dtype=float)
        old = np.asarray(old_target, dtype=float)
        prev = (
            np.asarray(self._ema_vlm_target_world, dtype=float)
            if self._ema_vlm_target_world is not None
            else old
        )
        ema = alpha * raw + (1.0 - alpha) * prev
        delta = ema - old
        dx = float(np.clip(delta[0], -self._vlm_target_step_clip_xy_m, self._vlm_target_step_clip_xy_m))
        dy = float(np.clip(delta[1], -self._vlm_target_step_clip_xy_m, self._vlm_target_step_clip_xy_m))
        dz = float(np.clip(delta[2], -self._vlm_target_step_clip_z_m, self._vlm_target_step_clip_z_m))
        out = (float(old[0] + dx), float(old[1] + dy), float(old[2] + dz))
        self._ema_vlm_target_world = out
        logger.debug(
            "[T-Phase] VLM目标平滑: raw=(%.2f,%.2f,%.2f) old=(%.2f,%.2f,%.2f) -> out=(%.2f,%.2f,%.2f)",
            float(raw[0]), float(raw[1]), float(raw[2]),
            float(old[0]), float(old[1]), float(old[2]),
            float(out[0]), float(out[1]), float(out[2]),
        )
        return out

    def _target_desc_for_takeover(self) -> str:
        return str(self._evidence_target or self._fine_target or self._nl_command or "target")

    def _info_gain_score(self, *, action: str) -> float:
        conf = float(getattr(self.ctx, "last_detection_conf", 0.0))
        area = float(getattr(self.ctx, "last_area_ratio", 0.0))
        best_before = float(self._info_gain_best_conf)
        delta_conf = conf - best_before
        delta_area = area - float(self._info_gain_prev_area)
        score = float(delta_conf + 8.0 * delta_area)
        self._info_gain_best_conf = max(best_before, conf)
        self._info_gain_prev_area = area
        if score <= 0.0:
            self._info_gain_no_gain_streak += 1
            trend = "正在白费时间"
        else:
            self._info_gain_no_gain_streak = 0
            trend = "正在寻找信息"
        logger.info(
            "[INFO GAIN] conf=%.3f area=%.4f action=%s gain=%.4f no_gain_streak=%d - %s",
            conf,
            area,
            action,
            score,
            int(self._info_gain_no_gain_streak),
            trend,
        )
        return score

    def _translation_first_probe(self, *, phase: str) -> bool:
        pos = self.api.get_position()
        if pos is None:
            return False
        stage = int(self._l_translation_stage if phase == "L" else self._proxy_translation_stage)
        try:
            if stage % 3 == 0:
                # 第一步：关系优先偏航（先看一眼）
                yaw_now = self._current_yaw_deg()
                if yaw_now is not None:
                    lr = self._preferred_lateral_sign()
                    yaw_delta = -30.0 if lr < 0 else (30.0 if lr > 0 else 0.0)
                    if abs(yaw_delta) > 1e-3:
                        self._rotate_to_yaw_world(yaw_now + yaw_delta, join_timeout_s=0.6, sleep_after_s=0.0)
                        logger.warning("[%s-Search] SequentialPipeline: 关系偏航 %.1f°。", phase, yaw_delta)
                    else:
                        logger.info("[%s-Search] SequentialPipeline: 无明确方位词，跳过关系偏航。", phase)
            elif stage % 3 == 1:
                # 第二步：宏观前推（保持高度）
                fut = self.api.move_relative(x=9.0, y=0.0, z=0.0, velocity=4.0, owner=self._owner)
                self._wait_future_with_keepalive(fut, timeout_sec=10.0, poll_s=0.1, control_heartbeat=False)
                logger.warning("[%s-Search] SequentialPipeline: 前推 9m。", phase)
            else:
                # 第三步：关系探身侧移（无关系词则随机侧移）
                lr = self._preferred_lateral_sign()
                if lr == 0:
                    lr = random.choice([-1, 1])
                dy = 5.0 * float(lr)
                fut = self.api.move_relative(x=0.0, y=dy, z=0.0, velocity=3.5, owner=self._owner)
                self._wait_future_with_keepalive(fut, timeout_sec=8.0, poll_s=0.1, control_heartbeat=False)
                logger.warning("[%s-Search] SequentialPipeline: 关系侧移 dy=%.1fm。", phase, dy)
        except Exception as e:
            logger.warning("[%s-Search] Translation-First 执行失败: %s", phase, e)
            return False
        if phase == "L":
            self._l_translation_stage = stage + 1
            if (stage % 3) == 2:
                self._l_pipeline_rounds += 1
                logger.info("[Phase L] SequentialPipeline 完成轮次: %d", int(self._l_pipeline_rounds))
        else:
            self._proxy_translation_stage = stage + 1
        return True

    def _force_macro_escape_move(self, *, reason: str) -> None:
        try:
            fut = self.api.move_relative(
                x=5.0,
                y=float(random.choice([-6.0, 6.0])),
                z=0.0,
                velocity=3.5,
                owner=self._owner,
            )
            self._wait_future_with_keepalive(fut, timeout_sec=10.0, poll_s=0.1, control_heartbeat=False)
            logger.warning("[HardEscape] reason=%s -> 强制宏观盲移 x=5.0 y=±6.0。", reason)
        except Exception as e:
            logger.warning("[HardEscape] 强制宏观盲移失败 reason=%s err=%s", reason, e)

    def _update_stagnation_counter(self) -> None:
        """
        YOLO 信息增益计数：
        - 有效框且位置/面积有变化 -> 清零
        - 无有效框或几乎无变化 -> +1
        """
        bb = self.ctx.last_bbox
        conf = float(self.ctx.last_detection_conf)
        area = float(self.ctx.last_area_ratio)
        valid = bb is not None and conf >= float(self._transition_target_min_conf)
        if not valid:
            self.stagnation_counter += 1
            return
        changed = True
        if self._stagnation_prev_bbox is not None:
            p = self._stagnation_prev_bbox
            cx = 0.5 * (float(bb[0]) + float(bb[2]))
            cy = 0.5 * (float(bb[1]) + float(bb[3]))
            pcx = 0.5 * (float(p[0]) + float(p[2]))
            pcy = 0.5 * (float(p[1]) + float(p[3]))
            delta_px = abs(cx - pcx) + abs(cy - pcy)
            delta_area = abs(area - float(self._stagnation_prev_area_ratio))
            # 变化很小视为“零信息增益”
            changed = (delta_px > 8.0) or (delta_area > 0.002)
        if changed:
            self.stagnation_counter = 0
        else:
            self.stagnation_counter += 1
        self._stagnation_prev_bbox = bb
        self._stagnation_prev_area_ratio = area

    def _maybe_trigger_semantic_takeover(self) -> bool:
        if not self._vlm_midflight_rescue:
            return False
        if self.stagnation_counter < int(max(1, self._stagnation_takeover_threshold)):
            return False
        now = time.monotonic()
        if (now - float(self._stagnation_last_takeover_mono)) < float(self._stagnation_takeover_interval_s):
            return False
        if self._vlm_client is None or not hasattr(self._vlm_client, "call_vlm_semantic_takeover"):
            return False
        img = None
        try:
            img = self.api.get_front_rgb()
        except Exception:
            img = None
        if img is None:
            return False
        logger.warning("[VLM 抢断] YOLO 连续 %d 次无信息增益，呼叫 VLM 统帅介入！", self.stagnation_counter)
        self._diag_vli_calls = int(getattr(self, "_diag_vli_calls", 0)) + 1
        decision_ok = True
        try:
            decision = self._vlm_client.call_vlm_semantic_takeover(img, self._target_desc_for_takeover())
        except Exception as e:
            logger.warning("[VLM 抢断] 调用失败: %s", e)
            decision = {"action": "move_backward", "distance": 2.0}
            decision_ok = False
        act = str((decision or {}).get("action", "move_backward")).strip().lower()
        try:
            dist = float((decision or {}).get("distance", 0.0))
        except Exception:
            dist = 0.0
        dist = float(np.clip(dist, -8.0, 8.0))
        tiny_move = (
            (act == "move_lateral" and abs(dist) < 0.8)
            or (act == "move_forward" and abs(dist) < 0.8)
            or (act == "move_backward" and abs(dist) < 0.8)
            or (act == "change_altitude" and abs(dist) < 0.8)
        )
        if tiny_move:
            self._takeover_tiny_motion_streak = int(getattr(self, "_takeover_tiny_motion_streak", 0)) + 1
        else:
            self._takeover_tiny_motion_streak = 0
        force_macro_blind_move = (
            (not decision_ok)
            or (abs(dist) < 1.0)
            or (int(getattr(self, "_takeover_tiny_motion_streak", 0)) >= 2)
        )
        if force_macro_blind_move:
            logger.warning(
                "[VLM 抢断] 决策不可用或连续小动作，强制宏观盲移脱困。decision_ok=%s tiny_streak=%d",
                decision_ok,
                int(getattr(self, "_takeover_tiny_motion_streak", 0)),
            )
            act = "macro_blind_move"
            self._takeover_tiny_motion_streak = 0
        else:
            # VLM 仅提供方向，底层强制保证物理位移模长不小于5m
            sign = 1.0 if dist >= 0.0 else -1.0
            dist = sign * max(5.0, abs(dist))
        try:
            if act == "macro_blind_move":
                self._force_macro_escape_move(reason="semantic_takeover")
            elif act == "move_lateral":
                fut = self.api.move_relative(x=2.0, y=dist, z=0.0, velocity=3.0, owner=self._owner)
                self._wait_future_with_keepalive(fut, timeout_sec=8.0, poll_s=0.1, control_heartbeat=False)
            elif act == "move_forward":
                fut = self.api.move_relative(x=abs(dist), y=0.0, z=0.0, velocity=3.0, owner=self._owner)
                self._wait_future_with_keepalive(fut, timeout_sec=8.0, poll_s=0.1, control_heartbeat=False)
            elif act == "move_backward":
                fut = self.api.move_relative(x=-abs(dist), y=0.0, z=0.0, velocity=3.0, owner=self._owner)
                self._wait_future_with_keepalive(fut, timeout_sec=8.0, poll_s=0.1, control_heartbeat=False)
            elif act == "change_altitude":
                if dist >= 0.0:
                    self.api.descend_by(float(dist), velocity=2.0, owner=self._owner)
                else:
                    fut = self.api.move_relative(x=0.0, y=0.0, z=float(dist), velocity=2.0, owner=self._owner)
                    self._wait_future_with_keepalive(fut, timeout_sec=8.0, poll_s=0.1, control_heartbeat=False)
            else:
                fut = self.api.move_relative(x=-2.0, y=0.0, z=0.0, velocity=2.5, owner=self._owner)
                self._wait_future_with_keepalive(fut, timeout_sec=8.0, poll_s=0.1, control_heartbeat=False)
        except Exception as e:
            logger.warning("[VLM 抢断] 执行动作失败: %s", e)
        self.stagnation_counter = 0
        self._stagnation_prev_bbox = None
        self._stagnation_prev_area_ratio = 0.0
        self._stagnation_last_takeover_mono = now
        self._takeover_triggered_this_tick = True
        return True

    def _execute_proxy_relation_reposition(
        self,
        anchor: Tuple[float, float, float],
    ) -> bool:
        """
        关系位姿重定位（behind/back）：
        1) 抬高到安全高度
        2) 沿当前机头前推跨越 anchor
        3) 原地回头 180° 再看“背面区域”
        """
        pos = self.api.get_position()
        if pos is None or len(pos) < 3:
            return False
        yaw_deg = self._current_yaw_deg()
        if yaw_deg is None:
            yaw_deg = self._yaw_deg_toward_anchor(anchor, pos)
        if yaw_deg is None:
            return False
        yaw_rad = math.radians(float(yaw_deg))
        z_reposition = -10.0
        z_safe = float(min(float(pos[2]), z_reposition))
        try:
            if z_safe < float(pos[2]) - 0.2:
                fut_h = self.api.move_to_position(
                    float(pos[0]),
                    float(pos[1]),
                    float(z_safe),
                    velocity=4.0,
                    yaw=float(yaw_deg),
                    owner=self._owner,
                )
                self._wait_future_with_keepalive(
                    fut_h,
                    timeout_sec=8.0,
                    poll_s=0.1,
                    control_heartbeat=False,
                )
            pos2 = self.api.get_position()
            if pos2 is None or len(pos2) < 3:
                return False
            vx_w, vy_w, vz_w = 15.0 * math.cos(yaw_rad), 15.0 * math.sin(yaw_rad), 0.0
            img_rel = None
            try:
                img_rel = self.api.get_front_rgb()
            except Exception:
                img_rel = None
            if (
                self._vlm_midflight_rescue
                and img_rel is not None
                and getattr(self, "_vlm_client", None) is not None
            ):
                try:
                    self._diag_vli_calls = int(getattr(self, "_diag_vli_calls", 0)) + 1
                    rel_txt = f"{self._direction_hint} {self._nl_command}".strip()
                    vec = self._vlm_client.call_vlm_for_spatial_vector(img_rel, rel_txt)
                    vxc = float(vec.get("vector_x", 0.0))
                    vyc = float(vec.get("vector_y", 0.0))
                    vzc = float(vec.get("vector_z", 0.0))
                    self._last_reposition_used_vlm_vector = False
                    if abs(vxc) + abs(vyc) + abs(vzc) > 0.25:
                        vx_w, vy_w, vz_w = vxc, vyc, vzc
                        self._last_reposition_used_vlm_vector = True
                    logger.info(
                        "[Proxy] VLM 空间向量: dx=%.2f dy=%.2f dz=%.2f action=%s",
                        vx_w,
                        vy_w,
                        vz_w,
                        vec.get("action", ""),
                    )
                except Exception as e:
                    logger.warning("[Proxy] VLM 空间向量调用失败，回退机头前推 15m: %s", e)
            vx_w = float(np.clip(vx_w, -30.0, 30.0))
            vy_w = float(np.clip(vy_w, -30.0, 30.0))
            vz_w = float(np.clip(vz_w, -15.0, 15.0))
            fut_f = self.api.move_relative(
                vx_w,
                vy_w,
                vz_w,
                velocity=4.0,
                yaw=float(yaw_deg),
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut_f,
                timeout_sec=18.0,
                poll_s=0.1,
                control_heartbeat=False,
            )
            pos3 = self.api.get_position()
            if pos3 is None or len(pos3) < 3:
                return False
            yaw_back = float(yaw_deg + 180.0)
            fut_r = self.api.move_to_position(
                float(pos3[0]),
                float(pos3[1]),
                float(pos3[2]),
                velocity=2.0,
                yaw=yaw_back,
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut_r,
                timeout_sec=5.0,
                poll_s=0.1,
                control_heartbeat=False,
            )
            logger.info(
                "[Proxy] Relation重定位完成：上升到%.1fm AGL, VLM向量绕越后回头180°。",
                -float(z_safe),
            )
            # 在新位姿先尝试检索一次 target，随后强制切 T 做近场伺服
            target_pos = self._safe_call_target_proxy()
            if target_pos is not None:
                self.ctx.target_world = target_pos
                self.ctx.target_from_intent = self._is_semantic_intent_target(pos3, target_pos)
            else:
                # 无检出也先进入 T，让 T 相继续盲逼近+IBVS 收敛
                self.ctx.target_world = (
                    float(pos3[0] + math.cos(yaw_rad) * 10.0),
                    float(pos3[1] + math.sin(yaw_rad) * 10.0),
                    float(pos3[2]),
                )
                self.ctx.target_from_intent = True
            self.ctx.pan_index = 0
            self.ctx.is_fallback_triggered = False
            self.state = LTEPhase.PHASE_T_SERVO
            self._phase_start_mono = time.monotonic()
            return True
        except Exception as e:
            logger.warning("[Proxy] Relation重定位执行异常: %s", e)
            return False

    def _safe_move_to_proxy(
        self,
        proxy: Tuple[float, float, float],
        velocity: float = 6.0,
    ) -> bool:
        """飞往中继点（Non-blocking + Heartbeat + Fallback Plan B）。"""
        if self._move_to is not None:
            return bool(self._move_to(proxy, velocity))

        # === 之前的 proxy 计算逻辑保持在上游 ===
        start_pos = self.api.get_position()
        if start_pos is None or len(start_pos) < 3:
            logger.warning("[Phase Proxy] 无法获取起始位置，判定飞行失败")
            return False
        start = np.asarray([float(start_pos[0]), float(start_pos[1]), float(start_pos[2])], dtype=float)
        proxy_pos = np.asarray([float(proxy[0]), float(proxy[1]), float(proxy[2])], dtype=float)
        start_dist_to_proxy = float(np.linalg.norm(proxy_pos - start))
        arrive_dist_th = 2.5
        progress_ratio_th = 0.6

        logger.info(
            "[Proxy] 尝试飞往中继点: (%.2f, %.2f, %.2f)，起始距离=%.2fm，限时 15s...",
            proxy_pos[0], proxy_pos[1], proxy_pos[2], start_dist_to_proxy,
        )
        fut = self.api.move_to_position(
            float(proxy_pos[0]), float(proxy_pos[1]), float(proxy_pos[2]),
            velocity=6.0,
            owner=self._owner,
        )

        # 1) 带心跳泵入的非阻塞等待
        wait_start = time.monotonic()
        proxy_success = False
        if fut is not None:
            next_dist_poll_mono = time.monotonic()
            while time.monotonic() - wait_start < 15.0:
                # 等待期间持续保活，防止 AirSim 触发 safety hover
                if hasattr(self, "_lte_pulse_keepalive_if_due"):
                    self._lte_pulse_keepalive_if_due(control_heartbeat=False)
                now_mono = time.monotonic()
                # Early Exit: 距离足够接近立即收敛退出，避免死等满15s
                if now_mono >= next_dist_poll_mono:
                    cur = self.api.get_position()
                    if cur is not None and len(cur) >= 3:
                        cur_v = np.asarray([float(cur[0]), float(cur[1]), float(cur[2])], dtype=float)
                        remain = float(np.linalg.norm(proxy_pos - cur_v))
                        if remain <= 1.5:
                            logger.info("[Proxy] Early Exit: 距离中继点 %.2fm，提前结束主等待。", remain)
                            proxy_success = True
                            break
                    next_dist_poll_mono = now_mono + 0.5
                try:
                    done_m = getattr(fut, "is_done", None)
                    has_res = getattr(fut, "has_result", None)
                    if (callable(done_m) and done_m()) or (callable(has_res) and has_res()):
                        proxy_success = True
                        break
                except Exception:
                    pass
                time.sleep(0.2)

        mid_pos = self.api.get_position()
        if mid_pos is None or len(mid_pos) < 3:
            logger.warning("[Phase Proxy] 无法获取中间位置，判定飞行失败")
            return False
        mid = np.asarray([float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])], dtype=float)
        displacement = float(np.linalg.norm(mid - start))
        mid_dist_to_proxy = float(np.linalg.norm(proxy_pos - mid))
        progress_main = max(0.0, start_dist_to_proxy - mid_dist_to_proxy)
        # Geometry-First: 不再强依赖 Future done，优先按真实几何距离/进度验收
        if (
            mid_dist_to_proxy <= arrive_dist_th
            or progress_main >= max(2.0, progress_ratio_th * start_dist_to_proxy)
        ):
            logger.info(
                "[Proxy] 主飞行验收通过: 位移=%.2fm, 剩余=%.2fm, 进度=%.2fm",
                displacement, mid_dist_to_proxy, progress_main,
            )
            return True
        # 距离已极近时，严禁再触发 Plan B 过冲
        if mid_dist_to_proxy < 2.0:
            logger.info(
                "[Proxy] 距离已极其接近(%.2fm)，无需 Plan B，直接判定 Proxy 到达成功！",
                mid_dist_to_proxy,
            )
            return True

        # 2) 受阻回退：速度盲推 Plan B（同样带心跳）
        logger.warning(
            "[Proxy] 主飞行验收未通过: 位移=%.2fm, 剩余=%.2fm, 进度=%.2fm，触发 Plan B 盲推!",
            displacement, mid_dist_to_proxy, progress_main,
        )
        dir_to_proxy = (proxy_pos - mid) / (np.linalg.norm(proxy_pos - mid) + 1e-6)
        v_push = dir_to_proxy * 5.0  # 5m/s 强推

        fut_fallback = self.api.move_by_velocity(
            float(v_push[0]), float(v_push[1]), float(v_push[2]), duration=3.0, owner=self._owner
        )
        fallback_start = time.monotonic()
        if fut_fallback is not None:
            while time.monotonic() - fallback_start < 4.0:
                if hasattr(self, "_lte_pulse_keepalive_if_due"):
                    self._lte_pulse_keepalive_if_due(control_heartbeat=False)
                try:
                    done_m = getattr(fut_fallback, "is_done", None)
                    has_res = getattr(fut_fallback, "has_result", None)
                    if (callable(done_m) and done_m()) or (callable(has_res) and has_res()):
                        break
                except Exception:
                    pass
                time.sleep(0.2)

        end_pos = self.api.get_position()
        if end_pos is None or len(end_pos) < 3:
            logger.warning("[Phase Proxy] 无法获取终点位置，判定飞行失败")
            return False
        end = np.asarray([float(end_pos[0]), float(end_pos[1]), float(end_pos[2])], dtype=float)
        total_displacement = float(np.linalg.norm(end - start))
        end_dist_to_proxy = float(np.linalg.norm(proxy_pos - end))
        progress_total = max(0.0, start_dist_to_proxy - end_dist_to_proxy)
        if not (
            end_dist_to_proxy <= arrive_dist_th
            or progress_total >= max(2.0, progress_ratio_th * start_dist_to_proxy)
        ):
            logger.warning(
                "[Proxy] Plan B 验收失败: 总位移=%.2fm, 剩余=%.2fm, 总进度=%.2fm，判定卡死。",
                total_displacement, end_dist_to_proxy, progress_total,
            )
            return False
        logger.info(
            "[Proxy] Plan B 验收通过: 总位移=%.2fm, 剩余=%.2fm, 总进度=%.2fm",
            total_displacement, end_dist_to_proxy, progress_total,
        )
        return True

    def _safe_call_target_proxy(self) -> Optional[Tuple[float, float, float]]:
        if self._search_target is None:
            self.stagnation_counter += 1
            self._maybe_trigger_semantic_takeover()
            return None
        try:
            out = self._search_target()
        except Exception as e:
            logger.warning(f"[Phase Proxy] search_target_fn 回调异常，已忽略: {e}")
            self.stagnation_counter += 1
            self._maybe_trigger_semantic_takeover()
            return None
        if out is None:
            self.stagnation_counter += 1
            self._maybe_trigger_semantic_takeover()
            return None
        self._update_stagnation_counter()
        if self._maybe_trigger_semantic_takeover():
            return None
        try:
            t = tuple(float(x) for x in out[:3])
            return (t[0], t[1], t[2])
        except (TypeError, ValueError, IndexError) as e:
            logger.warning(f"[Phase Proxy] search_target_fn 返回值非法: {out} → {e}")
            self.stagnation_counter += 1
            self._maybe_trigger_semantic_takeover()
            return None

    def _is_semantic_intent_target(
        self,
        current_pos: Tuple[float, float, float],
        target_pos: Tuple[float, float, float],
    ) -> bool:
        """启发式：语义意向点通常为机头前方固定档位（15/10/5/3m）且高度近似不变。"""
        cur = np.asarray(current_pos, dtype=float).reshape(3)
        tgt = np.asarray(target_pos, dtype=float).reshape(3)
        dist = float(np.linalg.norm(tgt - cur))
        dz = abs(float(tgt[2] - cur[2]))
        if dz > 1.0:
            return False
        for r in (15.0, 10.0, 5.0, 3.0):
            if abs(dist - r) <= 1.2:
                return True
        return False

    def _align_yaw_to_bbox_center(self) -> None:
        """按 bbox 水平偏移修正机头，减小“前推坐标”对收敛的依赖。"""
        bb = self.ctx.last_bbox
        hw = self.ctx.last_image_hw
        if bb is None or hw is None:
            return
        h, w = int(hw[0]), int(hw[1])
        if h <= 0 or w <= 0:
            return
        x1, _, x2, _ = bb
        cx = 0.5 * (float(x1) + float(x2))
        dx_norm = (cx / float(w)) - 0.5
        if abs(dx_norm) < 0.02:
            return
        try:
            from utils.quaternion_utils import quaternion_to_yaw

            ori = self.api.get_orientation()
            if ori is None or len(ori) < 4:
                return
            yaw_now = float(quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=True))
        except Exception:
            return
        # 近似前视水平 FOV=90°：半幅偏移 0.5 对应约 45° 航向修正
        yaw_delta = float(dx_norm) * 45.0
        # T相实时对准：避免长阻塞和额外 sleep 抢占前推时间片
        self._rotate_to_yaw_world(
            yaw_now + yaw_delta,
            join_timeout_s=0.2,
            sleep_after_s=0.0,
        )

    def _bbox_dx_norm(self) -> float:
        """返回 bbox 相对图像中心的归一化水平偏移（右正左负）。"""
        bb = self.ctx.last_bbox
        hw = self.ctx.last_image_hw
        if bb is None or hw is None:
            return 0.0
        h, w = int(hw[0]), int(hw[1])
        if h <= 0 or w <= 0:
            return 0.0
        x1, _, x2, _ = bb
        cx = 0.5 * (float(x1) + float(x2))
        return float((cx / float(w)) - 0.5)

    def _bbox_center_error_norm(self) -> Optional[Tuple[float, float]]:
        """返回 bbox 中心相对图像中心的归一化误差 (dx, dy)。"""
        bb = self.ctx.last_bbox
        hw = self.ctx.last_image_hw
        if bb is None or hw is None:
            return None
        h, w = int(hw[0]), int(hw[1])
        if h <= 0 or w <= 0:
            return None
        x1, y1, x2, y2 = bb
        cx = 0.5 * (float(x1) + float(x2)) / float(w)
        cy = 0.5 * (float(y1) + float(y2)) / float(h)
        return (float(cx - 0.5), float(cy - 0.5))

    def _nearest_forward_obstacle_m(self, max_range_m: float = 5.0) -> Optional[float]:
        """
        近场前向障碍距离估计（NED）：
        - 取无人机前方约60°扇区
        - 仅考虑 max_range_m 内点
        返回最近距离（米），无有效点返回 None。
        """
        pos = self.api.get_position()
        pts = self.api.get_lidar_points()
        if pos is None or pts is None or len(pts) == 0:
            return None
        try:
            ori = self.api.get_orientation()
            if ori is None or len(ori) < 4:
                return None
            from utils.quaternion_utils import quaternion_to_yaw
            yaw = float(quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=False))
        except Exception:
            return None

        p = np.asarray([float(pos[0]), float(pos[1]), float(pos[2])], dtype=float)
        cloud = np.asarray(pts, dtype=float).reshape(-1, 3)
        rel = cloud - p[None, :]
        d = np.linalg.norm(rel, axis=1)
        valid = (d > 1e-3) & (d <= float(max_range_m))
        if not np.any(valid):
            return None
        rel = rel[valid]
        d = d[valid]

        # 机头前向单位向量（仅XY）
        fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        rel_xy = rel[:, :2]
        rel_xy_n = np.linalg.norm(rel_xy, axis=1)
        xy_ok = rel_xy_n > 1e-3
        if not np.any(xy_ok):
            return None
        rel_xy = rel_xy[xy_ok]
        d = d[xy_ok]
        rel_xy = rel_xy / rel_xy_n[xy_ok][:, None]
        cos_ang = np.dot(rel_xy, fwd)
        # 前向约60°扇区
        in_front = cos_ang > 0.5
        if not np.any(in_front):
            return None
        return float(np.min(d[in_front]))

    def _is_space_above_clear(self, clearance_m: float = 3.0, lateral_m: float = 1.5) -> bool:
        """
        近场上方空间检测（NED）：若上方 <= clearance_m 内有点云障碍，则返回 False。
        仅在语义降级上浮前调用，防止盲目上浮碰撞。
        """
        pos = self.api.get_position()
        if pos is None:
            return False
        pts = self.api.get_lidar_points()
        if pts is None or len(pts) == 0:
            logger.warning("[Safety] 降级上浮前未获取到LiDAR，按不安全处理。")
            return False
        p = np.asarray(pos, dtype=float).reshape(3)
        cloud = np.asarray(pts, dtype=float).reshape(-1, 3)
        rel = cloud - p[None, :]
        # NED: 上方是 z 负方向，因此 dz_up = -rel_z；0<dz_up<=clearance 代表上方3m内
        dz_up = -rel[:, 2]
        in_ceiling_band = (dz_up > 0.0) & (dz_up <= float(clearance_m))
        in_lateral_band = np.linalg.norm(rel[:, :2], axis=1) <= float(lateral_m)
        blocked = np.any(in_ceiling_band & in_lateral_band)
        return not bool(blocked)

    def _proxy_pan_angles(self) -> List[float]:
        """
        生成 Proxy 阶段的离散扫视角度。
        加入 360 度全景覆盖，应对起飞时目标在背后或侧面的情况 (V1 难度)。
        """
        # Translation-First 架构下，yaw只作为确认动作，最多2拍
        base_angles: List[float] = [-20.0, 20.0]

        # 有视觉先验时做方向自适应：目标偏左优先负角，偏右优先正角
        bb = self.ctx.last_bbox
        hw = self.ctx.last_image_hw
        if bb is not None and hw is not None:
            w = int(hw[1])
            if w > 0:
                cx = 0.5 * (float(bb[0]) + float(bb[2])) / float(w)
                if cx < 0.5:
                    return [-20.0, 20.0]
                return [20.0, -20.0]

        return base_angles

    def _run_l_quick_glance(self) -> bool:
        """L相无检出时调用VLM做快速定向提示（TURN_LEFT/RIGHT/DESCEND）。"""
        if not self._vlm_midflight_rescue:
            return False
        if self._run_vlm is None:
            return False
        img = self._capture_current_image()
        if img is None:
            return False
        target = self._fine_target or self._evidence_target or "target"
        prompt = build_l_quick_glance_prompt(target)
        try:
            ans = str(self._run_vlm_with_keepalive(img, prompt, timeout_sec=8.0) or "")
        except Exception as e:
            logger.warning("[Phase L] VLM Quick-Glance 调用失败: %s", e)
            return False
        action, reason = parse_quick_glance_json(ans)
        if action is None:
            ans_upper = ans.upper()
            if "TURN_LEFT" in ans_upper:
                action = "TURN_LEFT"
            elif "TURN_RIGHT" in ans_upper:
                action = "TURN_RIGHT"
            elif "DESCEND" in ans_upper:
                action = "DESCEND"
        if action is None:
            logger.warning("[Phase L] VLM Quick-Glance 输出无效: %s", ans.strip())
            return False

        logger.info("[Phase L] VLM Quick-Glance 建议方向: %s (reason=%s)", action, reason[:120])
        try:
            if action in ("TURN_LEFT", "TURN_RIGHT"):
                yaw_now = self._current_yaw_deg()
                dy = -3.0 if action == "TURN_LEFT" else 3.0
                self._parallax_explore_shift(
                    reason=f"L_QuickGlance_{action}",
                    dy_m=dy,
                    dx_m=0.0,
                    prefer_relation=False,
                )
                if yaw_now is None:
                    return True
                yaw_delta = -30.0 if action == "TURN_LEFT" else 30.0
                self._rotate_to_yaw_world(yaw_now + yaw_delta, join_timeout_s=0.5, sleep_after_s=0.0)
                return True
            pos = self.api.get_position()
            if pos is None:
                return False
            z_target = float(pos[2]) + 1.5
            # 防止“下降建议”在低空变成反向上抬
            if z_target > -3.5:
                z_target = float(pos[2])
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=0.0,
                vy_body=0.0,
                z_target=z_target,
                yaw_rate=0.0,
                duration=1.0,
                tag="L_QuickGlance_Descend",
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut,
                timeout_sec=1.5,
                poll_s=0.1,
                control_heartbeat=False,
            )
            return True
        except Exception as e:
            logger.warning("[Phase L] VLM Quick-Glance 动作执行失败: %s", e)
            return False

    def _execute_t_micro_escape(self, pos: Tuple[float, float, float]) -> None:
        """
        T相主动脱困微动作（循环三步）：
        1) 左看（+30°/s, 1.5s）并轻微上抬
        2) 右看（-30°/s, 1.5s）并轻微下探
        3) 向前挪约2m（1.5s）
        """
        step = int(self._t_micro_escape_step % 3)
        try:
            if step == 0:
                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                    vx_body=0.0,
                    vy_body=0.0,
                    z_target=float(pos[2] - 0.4),
                    yaw_rate=math.radians(30.0),
                    duration=1.5,
                    tag="T_MicroEscape_LeftLook",
                    owner=self._owner,
                )
                logger.info("[T-Phase] 微动作脱困 step=LEFT_LOOK（+30°/s, 1.5s）。")
            elif step == 1:
                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                    vx_body=0.0,
                    vy_body=0.0,
                    z_target=float(pos[2] + 0.4),
                    yaw_rate=-math.radians(30.0),
                    duration=1.5,
                    tag="T_MicroEscape_RightLook",
                    owner=self._owner,
                )
                logger.info("[T-Phase] 微动作脱困 step=RIGHT_LOOK（-30°/s, 1.5s）。")
            else:
                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                    vx_body=1.35,
                    vy_body=0.0,
                    z_target=float(pos[2]),
                    yaw_rate=0.0,
                    duration=1.5,
                    tag="T_MicroEscape_ForwardNudge",
                    owner=self._owner,
                )
                logger.info("[T-Phase] 微动作脱困 step=FORWARD_NUDGE（前挪约2m）。")
            self._wait_future_with_keepalive(
                fut,
                timeout_sec=2.0,
                poll_s=0.1,
                control_heartbeat=False,
            )
        except Exception as e:
            logger.warning("[T-Phase] 微动作脱困执行异常: %s", e)
        self._t_micro_escape_step = (self._t_micro_escape_step + 1) % 3
        self._t_micro_last_mono = time.monotonic()

    def _run_t_vlm_early_exit_check(self, target_name: str) -> bool:
        """
        T阶段盲搜过长时的VLM抢断检查：
        - YES: 直接切E
        - NO/失败: 继续T
        """
        if not self._vlm_midflight_rescue:
            return False
        if self._run_vlm is None:
            return False
        img = self._capture_current_image()
        if img is None:
            return False
        q = build_t_visible_check_prompt(target_name)
        try:
            ans = str(self._run_vlm_with_keepalive(img, q, timeout_sec=10.0) or "").strip()
        except Exception as e:
            logger.warning("[T-Phase] VLM 抢断检查异常: %s", e)
            return False
        visible, reason = parse_visible_check_json(ans)
        if visible is None:
            visible = self._is_vlm_yes(ans)
        is_yes = bool(visible)
        logger.info(
            "[T-Phase] VLM 抢断检查结果: %s (raw=%s, reason=%s)",
            "YES" if is_yes else "NO",
            ans,
            reason[:120],
        )
        return is_yes

    def _execute_t_vlm_no_reposition(self, pos: Tuple[float, float, float]) -> None:
        """VLM=NO后的主动重定位：前推约3m + 偏头45°。"""
        try:
            yaw_rate = self._t_head_sweep_dir * math.radians(30.0)
            fut_y = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=0.0,
                vy_body=0.0,
                z_target=float(pos[2]),
                yaw_rate=yaw_rate,
                duration=1.5,
                tag="T_VLMNo_Yaw45",
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut_y,
                timeout_sec=2.0,
                poll_s=0.1,
                control_heartbeat=False,
            )
            fut_f = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=2.0,  # ~3m / 1.5s
                vy_body=0.0,
                z_target=float(pos[2]),
                yaw_rate=0.0,
                duration=1.5,
                tag="T_VLMNo_Forward3m",
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut_f,
                timeout_sec=2.0,
                poll_s=0.1,
                control_heartbeat=False,
            )
            self._t_head_sweep_dir *= -1.0
        except Exception as e:
            logger.warning("[T-Phase] VLM=NO 重定位动作失败: %s", e)

    def _execute_t_head_sweep(self, pos: Tuple[float, float, float]) -> None:
        """无框时的偏航探头：左右30°扫视，优先把边缘目标逼进FOV。"""
        try:
            yaw_rate = self._t_head_sweep_dir * math.radians(30.0)
            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=0.0,
                vy_body=0.0,
                z_target=float(pos[2]),
                yaw_rate=yaw_rate,
                duration=1.0,
                tag="T_NoBox_HeadSweep30",
                owner=self._owner,
            )
            self._wait_future_with_keepalive(
                fut,
                timeout_sec=1.5,
                poll_s=0.1,
                control_heartbeat=False,
            )
            self._t_head_sweep_dir *= -1.0
            self._t_last_head_sweep_mono = time.monotonic()
            logger.info("[T-Phase] 无框探头：执行±30°偏航扫视。")
        except Exception as e:
            logger.warning("[T-Phase] 无框偏航探头失败: %s", e)

    def _execute_phase_L(self) -> None:
        """
        L 相：感知优先级 —— 优先参照物 Anchor（中继远航）→ 次优先/兜底：直击 Target (V0) → 失败。
        """
        if not self._ensure_climb_for_search():
            self.state = LTEPhase.FAILED
            return
        # L 相硬预算：超过 90s 立即强制切入 Proxy 近场盲搜
        if (time.time() - float(getattr(self, "_l_phase_start_time", time.time()))) > 90.0:
            pos_now = self.api.get_position()
            if pos_now is not None and len(pos_now) >= 3:
                yaw_now = self._current_yaw_deg()
                if yaw_now is None:
                    yaw_now = 0.0
                yaw_rad = math.radians(float(yaw_now))
                blind_anchor = (
                    float(pos_now[0] + math.cos(yaw_rad) * 10.0),
                    float(pos_now[1] + math.sin(yaw_rad) * 10.0),
                    float(pos_now[2]),
                )
                self.ctx.anchor_world = blind_anchor
                self.ctx.proxy_world = blind_anchor
                self.ctx.proxy_arrived = False
                self.ctx.proxy_retry_count = 0
                self._proxy_relation_reposition_done = False
                self._proxy_translation_stage = 0
                self._l_translation_stage = 0
                self._l_pipeline_rounds = 0
                self._l_pipeline_exhausted_since = None
                logger.warning("[Phase L] 硬预算超时(>90s)，强制早退切入 PHASE_PROXY_APPROACH。")
                self.state = LTEPhase.PHASE_PROXY_APPROACH
                self._phase_start_mono = time.monotonic()
                return

        def _safe_call(
            fn: Optional[Callable[[], Optional[Tuple[float, float, float]]]],
            name: str,
        ) -> Optional[Tuple[float, float, float]]:
            if fn is None:
                return None
            try:
                out = fn()
            except Exception as e:
                logger.warning(f"[Phase L] {name} 回调异常，已忽略: {e}")
                return None
            if out is None:
                return None
            try:
                t = tuple(float(x) for x in out[:3])
                return (t[0], t[1], t[2])
            except (TypeError, ValueError, IndexError) as e:
                logger.warning(f"[Phase L] {name} 返回值非法: {out} → {e}")
                return None

        # --- 优先：参照物中继 (V1/V2)；需区分真实几何深度 vs 语义意向点 ---
        anchor_pos = _safe_call(self._search_anchor, "search_anchor_fn")
        if anchor_pos is not None:
            self._l_anchor_streak += 1
            self._l_target_streak = 0
            if self._l_anchor_streak >= self._l_streak_required:
                if float(self.ctx.last_detection_conf) < float(self._transition_anchor_min_conf):
                    logger.warning(
                        "[Phase L] Anchor 置信度过低(conf=%.3f < %.3f)，拒绝切 Proxy，继续搜索。",
                        float(self.ctx.last_detection_conf),
                        float(self._transition_anchor_min_conf),
                    )
                    self._l_anchor_streak = 0
                    anchor_pos = None
                else:
                    bb = self.ctx.last_bbox
                    hw = self.ctx.last_image_hw
                    area_ok = float(getattr(self.ctx, "last_area_ratio", 0.0)) > float(self._transition_anchor_min_area)
                    center_ok = False
                    if bb is not None and hw is not None:
                        cx = 0.5 * (float(bb[0]) + float(bb[2]))
                        cy = 0.5 * (float(bb[1]) + float(bb[3]))
                        if self._l_anchor_prev_center is not None:
                            d = abs(cx - float(self._l_anchor_prev_center[0])) + abs(cy - float(self._l_anchor_prev_center[1]))
                            center_ok = d < float(self._transition_anchor_center_drift_px)
                        self._l_anchor_prev_center = (cx, cy)
                    if not (area_ok or center_ok):
                        logger.warning(
                            "[Phase L] Anchor 双条件未达标(conf已过, area_ok=%s center_ok=%s)，拒绝切 Proxy。",
                            area_ok,
                            center_ok,
                        )
                        self._l_anchor_streak = 0
                        anchor_pos = None
            if self._l_anchor_streak >= self._l_streak_required and anchor_pos is not None:
                pos = self.api.get_position()
                if pos is None:
                    self.state = LTEPhase.FAILED
                    return
                # --- Patch A: 拦截纯意向点，禁止越权直接进 Proxy ---
                if self._is_semantic_intent_target(pos, anchor_pos):
                    self._l_intent_invalid_count += 1
                    dist_est = float(np.linalg.norm(
                        np.asarray(anchor_pos, dtype=float) - np.asarray(pos, dtype=float)
                    ))
                    area_ratio = float(getattr(self.ctx, "last_area_ratio", 0.0))
                    logger.warning(
                        "[Phase L] 发现 Anchor 但疑似深度无效意向点 (d≈%.1fm)，"
                        "拒绝切入 Proxy，继续物理环扫或等待有效深度...",
                        dist_est,
                    )
                    self.ctx.anchor_world = anchor_pos
                    self.ctx.is_anchor_depth_valid = False
                    # 通道 B：视觉面积代理逃生舱
                    if area_ratio > float(self._l_area_proxy_threshold):
                        yaw_proxy = math.atan2(
                            float(anchor_pos[1]) - float(pos[1]),
                            float(anchor_pos[0]) - float(pos[0]),
                        )
                        if self.ctx.last_bbox is not None and self.ctx.last_image_hw is not None:
                            try:
                                from utils.quaternion_utils import quaternion_to_yaw

                                bb = self.ctx.last_bbox
                                _, w = int(self.ctx.last_image_hw[0]), int(self.ctx.last_image_hw[1])
                                if bb is not None and w > 0:
                                    cx = 0.5 * (float(bb[0]) + float(bb[2]))
                                    dx_norm = (cx / float(w)) - 0.5
                                    yaw_delta_deg = max(-25.0, min(25.0, float(dx_norm) * 50.0))
                                    ori = self.api.get_orientation()
                                    if ori is not None and len(ori) >= 4:
                                        yaw_now = float(
                                            quaternion_to_yaw(
                                                ori[0], ori[1], ori[2], ori[3], degrees=False
                                            )
                                        )
                                        yaw_proxy = yaw_now + math.radians(yaw_delta_deg)
                            except Exception:
                                pass
                        # 动态中继前推：大建筑更大推移，避免“贴墙绕后失败”
                        hint_txt = f"{self._nl_command} {self._direction_hint} {self._fine_target} {self._evidence_target}".lower()
                        is_building_like = any(k in hint_txt for k in ("building", "house", "roof", "楼", "房"))
                        if area_ratio > 0.10 and is_building_like:
                            forward = 25.0
                        elif area_ratio < 0.02:
                            forward = 8.0
                        else:
                            forward = 15.0
                        pseudo_proxy = (
                            float(pos[0] + math.cos(yaw_proxy) * forward),
                            float(pos[1] + math.sin(yaw_proxy) * forward),
                            float(pos[2]),
                        )
                        self.ctx.proxy_world = pseudo_proxy
                        self.ctx.pan_index = 0
                        self.ctx.proxy_arrived = False
                        self.ctx.proxy_retry_count = 0
                        self._proxy_relation_reposition_done = False
                        logger.warning(
                            "[Phase L] 深度持续失效！触发 BBox 面积代理逃生舱 (AreaRatio=%.5f)，"
                            "强行生成 %.1fm 伪中继点 %s，跃迁至 Proxy！",
                            area_ratio,
                            forward,
                            pseudo_proxy,
                        )
                        self.state = LTEPhase.PHASE_PROXY_APPROACH
                        self._phase_start_mono = time.monotonic()
                        self._l_anchor_streak = 0
                        self._l_target_streak = 0
                        return
                    if (
                        self._l_intent_invalid_count >= self._l_intent_probe_trigger
                        and self._l_intent_probe_count < self._l_intent_probe_limit
                    ):
                        self._l_intent_probe_count += 1
                        logger.info(
                            "[Phase L] 连续命中无深度 Anchor(%d 次)，触发前探 %d/%d。",
                            self._l_intent_invalid_count,
                            self._l_intent_probe_count,
                            self._l_intent_probe_limit,
                        )
                        self._active_intent_anchor_probe(pos, anchor_pos)
                    elif self._l_intent_probe_count >= self._l_intent_probe_limit:
                        logger.warning(
                            "[Phase L] 意向点前探已达上限(%d次)，不再前探，交由全局 Watchdog 环扫脱困。",
                            self._l_intent_probe_limit,
                        )
                    self._l_anchor_streak = 0
                    return
                # --- 真实几何 Anchor，正常切入 Proxy ---
                self._l_intent_invalid_count = 0
                self._l_intent_probe_count = 0
                self.ctx.is_anchor_depth_valid = True
                print(
                    f"🎯 [迟滞环通过] 连续 {self._l_streak_required} 帧锁定 Anchor（几何深度有效），正式切入 Proxy 阶段！"
                )
                logger.info(
                    "[Phase L] 已获参照物世界点（几何深度有效），准备执行中继 → PHASE_PROXY_APPROACH"
                )
                self.ctx.anchor_world = anchor_pos
                self.ctx.proxy_world = self._compute_standoff(anchor_pos, pos)
                self.ctx.pan_index = 0
                self.ctx.proxy_arrived = False
                self.ctx.proxy_retry_count = 0
                self._proxy_relation_reposition_done = False
                logger.info(
                    f"LTE L→Proxy standoff={self.ctx.standoff_m:.1f}m proxy={self.ctx.proxy_world}"
                )
                self.state = LTEPhase.PHASE_PROXY_APPROACH
                self._phase_start_mono = time.monotonic()
                self._l_anchor_streak = 0
                self._l_target_streak = 0
                self._l_pipeline_rounds = 0
                return
        else:
            self._l_anchor_streak = 0
            self._l_intent_invalid_count = 0
            self._l_anchor_prev_center = None

        # --- 次优先 / 兜底：直击目标 (V0) ---
        target_pos = _safe_call(self._search_target, "search_target_fn")
        if target_pos is not None:
            self._l_target_streak += 1
            if self._l_target_streak >= self._l_streak_required:
                if float(self.ctx.last_detection_conf) < float(self._transition_target_min_conf):
                    logger.warning(
                        "[Phase L] Target 置信度过低(conf=%.3f < %.3f)，拒绝切 T，继续搜索。",
                        float(self.ctx.last_detection_conf),
                        float(self._transition_target_min_conf),
                    )
                    self._l_target_streak = 0
                    target_pos = None
                if target_pos is None:
                    # 降级为“未满足切换条件”，继续后续搜索/快瞥流程
                    pass
                else:
                    print(
                        f"🎯 [迟滞环通过] 连续 {self._l_streak_required} 帧锁定 Target，正式切入 T 阶段！"
                    )
                    logger.info(
                        "========== [Phase L] 未检出参照物，但细粒度目标直接可见 (V0 兜底)！切入 PHASE_T_SERVO！ =========="
                    )
                    self.ctx.target_world = target_pos
                    self.ctx.pan_index = 0
                    self.ctx.is_fallback_triggered = False
                    self.state = LTEPhase.PHASE_T_SERVO
                    self._phase_start_mono = time.monotonic()
                    self._l_target_streak = 0
                    self._l_anchor_streak = 0
                    self._l_pipeline_rounds = 0
                    return
        else:
            # 一旦闪烁丢失，清零计数，拒绝单帧误触发
            self._l_target_streak = 0

        # --- 多摄矩阵（L 相）：高空、已徘回足够时间且前视仍双无检出 → 下视抽检（不在 L 相主动降高） ---
        pos_mv = self.api.get_position()
        phase_elapsed_l = float(time.monotonic() - float(self._phase_start_mono))
        if (
            anchor_pos is None
            and target_pos is None
            and pos_mv is not None
            and len(pos_mv) >= 3
            and (not self._l_high_alt_multiview_done)
            and phase_elapsed_l >= float(self._l_multiview_min_phase_sec)
            and float(pos_mv[2]) <= float(self._l_multiview_z_threshold)
            and self._downward_detect is not None
        ):
            self._l_high_alt_multiview_done = True
            logger.info(
                "[Phase L] 高空(NED z=%.2f ≤ %.2f)且 L 已持续 %.1fs：执行下视抽检（L 相禁用自动下降）",
                float(pos_mv[2]),
                float(self._l_multiview_z_threshold),
                phase_elapsed_l,
            )
            try:
                dimg = self.api.get_downward_rgb()
                if dimg is not None:
                    try:
                        det = self._downward_detect(dimg, min_area_ratio=0.0)  # 放开面积过滤，避免吞掉高空小目标
                    except TypeError:
                        det = self._downward_detect(dimg)
                    if det and det.get("bbox") is not None:
                        dc = float(det.get("conf", 0.0))
                        if dc >= float(self._l_downward_feedback_min_conf):
                            bb = det["bbox"]
                            self.update_detection_feedback(
                                (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                                dc,
                                det.get("image_hw") or (int(dimg.shape[0]), int(dimg.shape[1])),
                                "l_downward_rgb",
                                float("nan"),
                            )
                            logger.info(
                                "[Phase L] 下视 YOLO 高置信(conf=%.3f≥%.3f)，刷新 last_bbox。",
                                dc,
                                float(self._l_downward_feedback_min_conf),
                            )
                            # 下视已确认目标线索：切入 T 相，后续高度由 T/E 管理
                            self.ctx.target_world = (
                                float(pos_mv[0]),
                                float(pos_mv[1]),
                                float(pos_mv[2]),
                            )
                            self.ctx.pan_index = 0
                            self.ctx.is_fallback_triggered = False
                            self.state = LTEPhase.PHASE_T_SERVO
                            self._phase_start_mono = time.monotonic()
                            self._l_target_streak = 0
                            self._l_anchor_streak = 0
                            logger.info("[Phase L] 下视命中后切入 PHASE_T_SERVO（L 相不做下降）。")
                            return
                        else:
                            logger.info(
                                "[Phase L] 下视有框但置信偏低(conf=%.3f < %.3f)，不写入前视反馈，避免假阳。",
                                dc,
                                float(self._l_downward_feedback_min_conf),
                            )
            except Exception as e:
                logger.warning("[Phase L] 下视多摄路径异常: %s", e)
            return

        # --- 兜底：继续留在 L 相搜索 ---
        # 不立即FAILED，交给 L 相 watchdog（45s）做更高层抢救（360°大扫视）
        logger.debug(
            "[Phase L] 当前帧未满足切换条件（anchor_streak=%d,target_streak=%d），继续搜索。",
            self._l_anchor_streak,
            self._l_target_streak,
        )
        # InfoGain 只记分，不再直接触发物理动作（控制权收束）
        self._info_gain_score(action="L_Search")
        if anchor_pos is None and target_pos is None:
            if int(self._l_pipeline_rounds) >= 2:
                pos_now = self.api.get_position()
                if pos_now is not None and len(pos_now) >= 3:
                    yaw_now = self._current_yaw_deg()
                    if yaw_now is None:
                        yaw_now = 0.0
                    yaw_rad = math.radians(float(yaw_now))
                    blind_anchor = (
                        float(pos_now[0] + math.cos(yaw_rad) * 10.0),
                        float(pos_now[1] + math.sin(yaw_rad) * 10.0),
                        float(pos_now[2]),
                    )
                    self.ctx.anchor_world = blind_anchor
                    self.ctx.proxy_world = blind_anchor
                    self.ctx.proxy_arrived = False
                    self.ctx.proxy_retry_count = 0
                    self._proxy_relation_reposition_done = False
                    self._proxy_translation_stage = 0
                    self._l_translation_stage = 0
                    self._l_pipeline_rounds = 0
                    self._l_pipeline_exhausted_since = None
                    logger.warning(
                        "[Phase L] SequentialPipeline 达到2轮仍无稳定发现，强制早退切入 Proxy 近场盲搜。"
                    )
                    self.state = LTEPhase.PHASE_PROXY_APPROACH
                    self._phase_start_mono = time.monotonic()
                    return
            if int(self._l_translation_stage) < 3:
                self._translation_first_probe(phase="L")
            else:
                if self._l_pipeline_exhausted_since is None:
                    self._l_pipeline_exhausted_since = time.monotonic()
                    logger.warning("[Phase L] 顺序管线已执行完(偏航→前推→侧移)，等待末级兜底。")
        else:
            self._l_pipeline_exhausted_since = None
            self._l_translation_stage = 0
        return

    def _execute_proxy_approach(self) -> None:
        """
        中继相（Zero-Sweep Proxy）：
        抵达中继后禁止多拍原地扫视，仅允许“单次对准 -> 立即判定 -> 立刻位移脱困”。
        """
        anchor = self.ctx.anchor_world
        proxy = self.ctx.proxy_world
        if anchor is None or proxy is None:
            self.state = LTEPhase.FAILED
            return

        # --- 第一层：纯物理导航（本 tick 不做任何目标检测）---
        if not self.ctx.proxy_arrived:
            pos0 = self.api.get_position()
            if pos0 is None:
                self.state = LTEPhase.FAILED
                return
            self._lte_pulse_keepalive_if_due(control_heartbeat=False)
            logger.info(
                f"[Phase Proxy] 开始飞往中继点: {proxy}（retry={self.ctx.proxy_retry_count}）…"
            )
            # 一击对准：只做一次朝向，不做 YawRateClosedLoop 多拍修正
            pos_for_yaw = self.api.get_position()
            if pos_for_yaw is not None and len(pos_for_yaw) >= 3:
                yaw_to_anchor = self._yaw_deg_toward_anchor(anchor, pos_for_yaw)
                if yaw_to_anchor is not None:
                    self._rotate_to_yaw_world(yaw_to_anchor, join_timeout_s=0.6, sleep_after_s=0.0)
            if not self._safe_move_to_proxy(proxy, velocity=6.0):
                self.state = LTEPhase.FAILED
                return
            self.ctx.proxy_arrived = True
            self._proxy_relation_initial_lateral_done = False
            return

        # --- 已站稳：单次对准 + 立即判定 ---
        pos = self.api.get_position()
        if pos is None:
            self.state = LTEPhase.FAILED
            return
        if (not self._proxy_relation_initial_lateral_done) and self._has_lateral_relation_hint():
            self._proxy_relation_initial_lateral_done = True
            lr = self._preferred_lateral_sign()
            dy_init = float(self._relation_initial_lateral_dy_m) * float(lr if lr != 0 else 1.0)
            self._parallax_explore_shift(
                reason="Proxy_RelationInitialLateral",
                dy_m=dy_init,
                dx_m=2.0,
                prefer_relation=True,
                force=True,
            )
            yaw_now = self._current_yaw_deg()
            if yaw_now is not None:
                self._rotate_to_yaw_world(yaw_now + (15.0 * float(lr)), join_timeout_s=0.5, sleep_after_s=0.0)
            return

        # back/behind 任务：到达 anchor 前方后优先做几何位姿转移
        if (not self._proxy_relation_reposition_done) and self._has_back_relation_hint():
            self._proxy_relation_reposition_done = True
            logger.info("[Proxy] behind/back 任务：优先执行 Relation Pose 重定位。")
            if self._execute_proxy_relation_reposition(anchor):
                return
            logger.warning("[Proxy] Relation Pose 重定位失败，转入位移脱困。")
            self._translation_first_probe(phase="Proxy")
            return

        self._lte_pulse_keepalive_if_due(control_heartbeat=False)
        target_pos = self._safe_call_target_proxy()
        if self._takeover_triggered_this_tick:
            return

        # 只要有疑似框，计算偏航并一次对准（禁止多 loop 扫视）
        if self.ctx.last_bbox is not None and self.ctx.last_image_hw is not None:
            yaw_now = self._current_yaw_deg()
            if yaw_now is not None:
                bb = self.ctx.last_bbox
                hw = self.ctx.last_image_hw
                cx = 0.5 * (float(bb[0]) + float(bb[2]))
                w = max(1.0, float(hw[1]))
                dx = (cx / w) - 0.5
                yaw_delta = float(np.clip(dx * 60.0, -25.0, 25.0))
                self._rotate_to_yaw_world(yaw_now + yaw_delta, join_timeout_s=0.5, sleep_after_s=0.0)
                target_pos = self._safe_call_target_proxy()
                if self._takeover_triggered_this_tick:
                    return

        if target_pos is not None and float(self.ctx.last_detection_conf) >= float(self._transition_target_min_conf):
            logger.info(
                "========== [Phase Proxy] 成功锁定最终目标！切入 PHASE_T_SERVO =========="
            )
            self.ctx.target_world = target_pos
            self.ctx.target_from_intent = self._is_semantic_intent_target(pos, target_pos)
            self.ctx.pan_index = 0
            self.ctx.is_fallback_triggered = False
            self._proxy_rotation_no_yield_count = 0
            self.state = LTEPhase.PHASE_T_SERVO
            return

        # 不达标则立即位移脱困，不允许原地微调扫视
        if target_pos is not None and float(self.ctx.last_detection_conf) < float(self._transition_target_min_conf):
            logger.warning(
                "[Phase Proxy] Target 置信度过低(conf=%.3f < %.3f)，立即执行位移脱困。",
                float(self.ctx.last_detection_conf),
                float(self._transition_target_min_conf),
            )
        # InfoGain 只打分，不再抢控制权触发位移
        self._info_gain_score(action="Proxy_Search")
        self._translation_first_probe(phase="Proxy")
        return

        # --- 第三层：容错 — 当前位与 Anchor 中点作为新中继，再飞一轮 ---
        if self.ctx.proxy_retry_count < 1:
            logger.warning(
                "[Phase Proxy] 首轮扫视未找到目标，启动容错：向 Anchor 几何中点逼近重搜！"
            )
            zx = proxy[2]
            self.ctx.proxy_world = (
                (pos[0] + anchor[0]) * 0.5,
                (pos[1] + anchor[1]) * 0.5,
                float(zx),
            )
            self.ctx.proxy_arrived = False
            self.ctx.proxy_retry_count += 1
            self._proxy_relation_reposition_done = False
            logger.info(f"[Phase Proxy] 新中继点（中点）: {self.ctx.proxy_world}")
            return

        # [终局兜底：语义降级伺服] 细粒度 Target 始终未检出时，沿用已锁定的宏观 Anchor，把判决交给 VLM
        logger.warning(
            "========== [Phase Proxy] 逼近重搜后仍未锁定细粒度 Target！触发语义降级 =========="
        )
        logger.warning(
            "放弃寻找 Target，直接沿用宏观 Anchor %s 作为最终伺服目标（Z 上抬 2m NED）！",
            self.ctx.anchor_world,
        )
        if not self._is_space_above_clear(clearance_m=3.0):
            logger.warning("[Safety] 降级上浮受阻，上方空间不足。")
            try:
                fut = self.api.hover(owner=self._owner)
                if fut is not None:
                    safe_wait_future(fut, timeout_sec=2.0)
            except Exception:
                pass
            return
        fallback_target = list(self.ctx.anchor_world)
        fallback_target[2] -= 2.0
        self.ctx.target_world = (
            float(fallback_target[0]),
            float(fallback_target[1]),
            float(fallback_target[2]),
        )
        self.ctx.target_from_intent = False
        self.ctx.pan_index = 0
        self.ctx.is_fallback_triggered = True
        self.state = LTEPhase.PHASE_T_SERVO
        return

    def _execute_phase_T(self) -> None:
        """逼近 Target：战术下降 + 近场下视兜底 + 物理/视觉双门控。"""
        if self.ctx.target_world is None:
            now = time.monotonic()
            if self._t_null_target_since is None:
                self._t_null_target_since = now
            self._t_null_target_recoveries += 1
            # 先尝试重新感知，若恢复成功立即回到 IBVS
            tw_recover = self._safe_call_target_proxy()
            if self._takeover_triggered_this_tick:
                return
            if tw_recover is not None:
                self.ctx.target_world = tw_recover
                self._t_null_target_since = None
                self._t_micro_escape_step = 0
                self._t_null_target_recoveries = 0
                logger.info("[T-Phase] target_world 恢复成功，退出微动作脱困并恢复IBVS。")
                return
            # 连续无检出超过3秒：主动微动作脱困（左看/右看/前挪交替）
            elapsed = float(now - float(self._t_null_target_since))
            if elapsed >= 3.0:
                pos_now = self.api.get_position()
                if pos_now is not None and len(pos_now) >= 3:
                    self._execute_t_micro_escape((float(pos_now[0]), float(pos_now[1]), float(pos_now[2])))
                    # 脱困后立即再试一轮检测
                    tw_recover2 = self._safe_call_target_proxy()
                    if self._takeover_triggered_this_tick:
                        return
                    if tw_recover2 is not None or float(self.ctx.last_area_ratio) > 1e-6:
                        if tw_recover2 is not None:
                            self.ctx.target_world = tw_recover2
                        self._t_null_target_since = None
                        self._t_micro_escape_step = 0
                        self._t_null_target_recoveries = 0
                        logger.info("[T-Phase] 微动作脱困后恢复检测，返回IBVS。")
                        return
            # 超过恢复上限再回退相位，避免无限循环
            if self._t_null_target_recoveries > self._t_null_target_recovery_limit:
                logger.warning(
                    "[T-Phase] target_world 连续为空且微动作未恢复，触发相位回退 (%d/%d)。",
                    self._t_null_target_recoveries,
                    self._t_null_target_recovery_limit,
                )
                if self.ctx.anchor_world is not None:
                    self.ctx.proxy_arrived = True
                    self.ctx.pan_index = 0
                    self.state = LTEPhase.PHASE_PROXY_APPROACH
                else:
                    self.state = LTEPhase.PHASE_L_SEARCH
                self._t_null_target_since = None
                self._t_micro_escape_step = 0
            return
        self._t_null_target_recoveries = 0
        self._t_null_target_since = None
        self._t_step_counter += 1
        self._lte_pulse_keepalive_if_due(control_heartbeat=False)
        # 水平转角累计后：专用下视 RGB 过 YOLO（不前视低头），检出则标记 found_via_downward 并切 E
        if self.ctx.last_bbox is None or float(self.ctx.last_area_ratio) <= 1e-5:
            y_sample = self._current_yaw_deg()
            if y_sample is not None and self._t_last_yaw_sample_deg is not None:
                self._t_horizon_yaw_accum_deg += abs(
                    self._angle_diff_deg(self._t_last_yaw_sample_deg, y_sample)
                )
            if y_sample is not None:
                self._t_last_yaw_sample_deg = y_sample
            if (
                self._t_horizon_yaw_accum_deg >= 330.0
                and (not self._t_downward_rgb_scan_attempted)
                and self._downward_detect is not None
            ):
                self._t_downward_rgb_scan_attempted = True
                dimg = None
                try:
                    dimg = self.api.get_downward_rgb()
                except Exception:
                    dimg = None
                if dimg is not None:
                    det = self._downward_detect(dimg)
                    if det and det.get("bbox") is not None:
                        bb = det["bbox"]
                        ih, iw = int(dimg.shape[0]), int(dimg.shape[1])
                        hw = det.get("image_hw") or (ih, iw)
                        try:
                            self.update_detection_feedback(
                                (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                                float(det.get("conf", 0.0)),
                                (int(hw[0]), int(hw[1])),
                                method="downward_rgb_t_scan",
                            )
                        except Exception:
                            pass
                        self.found_via_downward = True
                        logger.warning("[T-Phase] 水平环扫后下视 RGB 检出目标，切入 E。")
                        self.state = LTEPhase.PHASE_E_INSPECT
                        self._phase_start_mono = time.monotonic()
                        return
        else:
            self._t_horizon_yaw_accum_deg = 0.0
            y_clear = self._current_yaw_deg()
            self._t_last_yaw_sample_deg = y_clear

        old_target_world = tuple(self.ctx.target_world)
        pos = self.api.get_position()
        if pos is None:
            self.state = LTEPhase.FAILED
            return
        if self._t_start_z is None:
            self._t_start_z = float(pos[2])
        self._lte_pulse_keepalive_if_due(control_heartbeat=False)
        now_mono = time.monotonic()
        perception_updated = False
        tw = None
        # 感知与控制解耦：检测低频(2Hz默认)更新，控制高频复用上一帧缓存
        if (now_mono - float(self._t_last_perception_mono)) >= float(self._t_perception_interval_s):
            self._t_last_perception_mono = now_mono
            perception_updated = True
            tw = self._safe_call_target_proxy()
            if self._takeover_triggered_this_tick:
                return
        area_increasing = False
        prev_area = float(self._t_prev_area_ratio)
        tw_intent_like = False
        if tw is not None and (not self._visual_lock_engaged):
            old_dist = float(np.linalg.norm(np.asarray(old_target_world, dtype=float) - np.asarray(pos, dtype=float)))
            new_dist = float(np.linalg.norm(np.asarray(tw, dtype=float) - np.asarray(pos, dtype=float)))
            # 防过冲关键：拒绝“目标点突跳到远处”的更新（常见于误检/地平面反投影抖动）
            if new_dist > (old_dist + 12.0) and float(self.ctx.last_area_ratio) < 0.02:
                logger.warning(
                    "[Phase T] 拒绝目标突跳更新：old_dist=%.2fm -> new_dist=%.2fm (area=%.4f)，保持旧目标防过冲。",
                    old_dist,
                    new_dist,
                    float(self.ctx.last_area_ratio),
                )
                tw = None
            else:
                intent_like = self._is_semantic_intent_target(pos, tw)
                tw_intent_like = bool(intent_like)
                if str(getattr(self.ctx, "last_geometry_method", "")) == "vlm_spatial_hint":
                    self.ctx.target_world = self._smooth_vlm_target_world(tw, old_target_world)
                else:
                    self._ema_vlm_target_world = None
                    self.ctx.target_world = tw
                self.ctx.target_from_intent = bool(intent_like)
                if self.ctx.last_bbox is not None:
                    self._t_last_locked_bbox = self.ctx.last_bbox
        elif tw is not None and self._visual_lock_engaged:
            logger.info("[T-Phase] 视觉锁死已激活，忽略 target_world 的几何更新。")
        else:
            logger.debug("LTE T: 深度/反投影暂不可用，保持当前 target_world 继续 IBVS。")
        if self.ctx.last_image_hw is not None:
            self.update_detection_feedback(
                self.ctx.last_bbox,
                self.ctx.last_detection_conf,
                self.ctx.last_image_hw,
            )
        area_increasing = self.ctx.last_area_ratio > (prev_area + 1e-4)
        if self.ctx.target_from_intent and area_increasing:
            if tw is not None and tw_intent_like:
                self.ctx.target_world = old_target_world
            logger.debug(
                "LTE T: intent目标且面积上升，冻结前推坐标并持续 IBVS 速度伺服。"
            )
        # 视觉锁死触发：近场大目标且低空阶段，不再受反投影跳点牵引
        if (not self._visual_lock_engaged) and float(self.ctx.last_area_ratio) > 0.05 and float(pos[2]) > -5.0:
            self._visual_lock_engaged = True
            self._visual_lock_target_world = tuple(self.ctx.target_world) if self.ctx.target_world is not None else None
            logger.warning(
                "[T-Phase] 视觉锁死激活：area=%.4f current_z=%.2f，冻结几何前推目标，仅执行IBVS微调。",
                float(self.ctx.last_area_ratio),
                float(pos[2]),
            )

        nav_tgt = self._visual_lock_target_world if self._visual_lock_engaged and self._visual_lock_target_world is not None else self.ctx.target_world
        dist = float(np.linalg.norm(np.array(nav_tgt) - np.array(pos)))
        dist_xy = float(
            np.linalg.norm(
                np.asarray([float(nav_tgt[0]) - float(pos[0]), float(nav_tgt[1]) - float(pos[1])], dtype=float)
            )
        )
        area_ratio = float(self.ctx.last_area_ratio)
        # T 相面积停滞早切：不再死等 60s watchdog
        now_stag = time.monotonic()
        if self._t_area_stag_last_improve_mono <= 0.0:
            self._t_area_stag_max = float(area_ratio)
            self._t_area_stag_last_improve_mono = now_stag
        elif float(area_ratio) > float(self._t_area_stag_max) + 0.0006:
            self._t_area_stag_max = float(area_ratio)
            self._t_area_stag_last_improve_mono = now_stag
        elif (now_stag - float(self._t_area_stag_last_improve_mono)) >= 10.0:
            logger.warning(
                "[Gate] T阶段面积停滞超时(>10s, max=%.4f curr=%.4f)，直接切入E。",
                float(self._t_area_stag_max),
                float(area_ratio),
            )
            self.state = LTEPhase.PHASE_E_INSPECT
            self._phase_start_mono = time.monotonic()
            return
        if self.ctx.last_bbox is not None and area_ratio > 0.012:
            ibvs_need = int(getattr(self, "_t_ibvs_streak_need", 5))
            self._t_ibvs_large_streak = max(int(getattr(self, "_t_ibvs_large_streak", 0)), ibvs_need)
            logger.warning(
                "[Gate] T阶段面积短路触发：area_ratio=%.4f > 0.012，忽略深度距离，强制切入E。",
                area_ratio,
            )
            self.state = LTEPhase.PHASE_E_INSPECT
            self._phase_start_mono = time.monotonic()
            return
        # 进入近场（<5m）后强制视觉锁死，避免几何跳点把机体拉走
        if (not self._visual_lock_engaged) and dist_xy < 5.0:
            self._visual_lock_engaged = True
            self._visual_lock_target_world = tuple(self.ctx.target_world) if self.ctx.target_world is not None else None
            logger.warning("[T-Phase] 近场(<5m)视觉锁死激活：冻结几何前推目标，仅按IBVS微调。")
        z_target_glide = self._compute_glide_z_target(dist_xy, float(pos[2]))
        is_ground_task = self._is_ground_object_task()
        if (dist_xy < 8.0) or (area_ratio > 0.02):
            z_target_glide = -3.0
            logger.info(
                "[Gate] 视觉优先强制下探触发：dist_xy=%.2fm area=%.4f，目标高度强制为 3.0m AGL",
                dist_xy,
                area_ratio,
            )
        # T->E 准拍照区：近场几何或大框面积，地物任务强制压低到 3m AGL
        in_ready_zone = bool((dist_xy < 6.0) or (area_ratio > 0.05))
        if in_ready_zone and is_ground_task:
            z_target_glide = -3.0
        # T 相单调近场高度锁：禁止反直觉上抬（NED中 z 越大越向地面）
        z_target_glide = float(max(float(pos[2]), float(z_target_glide)))
        if self.ctx.last_area_ratio <= 1e-5:
            if self._t_front_lost_since is None:
                self._t_front_lost_since = now_mono
            if self._t_no_bbox_since is None:
                self._t_no_bbox_since = now_mono
        else:
            self._t_front_lost_since = None
            self._t_no_bbox_since = None
            self._t_last_vlm_early_gate_mono = 0.0

        no_bbox_elapsed = (
            0.0 if self._t_no_bbox_since is None else float(now_mono - float(self._t_no_bbox_since))
        )
        # 5秒无框先做左右偏航探头，避免只做下视螺旋
        if (
            no_bbox_elapsed >= 5.0
            and (now_mono - float(self._t_last_head_sweep_mono)) >= 2.0
            and self.ctx.last_bbox is None
        ):
            self._execute_t_head_sweep((float(pos[0]), float(pos[1]), float(pos[2])))
        # 8秒无框触发VLM抢断：YES直接切E，NO则执行前推+45°重定位
        if no_bbox_elapsed >= 8.0 and self.ctx.last_bbox is None:
            if (now_mono - float(self._t_last_vlm_early_gate_mono)) >= 6.0:
                self._t_last_vlm_early_gate_mono = now_mono
                tgt = (self._fine_target or self._evidence_target or "target").replace("_", " ")
                if self._run_t_vlm_early_exit_check(tgt):
                    logger.warning("[T-Phase] 8s无框但VLM判断目标可见，直接抢断切入E阶段。")
                    self.state = LTEPhase.PHASE_E_INSPECT
                    self._phase_start_mono = time.monotonic()
                    return
                logger.info("[T-Phase] 8s无框且VLM=NO，执行前推3m+偏头45°后继续搜索。")
                self._execute_t_vlm_no_reposition((float(pos[0]), float(pos[1]), float(pos[2])))
                return
        if (
            is_ground_task
            and (dist_xy < 8.0 or area_ratio > 0.02)
            and self._t_front_lost_since is not None
            and (now_mono - self._t_front_lost_since) >= 1.0
        ):
            if not self._t_force_downward_mode:
                logger.warning("[Gate] 前视丢框>1s，永久切换下视接管 + 螺旋搜索。")
            self._t_force_downward_mode = True
        # 近场视觉优先：几何距离不可信时，仍允许按 area 触发下视接管
        near_field_by_vision = (dist_xy < 12.0 or area_ratio > 0.015)
        if (
            near_field_by_vision
            and z_target_glide < -5.0
            and (tw is None)
            and (self.ctx.last_bbox is None or area_ratio <= 1e-5)
        ):
            if not self._t_force_downward_mode:
                logger.info("[T-Phase] 前视丢失但处于近场，强制启动下视接管！")
            self._t_force_downward_mode = True
        if dist_xy < 25.0 and (self._t_step_counter % 10 == 0):
            logger.info(
                "[Gate] 战术下降触发，dist_xy=%.2fm，目标高度(AGL)=%.2fm",
                dist_xy,
                -float(z_target_glide),
            )
        # 时间放权保底：T阶段超过40s仍未进入准拍照区，强制进入E抓拍
        t_elapsed = float(time.monotonic() - float(getattr(self, "_phase_start_mono", time.monotonic())))
        if (not in_ready_zone) and t_elapsed > 40.0:
            logger.warning("[Watchdog] T阶段超过40s仍未进入准拍照区，强制切入E抓拍保底。")
            self.state = LTEPhase.PHASE_E_INSPECT
            self._phase_start_mono = time.monotonic()
            return
        # Proxy->T 视觉沉淀期：前1.5s只做IBVS对准，不做水平推进
        t_enter = self._t_enter_mono if self._t_enter_mono is not None else self._phase_start_mono
        in_settle = bool((time.monotonic() - float(t_enter)) < float(self._t_settle_sec))
        if in_settle and (self._t_step_counter % 5 == 0):
            logger.info("[T-Phase] 视觉沉淀期进行中(%.1fs)：仅姿态对准，暂停水平位移。", float(self._t_settle_sec))
        # T相主路径：地物近距模式下优先下视永久接管；其余按 IBVS/盲逼近
        if self._t_force_downward_mode:
            if self._try_downward_fallback_track(dist_xy, z_target_glide, force_handover=True):
                v = self._get_velocity()
                self.g_te.observe_frame(v, self.ctx.last_area_ratio, self.ctx.last_detection_conf)
                self._t_prev_area_ratio = float(self.ctx.last_area_ratio)
                return
            self._downward_spiral_search_step(z_target_glide)
            v = self._get_velocity()
            self.g_te.observe_frame(v, self.ctx.last_area_ratio, self.ctx.last_detection_conf)
            self._t_prev_area_ratio = float(self.ctx.last_area_ratio)
            return

        # 默认路径：有 bbox 用 IBVS；无 bbox 时恢复位移闭环（盲逼近 + 关系侧探）
        err = self._bbox_center_error_norm()
        if err is not None:
            dx_norm, dy_norm = err
            # 1) deadband: 框在中心5%内不转头，抑制抖动
            if abs(dx_norm) < self._t_deadband_x:
                raw_yaw_rate = 0.0
            else:
                sign_x = 1.0 if dx_norm > 0 else -1.0
                raw_yaw_rate = float(
                    np.clip((abs(dx_norm) - self._t_deadband_x) * 1.5 * sign_x, -0.8, 0.8)
                )
            # 2) EMA: 融合上一帧角速度，避免正负跳变“抽搐”
            yaw_rate = (
                self._t_yaw_ema_alpha * raw_yaw_rate
                + (1.0 - self._t_yaw_ema_alpha) * self._last_yaw_rate
            )
            self._last_yaw_rate = float(yaw_rate)
            vx_body = 1.0 if self.ctx.last_area_ratio > 0.015 else 2.0
            if in_settle:
                vx_body = 0.0
            # 视觉误差只做轻量修正，主高度由 Glide Slope 决定
            z_target = float(z_target_glide + np.clip(dy_norm * 0.25, -0.2, 0.2))
            z_target = float(max(float(pos[2]), float(z_target)))
            # 3) 柔性防撞护甲（Continuous Decay Braking）
            warn_dist = 5.0  # 开始减速距离
            safe_dist = 2.0  # 绝对刹停距离
            nearest = self._nearest_forward_obstacle_m(max_range_m=warn_dist + 1.0)
            if nearest is not None and nearest < warn_dist:
                # warn_dist -> 100%，safe_dist -> 0%
                decay_factor = max(
                    0.0,
                    min(1.0, (nearest - safe_dist) / max(1e-6, (warn_dist - safe_dist))),
                )
                vx_body = float(vx_body) * float(decay_factor)
                logger.warning(
                    f"⚠️ [柔性刹车] 前方 {nearest:.2f}m 有障碍，速度衰减至 {decay_factor * 100:.0f}%"
                )
            try:
                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                    vx_body=vx_body,
                    vy_body=0.0,
                    z_target=z_target,
                    yaw_rate=yaw_rate,
                    duration=0.2,
                    tag="T_Servo",
                    owner=self._owner,
                )
                if fut is not None:
                    self._wait_future_with_keepalive(
                        fut,
                        timeout_sec=0.4,
                        poll_s=0.1,
                        control_heartbeat=False,
                    )
            except Exception as e:
                logger.debug("LTE T: IBVS 速度指令发送失败（%s）", e)
        else:
            force_downward_handover = (tw is None) and (dist_xy < 12.0 or area_ratio > 0.015)
            if force_downward_handover:
                logger.info(
                    "[Gate] T阶段前视无框且近距(dist_xy=%.2fm area=%.4f)，触发下视强制接管。",
                    dist_xy,
                    area_ratio,
                )
            if self._try_downward_fallback_track(
                dist_xy,
                z_target_glide,
                force_handover=force_downward_handover,
            ):
                v = self._get_velocity()
                self.g_te.observe_frame(v, self.ctx.last_area_ratio, self.ctx.last_detection_conf)
                self._t_prev_area_ratio = float(self.ctx.last_area_ratio)
                return
            if not in_settle:
                self._blind_approach_or_side_probe(pos, nav_tgt, dist_xy)
        v = self._get_velocity()
        self.g_te.observe_frame(v, self.ctx.last_area_ratio, self.ctx.last_detection_conf)
        self._t_prev_area_ratio = float(self.ctx.last_area_ratio)

        # 准拍照区软切换：连续3帧中心偏移<10%直接切入E
        err2 = self._bbox_center_error_norm()
        if in_ready_zone and err2 is not None:
            dx2, dy2 = err2
            if abs(float(dx2)) < 0.10 and abs(float(dy2)) < 0.10:
                self._t_ready_stable_streak += 1
            else:
                self._t_ready_stable_streak = 0
            if self._t_ready_stable_streak >= 3:
                logger.info("[Gate] 准拍照区稳定对齐达标(3帧)，软切换进入E阶段。")
                self.state = LTEPhase.PHASE_E_INSPECT
                self._phase_start_mono = time.monotonic()
                return
        else:
            self._t_ready_stable_streak = 0

        # --- [新增：T 相盲飞保护机制] ---
        if perception_updated:
            if self.ctx.last_area_ratio <= 1e-5:
                self._t_blind_frames += 1
            else:
                self._t_blind_frames = 0

        # 如果连续 30 帧完全看不到目标框，回退 Proxy 重新扫视，避免盲推磨时间
        if self._t_blind_frames > self._t_blind_frames_limit:
            logger.warning(f"⚠️ T阶段目标持续丢失({self._t_blind_frames_limit}帧)！退回 Proxy 扫视。")
            self._t_blind_frames = 0
            self.ctx.proxy_retry_count += 1
            if self.ctx.proxy_retry_count > self._proxy_retry_limit:
                logger.error("❌ Proxy 重试次数耗尽，目标彻底丢失，强制进入 E 结算！")
                self.state = LTEPhase.PHASE_E_INSPECT
                self._phase_start_mono = time.monotonic()
                return
            self.ctx.proxy_arrived = True
            self.ctx.pan_index = 0
            self.state = LTEPhase.PHASE_PROXY_APPROACH
            self._phase_start_mono = time.monotonic()
            return
        # --------------------------------

        t_arrival_dist = 4.0
        is_physically_close = dist < t_arrival_dist
        ibvs_thr = float(getattr(self, "_t_ibvs_area_force", 0.08))
        ibvs_need = int(getattr(self, "_t_ibvs_streak_need", 5))
        if self.ctx.last_area_ratio > ibvs_thr:
            self._t_ibvs_large_streak += 1
        else:
            self._t_ibvs_large_streak = 0
        # 廉价视觉初筛：VLM 调用前需满足基础贴脸信号（低成本、抗误检）
        prescreen_area = float(getattr(self, "_t_vlm_prescreen_area", 0.005))
        prescreen_need = int(getattr(self, "_t_vlm_prescreen_streak_need", 2))
        if self.ctx.last_area_ratio > prescreen_area and self.ctx.last_bbox is not None:
            self._t_vlm_prescreen_streak += 1
        else:
            self._t_vlm_prescreen_streak = 0

        if self._t_ibvs_large_streak >= ibvs_need:
            logger.info(
                "========== [Phase T] IBVS：last_area_ratio=%.4f > %.2f 已连续 %d 帧，切入 E 相（不依赖米制 dist）==========",
                self.ctx.last_area_ratio,
                ibvs_thr,
                ibvs_need,
            )
            if dist > float(getattr(self, "_t_confirm_max_dist_m", 20.0)):
                logger.info(
                    "[Gate] 距离未达标，继续逼近：dist=%.2fm > %.2fm",
                    dist,
                    float(getattr(self, "_t_confirm_max_dist_m", 20.0)),
                )
            else:
                if self._t_vlm_prescreen_streak < prescreen_need:
                    logger.info(
                        "[Gate] 距离达标但视觉初筛未过(area=%.4f, streak=%d/%d, thr=%.4f)，继续 IBVS 逼近。",
                        self.ctx.last_area_ratio,
                        self._t_vlm_prescreen_streak,
                        prescreen_need,
                        prescreen_area,
                    )
                    return
                logger.info("[Gate] T->E 距离达标且视觉初筛通过，呼叫 VLM 确认中...")
                if self._attempt_t_to_e_with_vlm_gate("ibvs_area_streak"):
                    self.g_te.reset()
                    self._t_ibvs_large_streak = 0
                    self._t_vlm_prescreen_streak = 0
                    self.state = LTEPhase.PHASE_E_INSPECT
                else:
                    self._t_ibvs_large_streak = 0
            return

        if is_physically_close and self.ctx.is_fallback_triggered:
            logger.info(
                "========== [Phase T] 物理距离已达标且处于降级伺服状态，强制豁免 g_TE 门控！切入 E 相 =========="
            )
            if self._t_vlm_prescreen_streak < prescreen_need:
                logger.info(
                    "[Gate] fallback_close 距离达标但视觉初筛未过(area=%.4f, streak=%d/%d, thr=%.4f)，继续 IBVS 逼近。",
                    self.ctx.last_area_ratio,
                    self._t_vlm_prescreen_streak,
                    prescreen_need,
                    prescreen_area,
                )
                return
            if self._attempt_t_to_e_with_vlm_gate("fallback_close"):
                self.g_te.reset()
                self._t_ibvs_large_streak = 0
                self._t_vlm_prescreen_streak = 0
                self.ctx.is_fallback_triggered = False
                self.state = LTEPhase.PHASE_E_INSPECT
            return

        if not self.ctx.is_fallback_triggered and self.g_te.is_passed():
            logger.info(
                "========== [Phase T] 视觉门控 g_TE 已通过（无 dist<4m 硬性要求）！切入 E 相 =========="
            )
            if dist > float(getattr(self, "_t_confirm_max_dist_m", 20.0)):
                logger.info(
                    "[Gate] 距离未达标，继续逼近：dist=%.2fm > %.2fm",
                    dist,
                    float(getattr(self, "_t_confirm_max_dist_m", 20.0)),
                )
            else:
                if self._t_vlm_prescreen_streak < prescreen_need:
                    logger.info(
                        "[Gate] 距离达标但视觉初筛未过(area=%.4f, streak=%d/%d, thr=%.4f)，继续 IBVS 逼近。",
                        self.ctx.last_area_ratio,
                        self._t_vlm_prescreen_streak,
                        prescreen_need,
                        prescreen_area,
                    )
                    return
                logger.info("[Gate] T->E 距离达标且视觉初筛通过，呼叫 VLM 确认中...")
                if self._attempt_t_to_e_with_vlm_gate("g_te_passed"):
                    self.g_te.reset()
                    self._t_ibvs_large_streak = 0
                    self._t_vlm_prescreen_streak = 0
                    self.state = LTEPhase.PHASE_E_INSPECT
        elif self.ctx.is_fallback_triggered and dist <= getattr(
            self, "_t_emergency_snap_m", 1.2
        ):
            snap = float(getattr(self, "_t_emergency_snap_m", 1.2))
            logger.info(
                "========== [Phase T] 降级伺服 + 物理极近 (dist=%.2fm, snap≤%.2fm)，紧急距离豁免切入 E 相 ==========",
                dist,
                snap,
            )
            if self._t_vlm_prescreen_streak < prescreen_need:
                logger.info(
                    "[Gate] fallback_snap 距离达标但视觉初筛未过(area=%.4f, streak=%d/%d, thr=%.4f)，继续 IBVS 逼近。",
                    self.ctx.last_area_ratio,
                    self._t_vlm_prescreen_streak,
                    prescreen_need,
                    prescreen_area,
                )
                return
            if self._attempt_t_to_e_with_vlm_gate("fallback_emergency_snap"):
                self.g_te.reset()
                self._t_ibvs_large_streak = 0
                self._t_vlm_prescreen_streak = 0
                self.state = LTEPhase.PHASE_E_INSPECT
        else:
            logger.info(
                "LTE T: IBVS streak=%d/%d area_ratio=%.4f dist=%.2fm (g_TE / 降级 snap)",
                self._t_ibvs_large_streak,
                ibvs_need,
                self.ctx.last_area_ratio,
                dist,
            )

    def _execute_phase_E(self) -> None:
        """E阶段三步构图法：Before快照 -> 离散微调(<=2次) -> After快照并交卷。"""
        case_id = "1"
        m = re.search(r"ST(\d+)", str(getattr(self, "_evidence_snapshot_name", "") or ""))
        if m:
            case_id = str(m.group(1))
        before_name = f"CaseStudy_{case_id}_E_Before_Framing.jpg"
        after_name = f"CaseStudy_{case_id}_E_After_Framing.jpg"

        def _save_case_study(img: np.ndarray, name: str) -> None:
            if cv2 is None or img is None:
                return
            try:
                self._debug_evidence_dir.mkdir(parents=True, exist_ok=True)
                canvas = img.copy()
                if self.ctx.last_bbox is not None:
                    x1, y1, x2, y2 = [int(round(float(v))) for v in self.ctx.last_bbox]
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
                fpath = (self._debug_evidence_dir / name).resolve()
                logger.info("[ImageSave] 准备保存证据图到: %s", str(fpath))
                ok = cv2.imwrite(str(fpath), canvas)
                if ok:
                    logger.info("[ImageSave] 证据图保存成功: %s", str(fpath))
                else:
                    logger.error("[ImageSave] 证据图保存失败（cv2.imwrite 返回 False）: %s", str(fpath))
            except Exception as e:
                logger.error("[ImageSave] CaseStudy 图片保存异常: %s", e)

        def _need_boundary_retreat(bbox: Optional[Tuple[float, float, float, float]], hw: Optional[Tuple[int, int]]) -> bool:
            if bbox is None or hw is None:
                return False
            h, w = int(hw[0]), int(hw[1])
            if h <= 0 or w <= 0:
                return False
            x1, y1, x2, y2 = [float(v) for v in bbox]
            margin_x = 0.05 * float(w)
            margin_y = 0.05 * float(h)
            return bool(x1 < margin_x or y1 < margin_y or x2 > (w - margin_x) or y2 > (h - margin_y))

        def _bbox_center_offset(bbox: Optional[Tuple[float, float, float, float]], hw: Optional[Tuple[int, int]]) -> Optional[Tuple[float, float]]:
            if bbox is None or hw is None:
                return None
            h, w = int(hw[0]), int(hw[1])
            if h <= 0 or w <= 0:
                return None
            x1, y1, x2, y2 = [float(v) for v in bbox]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            dx = (cx / float(w)) - 0.5
            dy = (cy / float(h)) - 0.5
            return (float(dx), float(dy))

        def _hover_stabilize() -> None:
            try:
                fut = self.api.hover(owner=self._owner)
                if fut is not None:
                    self._wait_future_with_keepalive(
                        fut,
                        timeout_sec=float(self._e_clear_hover_fut_timeout_sec),
                        poll_s=0.1,
                        control_heartbeat=False,
                    )
            except Exception:
                pass
            time.sleep(max(0.0, float(self._e_clear_hover_settle_sec)))

        # 0) CDQG：高度阶梯下降（下视路径更深）
        try:
            if bool(getattr(self, "found_via_downward", False)):
                self.api.descend_by(5.0, velocity=2.0, owner=self._owner)
                logger.info("[Phase E] CDQG：下视检出路径，descend_by(5.0)。")
            else:
                self.api.descend_by(3.0, velocity=2.0, owner=self._owner)
                logger.info("[Phase E] CDQG：前视路径，descend_by(3.0)。")
        except Exception as e:
            logger.warning("[Phase E] descend_by 异常（忽略继续）: %s", e)

        # 1) 入场快照（Before）
        img_before = self._capture_current_image()
        if img_before is None:
            self.state = LTEPhase.FAILED
            return
        _save_case_study(img_before, before_name)

        # 2) CDQG 微调循环（最多 3 次）：有框几何规则；无框走 VLM 神经符号微调
        framing_start = time.monotonic()
        ev_text = (self._evidence_target or self._fine_target or "target").replace("_", " ")
        logger.info(
            "[Phase E] evidence_target=%s fine_target=%s using=%s",
            str(self._evidence_target),
            str(self._fine_target),
            ev_text,
        )
        vlm_adjust_count = 0
        max_vlm_adjusts = 3
        last_e_action: Optional[str] = None
        e_action_streak = 0
        _any_e_subgate = (
            bool(self._g_scale_enable) or bool(self._g_center_enable) or bool(self._g_clear_enable)
        )
        if self._e_enable_quality_gate and _any_e_subgate:
            if self._g_clear_enable:
                logger.info(
                    "[Phase E] G_clear settle: hover_fut_timeout=%.2fs sleep=%.2fs",
                    float(self._e_clear_hover_fut_timeout_sec),
                    float(self._e_clear_hover_settle_sec),
                )
            for _ in range(3):
                self._diag_sg_adjusts = int(getattr(self, "_diag_sg_adjusts", 0)) + 1
                if self._g_clear_enable:
                    _hover_stabilize()
                else:
                    time.sleep(0.08)
                try:
                    _ = self._safe_call_target_proxy()
                except Exception:
                    pass
                _ = self._capture_current_image()
                pos = self.api.get_position()
                if pos is None:
                    break
                bbox = self.ctx.last_bbox
                hw = self.ctx.last_image_hw
                area_ratio = float(getattr(self.ctx, "last_area_ratio", 0.0))
                acted = False
                action_name: Optional[str] = None

                if bbox is not None and hw is not None and area_ratio > 1e-6:
                    # Zero-Tolerance Anti-Repetition：侧移解僵死 → 归入 G_center
                    if self._g_center_enable and e_action_streak >= 1 and last_e_action is not None:
                        try:
                            dy = float(random.choice([-1.5, 1.5]))
                            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                vx_body=0.0,
                                vy_body=float(dy / 1.5),
                                z_target=float(pos[2]),
                                yaw_rate=0.0,
                                duration=1.5,
                                tag="E_CDQG_DiversifyStrafe",
                                owner=self._owner,
                            )
                            self._wait_future_with_keepalive(
                                fut, timeout_sec=2.5, poll_s=0.1, control_heartbeat=False
                            )
                            acted = True
                            action_name = "diversify_strafe"
                            logger.warning(
                                "[Phase E] CDQG 动作重复(%s x%d)，本次立即强制改为侧移 dy=%.1fm。",
                                str(last_e_action),
                                int(e_action_streak),
                                dy,
                            )
                        except Exception as e:
                            logger.warning("[Phase E] CDQG 反重复侧移失败: %s", e)
                    if acted:
                        pass
                    elif self._g_scale_enable and _need_boundary_retreat(bbox, hw):
                        try:
                            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                vx_body=-1.0,
                                vy_body=0.0,
                                z_target=float(pos[2]),
                                yaw_rate=0.0,
                                duration=1.5,
                                tag="E_CDQG_Retreat",
                                owner=self._owner,
                            )
                            self._wait_future_with_keepalive(
                                fut, timeout_sec=2.5, poll_s=0.1, control_heartbeat=False
                            )
                            acted = True
                            action_name = "retreat"
                            logger.info("[Phase E] CDQG：边缘截断，后退 1.5m。")
                        except Exception as e:
                            logger.warning("[Phase E] CDQG 后退失败: %s", e)
                    else:
                        center_off = _bbox_center_offset(bbox, hw)
                        if (
                            self._g_center_enable
                            and center_off is not None
                            and abs(float(center_off[0])) > 0.20
                        ):
                            sign = 1.0 if float(center_off[0]) > 0.0 else -1.0
                            yaw_rate = sign * math.radians(15.0)
                            try:
                                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                    vx_body=0.0,
                                    vy_body=0.0,
                                    z_target=float(pos[2]),
                                    yaw_rate=float(yaw_rate),
                                    duration=1.0,
                                    tag="E_CDQG_Yaw",
                                    owner=self._owner,
                                )
                                self._wait_future_with_keepalive(
                                    fut, timeout_sec=2.0, poll_s=0.1, control_heartbeat=False
                                )
                                acted = True
                                action_name = "yaw"
                                logger.info("[Phase E] CDQG：中心偏移>20%%，偏航 15°。")
                            except Exception as e:
                                logger.warning("[Phase E] CDQG 偏航失败: %s", e)
                        elif self._g_scale_enable and area_ratio < 0.02:
                            try:
                                fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                    vx_body=1.0,
                                    vy_body=0.0,
                                    z_target=float(pos[2]),
                                    yaw_rate=0.0,
                                    duration=1.5,
                                    tag="E_CDQG_Forward",
                                    owner=self._owner,
                                )
                                self._wait_future_with_keepalive(
                                    fut, timeout_sec=2.5, poll_s=0.1, control_heartbeat=False
                                )
                                acted = True
                                action_name = "forward"
                                logger.info("[Phase E] CDQG：area<0.02，前推 1.5m。")
                            except Exception as e:
                                logger.warning("[Phase E] CDQG 前推失败: %s", e)
                        else:
                            break
                elif self._vlm_client is not None:
                    cap = self._capture_current_image()
                    if cap is None:
                        break
                    try:
                        adjd = self._vlm_client.call_vlm_for_micro_adjust(cap, ev_text)
                        adj = str(adjd.get("adjust", "pass")).lower()
                        dist_m = float(adjd.get("distance", 1.5) or 1.5)
                        dist_m = float(np.clip(dist_m, 0.5, 5.0))
                        dur = max(0.8, min(2.5, dist_m / 1.0))
                        spd = max(0.5, min(2.0, dist_m / max(0.5, dur)))
                        if adj == "pass":
                            break
                        if adj == "descend" and self._g_scale_enable:
                            self.api.descend_by(dist_m, velocity=2.0, owner=self._owner)
                            acted = True
                            action_name = "vlm_descend"
                            vlm_adjust_count += 1
                            logger.info("[Phase E] CDQG-VLM：descend %.2fm", dist_m)
                        elif adj == "move_forward" and self._g_scale_enable:
                            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                spd, 0.0, float(pos[2]), 0.0, dur, tag="E_CDQG_VLM_FWD", owner=self._owner
                            )
                            self._wait_future_with_keepalive(
                                fut, timeout_sec=dur + 1.0, poll_s=0.1, control_heartbeat=False
                            )
                            acted = True
                            action_name = "vlm_forward"
                            vlm_adjust_count += 1
                        elif adj == "move_backward" and self._g_scale_enable:
                            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                -spd, 0.0, float(pos[2]), 0.0, dur, tag="E_CDQG_VLM_BACK", owner=self._owner
                            )
                            self._wait_future_with_keepalive(
                                fut, timeout_sec=dur + 1.0, poll_s=0.1, control_heartbeat=False
                            )
                            acted = True
                            action_name = "vlm_backward"
                            vlm_adjust_count += 1
                        elif adj == "move_left" and self._g_center_enable:
                            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                0.0, -spd, float(pos[2]), 0.0, dur, tag="E_CDQG_VLM_LEFT", owner=self._owner
                            )
                            self._wait_future_with_keepalive(
                                fut, timeout_sec=dur + 1.0, poll_s=0.1, control_heartbeat=False
                            )
                            acted = True
                            action_name = "vlm_left"
                            vlm_adjust_count += 1
                        elif adj == "move_right" and self._g_center_enable:
                            fut = self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                                0.0, spd, float(pos[2]), 0.0, dur, tag="E_CDQG_VLM_RIGHT", owner=self._owner
                            )
                            self._wait_future_with_keepalive(
                                fut, timeout_sec=dur + 1.0, poll_s=0.1, control_heartbeat=False
                            )
                            acted = True
                            action_name = "vlm_right"
                            vlm_adjust_count += 1
                        else:
                            # 消融关闭对应子门时：VLM 建议了被禁用的动作 → 视为本拍无可执行微调
                            break
                    except Exception as e:
                        logger.warning("[Phase E] CDQG-VLM 失败: %s", e)
                        break
                else:
                    break

                if acted and action_name is not None:
                    if action_name == last_e_action:
                        e_action_streak += 1
                    else:
                        last_e_action = action_name
                        e_action_streak = 1
                if vlm_adjust_count >= int(max_vlm_adjusts):
                    logger.warning(
                        "[Phase E] CDQG-VLM 微调已达上限(%d/%d)，强制结束微调并进入终态拍摄。",
                        vlm_adjust_count,
                        max_vlm_adjusts,
                    )
                    break
                if not acted:
                    break
                if (time.monotonic() - framing_start) > 25.0:
                    logger.warning("[Phase E] CDQG 超过 25s，结束微调。")
                    break
        elif self._e_enable_quality_gate and not _any_e_subgate:
            logger.warning(
                "[Ablation] E 子门控 g_scale/g_center/g_clear 均为 False，跳过 CDQG 微调，直接进入终态拍摄。"
            )
        else:
            logger.warning(
                "[Ablation] e_enable_quality_gate=False：跳过 E 阶段质量门驱动微调，直接进入终态拍摄。"
            )

        # 3) 终态快照（After）并交卷
        img_after = self._capture_current_image()
        if img_after is None:
            self.state = LTEPhase.FAILED
            return
        _save_case_study(img_after, after_name)

        # 兼容保留：仍保存最终 E_vlm 输入快照
        pos_now = self.api.get_position()
        if pos_now is not None and self.ctx.target_world is not None:
            dist_now = float(
                np.linalg.norm(
                    np.asarray(self.ctx.target_world, dtype=float)
                    - np.asarray([float(pos_now[0]), float(pos_now[1]), float(pos_now[2])], dtype=float)
                )
            )
        else:
            dist_now = float("nan")
        self._save_e_vlm_input_snapshot(
            img_after,
            dist_m=dist_now,
            area_ratio=float(self.ctx.last_area_ratio),
            method=str(getattr(self.ctx, "last_geometry_method", "unknown")),
        )

        self.g_qual.reset()
        if self._run_vlm is None:
            self.state = LTEPhase.DONE
            return
        try:
            question = self._build_evidence_question()
            logger.info("[VLM Gate] 正在验证 E->DONE 切换... question=%s", question)
            # 用 After 图交卷
            vlm_ans = self._run_vlm_with_keepalive(img_after, question, timeout_sec=30.0)
            if self._is_count_task():
                cnt = self._parse_vlm_count(vlm_ans)
                self._final_vlm_answer = "" if cnt is None else str(cnt)
                if cnt is None:
                    logger.warning("[VLM Gate] E->DONE 计数任务解析失败，原始答案: %s", str(vlm_ans))
                    self.state = LTEPhase.FAILED
                    return
                logger.info("[VLM Gate] E->DONE 计数任务通过，最终数量: %s", self._final_vlm_answer)
            else:
                self._final_vlm_answer = str(vlm_ans)
                parsed = self._coerce_vlm_result(vlm_ans)
                if parsed is None:
                    parsed = self._is_vlm_yes(vlm_ans)
                    logger.warning(
                        "[VLM Gate] E->DONE JSON解析失败，启用正则兜底判定：%s -> %s",
                        self._final_vlm_answer,
                        parsed,
                    )
                if isinstance(parsed, bool):
                    self._final_vlm_answer = "yes" if parsed else "no"
                    logger.info("[VLM Gate] E->DONE 完成，布尔答案: %s (raw=%s)", self._final_vlm_answer, str(vlm_ans))
                else:
                    logger.warning("[VLM Gate] E->DONE 结果不可解析，原始答案: %s", self._final_vlm_answer)
                    self.state = LTEPhase.FAILED
                    return
        except Exception as e:
            logger.error(f"LTE E VLM failed: {e}")
            self.state = LTEPhase.FAILED
            return

        self.state = LTEPhase.DONE

    def update_detection_feedback(
        self,
        bbox_xyxy: Optional[Tuple[float, float, float, float]],
        conf: float,
        image_hw: Tuple[int, int],
        method: str = "unknown",
        dist_m: float = float("nan"),
    ) -> None:
        """由外部检测线程/模块每帧调用，供 g_TE 使用 area_ratio。"""
        self.ctx.last_detection_conf = float(conf)
        self.ctx.last_bbox = bbox_xyxy
        self.ctx.last_image_hw = image_hw
        self.ctx.last_geometry_method = str(method or "unknown")
        if bbox_xyxy is None:
            self.ctx.last_area_ratio = 0.0
            return
        x1, y1, x2, y2 = bbox_xyxy
        h, w = image_hw
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        self.ctx.last_area_ratio = area / float(max(1, w * h))

    def step_once(self) -> None:
        """单步推进（便于与仿真步进或外部时钟对齐）。"""
        self._takeover_triggered_this_tick = False
        if not hasattr(self, "_phase_start_mono"):
            self._phase_start_mono = time.monotonic()
        now = time.monotonic()
        phase_elapsed = now - self._phase_start_mono

        # L阶段 Watchdog：漫游超时触发 360° 大扫视
        if self.state == LTEPhase.PHASE_L_SEARCH and phase_elapsed > self._l_watchdog_sec:
            # 末级兜底：仅在常规顺序管线已跑完且持续无发现后才允许介入
            armed = (
                self._l_pipeline_exhausted_since is not None
                and (time.monotonic() - float(self._l_pipeline_exhausted_since))
                >= float(self._l_watchdog_arm_after_pipeline_sec)
            )
            if armed:
                logger.warning(
                    "[Watchdog] L阶段末级兜底触发：顺序管线后仍无发现，执行强制脱困。"
                )
                self._force_macro_escape_move(reason="L_Watchdog_FinalFallback")
                self._phase_start_mono = time.monotonic()
                self._l_pipeline_exhausted_since = None
                self._l_translation_stage = 0
                return
            self._l_watchdog_log_counter += 1
            if self._l_watchdog_log_counter % 30 == 0:
                logger.info(
                    "[Watchdog] L阶段超时但未满足末级兜底条件，放行常规顺序流水线。"
                )

        # T 阶段 Watchdog：追击超时强制结算
        if self.state == LTEPhase.PHASE_T_SERVO and phase_elapsed > self._t_watchdog_sec:
            logger.warning(
                "[Watchdog] T 阶段超时(%.0fs)！强制进入 E 阶段拍照结算！",
                self._t_watchdog_sec,
            )
            self.state = LTEPhase.PHASE_E_INSPECT
            self._phase_start_mono = time.monotonic()
            return
        # Proxy 阶段 Watchdog：独立时长，避免扫视/重定位中途被过早抢断
        if self.state == LTEPhase.PHASE_PROXY_APPROACH and phase_elapsed > self._proxy_watchdog_sec:
            logger.warning(
                "[Watchdog] Proxy 阶段超时(%.0fs)！强制进入 E 阶段拍照结算！",
                self._proxy_watchdog_sec,
            )
            self.state = LTEPhase.PHASE_E_INSPECT
            self._phase_start_mono = time.monotonic()
            return

        prev_state = self.state
        if self.state == LTEPhase.PHASE_L_SEARCH:
            self._execute_phase_L()
        elif self.state == LTEPhase.PHASE_PROXY_APPROACH:
            self._execute_proxy_approach()
        elif self.state == LTEPhase.PHASE_T_SERVO:
            self._execute_phase_T()
        elif self.state == LTEPhase.PHASE_E_INSPECT:
            self._execute_phase_E()
        if self.state != prev_state:
            if self.state == LTEPhase.PHASE_E_INSPECT:
                self._reset_e_refine_cache()
            if self.state == LTEPhase.PHASE_PROXY_APPROACH:
                self._proxy_relation_initial_lateral_done = False
                self._proxy_rotation_no_yield_count = 0
                self._ema_vlm_target_world = None
                self.stagnation_counter = 0
                self._stagnation_prev_bbox = None
                self._stagnation_prev_area_ratio = 0.0
                self._info_gain_no_gain_streak = 0
                self._proxy_translation_stage = 0
            if self.state == LTEPhase.PHASE_T_SERVO:
                self._t_force_downward_mode = False
                self._t_front_lost_since = None
                self._t_spiral_step = 0
                self._t_last_locked_bbox = None
                self._visual_lock_engaged = False
                self._visual_lock_target_world = None
                self._t_enter_mono = time.monotonic()
                self._t_ready_stable_streak = 0
                self._t_last_perception_mono = 0.0
                self._t_null_target_since = None
                self._t_micro_escape_step = 0
                self._t_micro_last_mono = 0.0
                self._t_no_bbox_since = None
                self._t_last_vlm_early_gate_mono = 0.0
                self._t_last_head_sweep_mono = 0.0
                self._t_head_sweep_dir = 1.0
                self._t_horizon_yaw_accum_deg = 0.0
                self._t_last_yaw_sample_deg = None
                self._t_downward_rgb_scan_attempted = False
                self.found_via_downward = False
                self._t_start_z = None
                self._t_area_stag_max = 0.0
                self._t_area_stag_last_improve_mono = 0.0
                self._proxy_rotation_no_yield_count = 0
                self._watchdog_rotation_no_yield_count = 0
                self._ema_vlm_target_world = None
                self.stagnation_counter = 0
                self._stagnation_prev_bbox = None
                self._stagnation_prev_area_ratio = 0.0
            if self.state == LTEPhase.PHASE_L_SEARCH:
                self._l_phase_start_time = time.time()
                self._l_quick_glance_count = 0
                self._l_last_quick_glance_mono = 0.0
                self._l_high_alt_multiview_done = False
                self._proxy_rotation_no_yield_count = 0
                self._watchdog_rotation_no_yield_count = 0
                self._proxy_relation_initial_lateral_done = False
                self._ema_vlm_target_world = None
                self.stagnation_counter = 0
                self._stagnation_prev_bbox = None
                self._stagnation_prev_area_ratio = 0.0
                self._info_gain_best_conf = 0.0
                self._info_gain_prev_area = 0.0
                self._info_gain_no_gain_streak = 0
                self._l_translation_stage = 0
                self._l_anchor_prev_center = None
                self._l_pipeline_exhausted_since = None
                self._l_watchdog_log_counter = 0
                self._t_start_z = None
                self._t_area_stag_max = 0.0
                self._t_area_stag_last_improve_mono = 0.0
            self._phase_start_mono = time.monotonic()

    def _lte_keepalive_tick(self, control_heartbeat: bool = True) -> None:
        """持有租约时调用；可选仅续租，避免覆盖正在执行的机动指令。"""
        # [租约自愈补丁] 发送心跳前，若租约失效则尝试即时重新获取
        if not check_lease(self._owner):
            acquire_lease(self._owner, ttl=self._lease_ttl)
        if not control_heartbeat:
            return
        logger.debug(f"[LTE] 发送防超时心跳 (Owner: {self._owner})...")
        try:
            self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.2, owner=self._owner)
            return
        except Exception:
            pass
        try:
            fut = self.api.hover(owner=self._owner)
            if fut is not None:
                safe_wait_future(fut, timeout_sec=2.0)
        except Exception:
            pass

    def _lte_pulse_keepalive_if_due(self, control_heartbeat: bool = True) -> None:
        """距上次心跳 ≥0.5s 则补发；可选仅续租不发零速控制。"""
        interval = float(getattr(self, "_lte_keepalive_interval_s", 0.5))
        now = time.monotonic()
        max_burst = 10
        n = 0
        while n < max_burst and (now - self._lte_last_keepalive_mono) >= interval:
            self._lte_keepalive_tick(control_heartbeat=control_heartbeat)
            self._lte_last_keepalive_mono += interval
            n += 1

    def run(self, max_steps: int = 5000, sleep_s: float = 0.05) -> bool:
        """
        主循环：租约包裹每步调度。

        Returns:
            True 若正常 DONE
        """
        self._lte_last_keepalive_mono = time.monotonic()
        self._reset_e_refine_cache()
        run_start_mono = time.monotonic()
        # 每次 run 起点强制重置相位时钟与相位状态，避免 watchdog 误触发
        self._phase_start_mono = time.monotonic()
        self.state = LTEPhase.PHASE_L_SEARCH
        self._l_phase_start_time = time.time()
        pos0 = self.api.get_position()
        if pos0 is not None and len(pos0) >= 3:
            self._last_pos_for_stuck = np.asarray([float(pos0[0]), float(pos0[1]), float(pos0[2])], dtype=float)
        self._consecutive_collisions = 0
        self._time_last_pos_recorded = time.time()
        self._t_last_perception_mono = 0.0
        self._t_null_target_since = None
        self._t_micro_escape_step = 0
        self._t_micro_last_mono = 0.0
        self._t_no_bbox_since = None
        self._t_last_vlm_early_gate_mono = 0.0
        self._t_last_head_sweep_mono = 0.0
        self._t_head_sweep_dir = 1.0
        self._l_quick_glance_count = 0
        self._l_last_quick_glance_mono = 0.0
        self._l_high_alt_multiview_done = False
        self._proxy_rotation_no_yield_count = 0
        self._watchdog_rotation_no_yield_count = 0
        self._proxy_relation_initial_lateral_done = False
        self._last_reposition_used_vlm_vector = False
        self._ema_vlm_target_world = None
        self.stagnation_counter = 0
        self._stagnation_prev_bbox = None
        self._stagnation_prev_area_ratio = 0.0
        self._stagnation_last_takeover_mono = 0.0
        self._takeover_tiny_motion_streak = 0
        self._info_gain_best_conf = 0.0
        self._info_gain_prev_area = 0.0
        self._info_gain_no_gain_streak = 0
        self._l_translation_stage = 0
        self._proxy_translation_stage = 0
        self._l_anchor_prev_center = None
        self._l_pipeline_exhausted_since = None
        self._l_watchdog_log_counter = 0
        self._t_start_z = None
        self._t_area_stag_max = 0.0
        self._t_area_stag_last_improve_mono = 0.0
        steps = 0
        while self.state not in (LTEPhase.DONE, LTEPhase.FAILED) and steps < max_steps:
            ed = getattr(self, "_external_deadline_wall", None)
            if ed is not None and time.time() >= float(ed):
                self._diag_deadline_hit = True
                self._diag_fail_hint = f"external_deadline@{self.state.name}"
                logger.warning(
                    "[LTE] 触达外部 soft deadline，停止于 %s（保留诊断，避免硬杀丢位姿）",
                    self.state.name,
                )
                self.state = LTEPhase.FAILED
                break
            if not acquire_lease(self._owner, ttl=self._lease_ttl):
                time.sleep(sleep_s)
                continue
            try:
                self._lte_pulse_keepalive_if_due()
                if self._check_collision_armor(run_start_mono):
                    self._diag_fail_hint = self._diag_fail_hint or "collision_armor"
                    self.state = LTEPhase.FAILED
                    break
                self.step_once()
                self._lte_pulse_keepalive_if_due()
            finally:
                release_lease(self._owner)
            steps += 1
            time.sleep(sleep_s)

        # 正常每轮 finally 已 release；此处仅兜底异常路径，并打 INFO 便于对照文件日志
        cur = get_current_lease_owner()
        if cur == self._owner:
            release_lease(self._owner)
            logger.info("[LTE] run 结束：兜底释放控制租约 owner=%s", self._owner)
        elif cur is not None:
            logger.info(
                "[LTE] run 结束：当前租约持有者为 %s（非本状态机），未代为释放",
                cur,
            )

        return self.state == LTEPhase.DONE

    def get_run_diagnostics(self) -> Dict[str, Any]:
        """批量评测失败归因用（不参与控制）。"""
        st = self.state
        hint = str(getattr(self, "_diag_fail_hint", "") or "")
        phase_name = st.name if st is not None else None
        # soft deadline 会把 state 置 FAILED；真实停机相位记在 fail_hint: external_deadline@PHASE_X
        if "external_deadline@" in hint:
            phase_name = hint.split("external_deadline@", 1)[-1] or phase_name
        return {
            "lte_phase": phase_name,
            "lte_done": st == LTEPhase.DONE,
            "lte_failed": st == LTEPhase.FAILED,
            "vli_calls": int(getattr(self, "_diag_vli_calls", 0)),
            "sg_adjusts": int(getattr(self, "_diag_sg_adjusts", 0)),
            "fail_hint": hint,
            "deadline_hit": bool(getattr(self, "_diag_deadline_hit", False)),
            "anchor_set": self.ctx.anchor_world is not None,
            "target_set": self.ctx.target_world is not None,
            "fallback_triggered": bool(getattr(self.ctx, "is_fallback_triggered", False)),
        }
