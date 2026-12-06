"""
批量评测脚本（论文实验态）

目标：
1) 每条任务增量写盘（CSV + flush + fsync）
2) 强力环境重置（物理冷冻 simSetKinematics + reset → 水平瞬移 → takeoffAsync/hoverAsync）
3) 单任务沙盒执行（子进程 + try/except + 硬超时）
4) 论文级指标输出（Overall SR, 分桶 SR, 成功样本耗时 Mean/P50/P90）

示例：
  python experiments/run_actuav.py --dataset dataset --config config/mission_config.example.json
  （目录下若有 episodes_vcr_ready.jsonl 会优先加载；全量 184 条应用目录或直指该 jsonl）
  python experiments/run_actuav.py --dataset dataset/episodes_vcr_ready.jsonl --config config/mission_config.example.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
import airsim

from modules.llm.vlm_client import VLMClient
from modules.llm.eval_judge_prompts import (
    build_online_oracle_judge_prompt,
    parse_online_verdict,
)

from modules.control.control_lease import acquire_lease, release_lease
from modules.llm.natural_language_runner import NaturalLanguageRunner
from experiments.preprocess_dataset import GLOBAL_OFFSET, apply_start_pose_vertical_lift
from experiments.eval_slice import add_eval_slice_args, apply_eval_slice, describe_eval_slice
from utils.logger import get_logger

logger = get_logger()
# 把底层租约、心跳这些烦人的刷屏日志调高阈值，只看核心逻辑日志
logging.getLogger("modules.control.control_lease").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

RESULT_FIELDS: Sequence[str] = (
    "task_id",
    "difficulty_bucket",
    "is_success",
    "execution_time",
    "stop_reason",
    "error_message",
)

_POSE_RE = re.compile(
    r"X\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*,\s*Y\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*,\s*Z\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.I,
)


def _safe_str(x: Any) -> str:
    return str(x or "").strip()


_UE_COMM_FAIL_NEEDLES = (
    "runner.api is none",
    "econnrefused",
    "connection refused",
    "retry connection over the limit",
    "transporterror",
    "unable to connect",
    "无法连接",
    "confirmconnection",
    "airsim.*not connected",
    "rpc error",
)


def _is_ue_comm_failure(
    error_message: Any = None,
    stop_reason: Any = None,
    *,
    result: Optional[Dict[str, Any]] = None,
) -> bool:
    """UE/AirSim 通信失败（假跑完的主因：连不上仍写 records）。"""
    parts: List[str] = []
    if result:
        parts.append(_safe_str(result.get("error_message")))
        parts.append(_safe_str(result.get("stop_reason")))
        parts.append(_safe_str(result.get("failure_mode")))
    parts.append(_safe_str(error_message))
    parts.append(_safe_str(stop_reason))
    blob = " ".join(parts).lower()
    if not blob.strip():
        return False
    for needle in _UE_COMM_FAIL_NEEDLES:
        if re.search(needle, blob):
            return True
    return False


def _infer_task_id(item: Dict[str, Any], idx: int) -> str:
    for key in ("task_id", "sample_id", "id"):
        v = _safe_str(item.get(key))
        if v:
            return v
    return f"task_{idx:05d}"


def _infer_bucket(item: Dict[str, Any]) -> str:
    bucket = _safe_str(item.get("bucket"))
    if bucket:
        return bucket
    diff = item.get("difficulty")
    if isinstance(diff, dict):
        v = diff.get("V", "X")
        c = diff.get("C", "X")
        r = diff.get("R", "X")
        return f"V{v}_C{c}_R{r}"
    return "UNKNOWN"


def _infer_command(item: Dict[str, Any]) -> str:
    cmd = _safe_str(item.get("nl_command"))
    if cmd:
        return cmd
    task_layer = item.get("task_layer")
    if isinstance(task_layer, dict):
        return _safe_str(task_layer.get("nl_command"))
    return ""


def _infer_start_pose_ned(item: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    route_layer = item.get("route_layer")
    if isinstance(route_layer, dict):
        sp_ned = route_layer.get("start_pose_ned")
        if isinstance(sp_ned, (list, tuple)) and len(sp_ned) >= 3:
            try:
                return (float(sp_ned[0]), float(sp_ned[1]), float(sp_ned[2]))
            except Exception:
                pass
    sp_ned_top = item.get("start_pose_ned")
    if isinstance(sp_ned_top, (list, tuple)) and len(sp_ned_top) >= 3:
        try:
            return (float(sp_ned_top[0]), float(sp_ned_top[1]), float(sp_ned_top[2]))
        except Exception:
            pass
    return None


def _infer_start_pose(item: Dict[str, Any]) -> Optional[str]:
    route_layer = item.get("route_layer")
    if isinstance(route_layer, dict):
        sp = _safe_str(route_layer.get("start_pose"))
        if sp:
            return sp
    return _safe_str(item.get("start_pose")) or None


def _infer_gt_pose_ned(item: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """与基线一致：优先 route_layer；兼容顶层 gt_pose_ned / gt_pose（避免子集裁剪丢 route_layer 时误跳过门控）。"""
    route_layer = item.get("route_layer")
    if isinstance(route_layer, dict):
        g = route_layer.get("gt_pose_ned")
        if isinstance(g, (list, tuple)) and len(g) >= 3:
            try:
                return (float(g[0]), float(g[1]), float(g[2]))
            except Exception:
                pass
        gt_str = _safe_str(route_layer.get("gt_pose"))
        if gt_str:
            try:
                return _parse_ue_pose_string(gt_str, scale=0.01)
            except Exception:
                pass
    g_top = item.get("gt_pose_ned")
    if isinstance(g_top, (list, tuple)) and len(g_top) >= 3:
        try:
            return (float(g_top[0]), float(g_top[1]), float(g_top[2]))
        except Exception:
            pass
    gt_top = _safe_str(item.get("gt_pose"))
    if gt_top:
        try:
            return _parse_ue_pose_string(gt_top, scale=0.01)
        except Exception:
            pass
    return None


def _ned_distance_m(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return float(math.sqrt(dx * dx + dy * dy + dz * dz))


def _parse_ue_pose_string(pose_str: str, scale: float = 0.01) -> Tuple[float, float, float]:
    m = _POSE_RE.search(str(pose_str).replace("（", "(").replace("）", ")"))
    if not m:
        raise ValueError(f"无法解析 start_pose: {pose_str!r}")
    x_raw, y_raw, z_raw = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    # Convert dataset UE coordinates (cm) to AirSim NED (m) with GLOBAL_OFFSET.
    ned_x = round(x_raw * scale + float(GLOBAL_OFFSET.get("tx", 0.0)), 3)
    ned_y = round(y_raw * scale + float(GLOBAL_OFFSET.get("ty", 0.0)), 3)
    ned_z = round(-z_raw * scale + float(GLOBAL_OFFSET.get("tz", 0.0)), 3)
    return (float(ned_x), float(ned_y), float(ned_z))


def _calculate_dynamic_timeout(bucket: str, base_timeout: float = 180.0) -> float:
    """
    根据难度分桶动态计算硬超时时间。
    规则：基础 180s。V1(盲区)+30s, C1(显微/细粒度)+60s, R1(复杂关系)+30s。
    """
    timeout = base_timeout
    bucket_upper = str(bucket or "").upper()
    if "V1" in bucket_upper:
        timeout += 30.0
    if "C1" in bucket_upper:
        timeout += 60.0
    if "R1" in bucket_upper:
        timeout += 30.0
    return timeout


def _load_single_file(dataset_path: Path) -> List[Dict[str, Any]]:
    suffix = dataset_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        raise ValueError("JSON 数据集必须是对象数组")
    if suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        return rows
    if suffix == ".csv":
        rows = pd.read_csv(dataset_path).to_dict(orient="records")
        return [x for x in rows if isinstance(x, dict)]
    raise ValueError(f"不支持的数据集格式: {dataset_path.suffix}")


def _read_vlm_midflight_rescue_from_config(config_path: Path) -> bool:
    """与 NaturalLanguageRunner 一致：lte_ablation.vlm_midflight_rescue，默认 True。"""
    try:
        obj = json.loads(config_path.read_text(encoding="utf-8"))
        ab = obj.get("lte_ablation") or {}
        return bool(ab.get("vlm_midflight_rescue", True))
    except Exception:
        return True


def _load_dataset(dataset_path: Path) -> List[Dict[str, Any]]:
    """对齐基线读取策略：支持目录，优先 episodes_vcr_ready.jsonl，否则合并 1~8.json。"""
    if dataset_path.is_dir():
        ready_file = dataset_path / "episodes_vcr_ready.jsonl"
        if ready_file.exists():
            logger.info("自动检测到聚合文件，优先加载: %s", str(ready_file))
            return _load_single_file(ready_file)

        merged_data: List[Dict[str, Any]] = []
        for i in range(1, 9):
            f = dataset_path / f"{i}.json"
            if f.exists():
                merged_data.extend(_load_single_file(f))
        if merged_data:
            logger.info("已自动合并目录下 1~8.json，共 %d 条数据", len(merged_data))
            return merged_data
        raise ValueError(f"目录 {dataset_path} 下未找到 episodes_vcr_ready.jsonl 或 1~8.json")

    # 单文件模式
    return _load_single_file(dataset_path)


def _write_row_incremental(writer: csv.DictWriter, fp, row: Dict[str, Any]) -> None:
    writer.writerow(row)
    fp.flush()
    os.fsync(fp.fileno())


def _pick_latest_evidence_after(start_ts: float, debug_dir: Path) -> Optional[Path]:
    """
    选择任务开始后生成的最新证据图（优先 Final_Evidence，其次 CaseStudy After）。
    """
    if not debug_dir.exists():
        return None
    candidates: List[Path] = []
    for p in debug_dir.glob("*.jpg"):
        name = p.name
        if ("Final_Evidence" in name) or ("CaseStudy_" in name and "_After_" in name):
            try:
                if p.stat().st_mtime >= float(start_ts) - 0.5:
                    candidates.append(p)
            except Exception:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]


def _try_client_reset_with_timeout(api, timeout_s: float = 2.5) -> bool:
    """
    AirSim reset 在部分环境会阻塞在 msgpackrpc ioloop。
    这里把 reset 放到守护线程，超时即放弃，避免任务切换阶段“假死”。
    """
    if not hasattr(api, "client") or api.client is None:
        return False

    done = threading.Event()
    ok_holder = {"ok": False, "err": None}

    def _do_reset() -> None:
        try:
            api.client.reset()
            ok_holder["ok"] = True
        except Exception as e:
            ok_holder["err"] = e
        finally:
            done.set()

    th = threading.Thread(target=_do_reset, daemon=True)
    th.start()
    finished = done.wait(timeout=float(timeout_s))
    if not finished:
        logger.warning("reset() 超时(>%.1fs)，跳过 reset 继续执行。", float(timeout_s))
        return False
    if ok_holder["ok"]:
        return True
    if ok_holder["err"] is not None:
        logger.warning("reset() 异常，继续执行 API 级重置: %s", ok_holder["err"])
    return False


def _kinematics_frozen_zero() -> airsim.KinematicsState:
    zv = airsim.Vector3r(0.0, 0.0, 0.0)
    ks = airsim.KinematicsState()
    ks.linear_velocity = zv
    ks.angular_velocity = zv
    ks.linear_acceleration = zv
    ks.angular_acceleration = zv
    return ks


def _safe_sim_set_kinematics(client: Any, ks: airsim.KinematicsState) -> bool:
    """
    兼容 AirSim Python 包差异：
    - simSetKinematics(state, ignore_collision)
    - simSetKinematics(state)
    禁止抛 TypeError，否则会跳过同 try 块内后续的 reset()，造成跨任务位姿污染。
    """
    fn = getattr(client, "simSetKinematics", None)
    if not callable(fn):
        return False
    try:
        fn(ks, True)
        return True
    except TypeError:
        try:
            fn(ks)
            return True
        except Exception:
            return False
    except Exception:
        return False


def _ned_from_multimotor_state(client: Any) -> Optional[Tuple[float, float, float]]:
    """
    直接 RPC 读位姿，绕过 AirSimAPI 的缓存与 update_state_cache 节流。
    批量任务切换后若仍用 get_position()，极易读到上一局缓存，误报「瞬移失败」。
    """
    if client is None:
        return None
    try:
        st = client.getMultirotorState()
        if st is None:
            return None
        p = st.kinematics_estimated.position
        return (float(p.x_val), float(p.y_val), float(p.z_val))
    except Exception:
        return None


def _ned_position_robust(api: Any) -> Optional[Tuple[float, float, float]]:
    """与碰撞检测一致：优先 _safe_rpc_state(client_state)，再退回 client.getMultirotorState。"""
    if api is not None:
        try:
            safe = getattr(api, "_safe_rpc_state", None)
            if callable(safe):
                st = safe()
                if st is not None:
                    p = st.kinematics_estimated.position
                    return (float(p.x_val), float(p.y_val), float(p.z_val))
        except Exception:
            pass
    return _ned_from_multimotor_state(getattr(api, "client", None) if api is not None else None)


def _wait_until_near_ned(
    api: Any,
    target: Tuple[float, float, float],
    *,
    timeout_s: float = 6.5,
    tol_m: float = 2.5,
) -> bool:
    t0 = time.time()
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    while time.time() - t0 < float(timeout_s):
        pos = _ned_position_robust(api)
        if pos is None:
            pos = api.get_position()
        if pos is not None and len(pos) >= 3:
            d = math.sqrt(
                (float(pos[0]) - tx) ** 2
                + (float(pos[1]) - ty) ** 2
                + (float(pos[2]) - tz) ** 2
            )
            if d <= float(tol_m):
                return True
        time.sleep(0.12)
    return False


def _sync_api_state_cache_from_client(api: Any, client: Any) -> None:
    """瞬移验收通过后刷新 api 位姿缓存（与 Coverage 基线一致优先走 _safe_rpc_state / client_state）。"""
    if api is None:
        return
    try:
        safe_rpc = getattr(api, "_safe_rpc_state", None)
        if callable(safe_rpc):
            st = safe_rpc()
            if st is not None:
                setattr(api, "_state_cache", st)
                setattr(api, "_state_cache_ts", time.time())
                return
    except Exception:
        pass
    if client is None:
        return
    try:
        st = client.getMultirotorState()
        if st is None:
            return
        setattr(api, "_state_cache", st)
        setattr(api, "_state_cache_ts", time.time())
    except Exception:
        pass


def _setup_drone_for_new_task(
    api,
    owner: str,
    start_pose_str: Optional[str],
    settle_s: float,
    start_ned: Optional[Tuple[float, float, float]] = None,
) -> None:
    """
    任务切换前物理冷冻：下电 → 速度/角速度清零 → reset → 再瞬移（水平姿态）→ 二次清零 → takeoff/hover。
    避免依赖 land()；翻机时仍可强行抹平运动状态。
    """
    logger.info("🛠️ 正在执行任务切换前的物理冷冻（下电→清零速度→reset→静置→瞬移）…")
    client = getattr(api, "client", None)

    if client is not None:
        try:
            client.enableApiControl(True)
            client.armDisarm(False)
            logger.info("冷冻① 已 enableApiControl(True)、armDisarm(False)（下电）。")
            kin_ok = _safe_sim_set_kinematics(client, _kinematics_frozen_zero())
            if kin_ok:
                logger.info("冷冻② simSetKinematics：已将线/角速度、加速度清零。")
            else:
                logger.warning(
                    "冷冻② simSetKinematics 失败或本机 AirSim 无此 API（已跳过，依赖后续瞬移）。"
                )
            time.sleep(0.5)
            reset_ok = _try_client_reset_with_timeout(api, timeout_s=2.5)
            if reset_ok:
                logger.info("冷冻③ client.reset()：已完成。")
            else:
                logger.info(
                    "冷冻③ client.reset()：未成功执行（超时/异常/跳过），将主要依赖瞬移与 takeoff/hover 对齐起点。"
                )
        except Exception as e:
            logger.warning("物理冷冻阶段异常 (可忽略): %s", e)
    else:
        logger.warning("冷冻：api.client 为空，跳过下电/kinematics/reset，仅尝试后续顶层控制。")

    logger.info("冷冻④ 静置 1.0s，等待仿真侧收敛…")
    time.sleep(1.0)
    logger.info("冷冻⑤ 物理冷冻段结束，进入赋权、起点瞬移与起飞。")

    # 强行对底层 client 赋权，再调顶层封装（减轻 wrapper/缓存与 UE 控制句柄不同步）
    if client is not None:
        try:
            client.enableApiControl(True)
        except Exception as e:
            logger.warning("底层 client.enableApiControl 赋权失败: %s", e)

    try:
        api.enable_api_control(True)
    except Exception as e:
        logger.warning("顶层 api.enable_api_control 失败: %s", e)

    pose_ned = start_ned
    start_from_ue_string = False
    if pose_ned is None and start_pose_str:
        try:
            pose_ned = _parse_ue_pose_string(start_pose_str, scale=0.01)
            start_from_ue_string = True
        except Exception as e:
            logger.warning("start_pose 解析失败: %s", e)
    if pose_ned is not None and start_from_ue_string:
        lifted = apply_start_pose_vertical_lift(pose_ned)
        pose_ned = (lifted[0], lifted[1], lifted[2])

    if pose_ned is not None and client is None:
        logger.warning(
            "【任务切换】已解析起点 NED，但 api.client 为空，无法 simSetVehiclePose；将从不确定位姿继续起飞。"
        )

    if pose_ned is not None and client is not None:
        x, y, z = float(pose_ned[0]), float(pose_ned[1]), float(pose_ned[2])
        # Place the vehicle with the dataset NED pose and verify against that pose.
        # 贴地场景回退：raw simSetVehiclePose 用 z-0.2，验收目标与放置点一致。
        spawn_z = z - 0.2
        lease_acquired = acquire_lease(owner, ttl=30.0)
        if not lease_acquired:
            logger.warning(
                "【任务切换】瞬移阶段未拿到租约 owner=%s；将跳过 sim_set_vehicle_pose_ned，仅用 simSetVehiclePose 尝试复位。",
                owner,
            )
        try:
            primary_via_api = False
            if lease_acquired:
                try:
                    sn = getattr(api, "sim_set_vehicle_pose_ned", None)
                    if callable(sn):
                        primary_via_api = bool(sn(x, y, z, yaw_deg=0.0, owner=owner))
                except Exception as ex:
                    logger.warning("sim_set_vehicle_pose_ned 主路径异常: %s", ex)
                    primary_via_api = False

            if not primary_via_api:
                if lease_acquired:
                    logger.warning(
                        "主路径 sim_set_vehicle_pose_ned 未成功，回退 simSetVehiclePose(Z-0.2)（与旧批量脚本兼容）…"
                    )
                else:
                    logger.info(
                        "无租约无法 sim_set_vehicle_pose_ned，使用 simSetVehiclePose(Z-0.2) 复位起点。"
                    )
                try:
                    orient = airsim.to_quaternion(0.0, 0.0, 0.0)
                except Exception:
                    orient = airsim.Quaternionr(1.0, 0.0, 0.0, 0.0)
                pose = airsim.Pose(
                    position_val=airsim.Vector3r(x, y, spawn_z),
                    orientation_val=orient,
                )
                client.simSetVehiclePose(pose, True)

            try:
                client.enableApiControl(True)
            except Exception as e:
                logger.warning("瞬移后 enableApiControl: %s", e)
            # 瞬移后禁止再调 simSetKinematics(_kinematics_frozen_zero())：
            # 空的 KinematicsState 里 position 未赋值，AirSim 会当作 (0,0,0) 应用，机体被拽回原点，
            # 表现为「sim_set_vehicle_pose_ned 成功但验收永远失败」、NLRunner 读到 (0,0,*)。

            tgt: Tuple[float, float, float] = (x, y, z) if primary_via_api else (x, y, spawn_z)
            logger.info(
                "已发送 start_pose 瞬移: 目标 NED=(%.2f, %.2f, %.2f)%s，开始位置验收…",
                x,
                y,
                z,
                "（经 sim_set_vehicle_pose_ned）" if primary_via_api else f"（回退放置Z={spawn_z:.2f}）",
            )
            time.sleep(0.3)
            if _wait_until_near_ned(api, tgt, timeout_s=6.5, tol_m=2.5):
                logger.info("start_pose 位置验收通过。")
                _sync_api_state_cache_from_client(api, client)
            elif primary_via_api:
                logger.warning(
                    "主路径验收未过，尝试 simSetVehiclePose(Z-0.2)+二次验收（Coverage 无此步，批量更稳）…"
                )
                try:
                    orient = airsim.to_quaternion(0.0, 0.0, 0.0)
                except Exception:
                    orient = airsim.Quaternionr(1.0, 0.0, 0.0, 0.0)
                pose_fb = airsim.Pose(
                    position_val=airsim.Vector3r(x, y, spawn_z),
                    orientation_val=orient,
                )
                client.simSetVehiclePose(pose_fb, True)
                time.sleep(0.25)
                tgt_fb = (x, y, spawn_z)
                if _wait_until_near_ned(api, tgt_fb, timeout_s=5.0, tol_m=2.5):
                    logger.info("二次瞬移验收通过。")
                    _sync_api_state_cache_from_client(api, client)
                else:
                    lp = _ned_position_robust(api)
                    logger.error(
                        "【任务切换】二次瞬移后仍未到位 (期望 NED≈%.2f,%.2f,%.2f；若用回退则 Z=%.2f)。"
                        " 当前读数=%s",
                        x,
                        y,
                        z,
                        spawn_z,
                        lp,
                    )
            else:
                lp = _ned_position_robust(api)
                logger.error(
                    "【任务切换】回退瞬移后仍未到位 (期望 NED≈%.2f,%.2f,%.2f)。 当前读数=%s",
                    x,
                    y,
                    spawn_z,
                    lp,
                )
        except Exception as e:
            logger.warning("瞬移流程异常: %s", e)
        finally:
            if lease_acquired:
                release_lease(owner)

    logger.info("✨ 物理状态已归零，正在平稳起飞...")
    time.sleep(1.5)

    if client is not None:
        try:
            client.armDisarm(True)
        except Exception as e:
            logger.warning("armDisarm(True) 失败: %s", e)

        lease_takeoff = acquire_lease(owner, ttl=30.0)
        if not lease_takeoff:
            logger.warning(
                "【任务切换】起飞阶段未拿到租约 owner=%s，仍尝试 takeoffAsync/hoverAsync（AirSim 原生）。",
                owner,
            )
        try:
            try:
                client.takeoffAsync().join()
            except Exception as e:
                logger.warning("takeoffAsync 失败: %s", e)
            try:
                client.hoverAsync().join()
            except Exception as e:
                logger.warning("hoverAsync 失败: %s", e)
        finally:
            if lease_takeoff:
                release_lease(owner)

    time.sleep(max(0.5, float(settle_s)))


def _classify_stop_reason(ok: bool, err: Optional[str]) -> str:
    if ok:
        return "complete"
    if not err:
        return "failed"
    e = err.lower()
    if "timeout" in e:
        return "timeout"
    if "collid" in e:
        return "collision"
    if "crash" in e or "rpc" in e or "connection" in e:
        return "crash"
    return "error"


def _classify_failure_mode(
    *,
    collided: bool,
    is_reach: bool,
    is_complete: bool,
    has_evidence: bool,
    oracle_text: str,
    dist_gt: Optional[float],
    deadline_hit: bool,
    diag: Optional[Dict[str, Any]],
) -> str:
    """
    论文失败归因粗标签（诊断用，不改导航）：
      success | collision | oracle_reject | e_incomplete |
      macro_route | target_loss | sg_timeout | ambiguous
    """
    if is_complete:
        return "success"
    if collided:
        return "collision"
    oracle = str(oracle_text or "")
    if is_reach and has_evidence and oracle and "ORACLE_SKIP" not in oracle:
        if "VERDICT: YES" in oracle:
            return "success"
        return "oracle_reject"
    if is_reach and (not has_evidence or "ORACLE_SKIP" in oracle):
        return "e_incomplete"

    phase = str((diag or {}).get("lte_phase") or "")
    vli = int((diag or {}).get("vli_calls") or 0)
    sg = int((diag or {}).get("sg_adjusts") or 0)
    hint = str((diag or {}).get("fail_hint") or "")
    anchor = bool((diag or {}).get("anchor_set"))

    if "PHASE_E" in phase or sg > 0 or "PHASE_E" in hint:
        return "sg_timeout"
    if "PHASE_T" in phase or (vli > 0 and dist_gt is not None and dist_gt <= 50.0):
        return "target_loss"
    if (
        "PHASE_L" in phase
        or "PROXY" in phase
        or "PHASE_P" in phase
        or (not anchor and (dist_gt is None or dist_gt > 40.0))
        or (dist_gt is not None and dist_gt > 50.0)
    ):
        return "macro_route"
    if deadline_hit or dist_gt is None:
        return "ambiguous"
    if dist_gt <= 30.0:
        return "sg_timeout"
    if dist_gt <= 50.0 and vli > 0:
        return "target_loss"
    return "macro_route"


def _collision_info_timestamp(info: Any) -> int:
    """从 CollisionInfo 取单调时间戳；兼容字段名与类型，避免 int() 抛错拖垮 worker。"""
    if info is None:
        return 0
    for attr in ("time_stamp", "timestamp", "time_stamp_ns"):
        v = getattr(info, attr, None)
        if v is None:
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    return 0


def _get_collision_info_robust(api) -> Tuple[bool, int]:
    """
    返回 (has_collided, time_stamp)。
    利用时间戳判断任务执行期间是否发生新的碰撞，减轻开局粘滞/落地假阳性干扰。
    若 time_stamp 恒为 0，则「开局已撞 + 局中再撞」可能无法靠增量区分（依赖 AirSim 是否填充该字段）。
    """
    try:
        cs = getattr(api, "client_state", None)
        rpc = getattr(api, "_rpc_state", None)
        if cs is not None and callable(rpc):
            fn = getattr(cs, "simGetCollisionInfo", None)
            if callable(fn):
                info = rpc(fn)
                return bool(getattr(info, "has_collided", False)), _collision_info_timestamp(info)
    except Exception:
        pass

    try:
        cl = getattr(api, "client", None)
        if cl is None:
            return False, 0
        fn = getattr(cl, "simGetCollisionInfo", None)
        if not callable(fn):
            return False, 0
        info = fn()
        return bool(getattr(info, "has_collided", False)), _collision_info_timestamp(info)
    except Exception:
        pass

    return False, 0


def _run_one_task_worker(
    queue: mp.Queue,
    config_path: str,
    episode: Dict[str, Any],
    command: str,
    owner: str,
    settle_s: float,
    no_vlm_midflight_rescue: bool,
    reach_m: float,
    soft_deadline_wall: Optional[float] = None,
    parser_mode: str = "llm",
    no_quality_gate: bool = False,
) -> None:
    t0 = time.time()
    payload: Dict[str, Any] = {
        "ok": False,
        "execution_time": 0.0,
        "stop_reason": "error",
        "error_message": "",
        "collision_during": False,
        "collided_before_task": False,
        "lte_pipeline_ok": False,
        "nav_reach_20m": False,
        "distance_to_gt": None,
        "lte_diagnostics": {},
        "failure_mode": "ambiguous",
        "deadline_hit": False,
    }
    runner = None
    try:
        runner = NaturalLanguageRunner(
            config_path,
            vlm_midflight_rescue_override=False if no_vlm_midflight_rescue else None,
            e_enable_quality_gate_override=False if no_quality_gate else None,
            parser_mode=str(parser_mode or "llm"),
        )
        api = getattr(runner, "api", None)
        if api is None:
            raise RuntimeError("runner.api is None")

        _setup_drone_for_new_task(
            api=api,
            owner=owner,
            start_pose_str=_infer_start_pose(episode),
            settle_s=settle_s,
            start_ned=_infer_start_pose_ned(episode),
        )

        has_col_before, ts_before = _get_collision_info_robust(api)
        payload["collided_before_task"] = bool(has_col_before)

        if has_col_before:
            logger.warning(
                "开局时已存在轻微粘滞碰撞 (可能因传送落地导致)，将启用时间戳对比校验。"
            )

        ok = bool(
            runner.execute_natural_language_command(
                command,
                skip_semantic_precheck=True,
                external_deadline_wall=soft_deadline_wall,
            )
        )
        payload["ok"] = ok
        payload["lte_pipeline_ok"] = bool(ok)

        has_col_after, ts_after = _get_collision_info_robust(api)
        collision_during = False
        if has_col_after:
            if not has_col_before:
                collision_during = True
            elif ts_after > ts_before:
                collision_during = True

        payload["collision_during"] = collision_during

        # 与基线一致的欧氏到达门控（GT NED）；用于 Nav-SR，与 LTE 端到端成功解耦
        nav_ok = False
        dist_gt: Optional[float] = None
        gt_ned = _infer_gt_pose_ned(episode)
        pos_fin: Optional[Tuple[float, float, float]] = None
        try:
            pos_fin = runner.get_current_position()
        except Exception:
            pos_fin = None
        if gt_ned is not None and pos_fin is not None and len(pos_fin) >= 3:
            try:
                dist_gt = _ned_distance_m(
                    (float(pos_fin[0]), float(pos_fin[1]), float(pos_fin[2])), gt_ned
                )
            except Exception:
                dist_gt = None
        if dist_gt is not None and math.isfinite(dist_gt):
            nav_ok = bool(dist_gt <= float(reach_m))
        else:
            if gt_ned is None:
                logger.warning("本样本缺少 gt_pose_ned/gt_pose，跳过 20m 门控（nav 记为通过）。")
                nav_ok = True
            else:
                nav_ok = False
        payload["distance_to_gt"] = round(float(dist_gt), 3) if dist_gt is not None else None
        if collision_during:
            nav_ok = False
        payload["nav_reach_20m"] = bool(nav_ok)
        if ok and not nav_ok and dist_gt is not None:
            logger.warning(
                "LTE 管线成功但未到 GT 门控: distance_to_gt=%.2fm > reach_m=%.1fm",
                float(dist_gt),
                float(reach_m),
            )

        diag: Dict[str, Any] = {}
        try:
            diag = runner.get_last_lte_diagnostics()
        except Exception:
            diag = {}
        payload["lte_diagnostics"] = diag
        payload["deadline_hit"] = bool(diag.get("deadline_hit")) or (
            soft_deadline_wall is not None and time.time() >= float(soft_deadline_wall)
        )

        if ok:
            payload["stop_reason"] = "complete"
        elif payload["deadline_hit"]:
            payload["stop_reason"] = "timeout"
            payload["error_message"] = (
                f"soft deadline hit at phase={diag.get('lte_phase')}"
            )
        elif collision_during:
            payload["stop_reason"] = "collision"
            logger.warning(
                "任务期间发生致命碰撞！(ts_before=%s, ts_after=%s)",
                ts_before,
                ts_after,
            )
        else:
            payload["stop_reason"] = _classify_stop_reason(False, None)

        payload["failure_mode"] = _classify_failure_mode(
            collided=collision_during,
            is_reach=bool(nav_ok),
            is_complete=False,
            has_evidence=False,
            oracle_text="",
            dist_gt=dist_gt,
            deadline_hit=bool(payload["deadline_hit"]),
            diag=diag,
        )
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        payload["ok"] = False
        payload["lte_pipeline_ok"] = False
        payload["nav_reach_20m"] = False
        # 尽量带回位姿，避免异常路径也丢掉距离
        try:
            if runner is not None:
                pos_fin = runner.get_current_position()
                gt_ned = _infer_gt_pose_ned(episode)
                if gt_ned is not None and pos_fin is not None and len(pos_fin) >= 3:
                    dist_gt = _ned_distance_m(
                        (float(pos_fin[0]), float(pos_fin[1]), float(pos_fin[2])), gt_ned
                    )
                    payload["distance_to_gt"] = round(float(dist_gt), 3)
                diag = runner.get_last_lte_diagnostics()
                payload["lte_diagnostics"] = diag
        except Exception:
            payload["distance_to_gt"] = None
        payload["error_message"] = msg
        payload["stop_reason"] = _classify_stop_reason(False, msg)
        payload["failure_mode"] = _classify_failure_mode(
            collided=bool(payload.get("collision_during")),
            is_reach=False,
            is_complete=False,
            has_evidence=False,
            oracle_text="",
            dist_gt=payload.get("distance_to_gt"),
            deadline_hit=False,
            diag=payload.get("lte_diagnostics") or {},
        )
        logger.error("单任务执行异常: %s\n%s", msg, traceback.format_exc())
    finally:
        payload["execution_time"] = round(float(time.time() - t0), 3)
        try:
            queue.put(payload)
        except Exception:
            pass


def _run_one_task_sandboxed(
    config_path: Path,
    episode: Dict[str, Any],
    command: str,
    timeout_s: float,
    owner: str,
    settle_s: float,
    no_vlm_midflight_rescue: bool = False,
    reach_m: float = 20.0,
    parser_mode: str = "llm",
    no_quality_gate: bool = False,
) -> Dict[str, Any]:
    # soft deadline：给 LTE 自行停机+回报诊断留 12s；父进程硬杀再多 20s
    soft_grace = 12.0
    hard_grace = 20.0
    soft_deadline_wall = time.time() + max(30.0, float(timeout_s) - soft_grace)
    q: mp.Queue = mp.Queue(maxsize=1)
    proc = mp.Process(
        target=_run_one_task_worker,
        args=(
            q,
            str(config_path),
            episode,
            command,
            owner,
            settle_s,
            no_vlm_midflight_rescue,
            float(reach_m),
            soft_deadline_wall,
            str(parser_mode or "llm"),
            bool(no_quality_gate),
        ),
        daemon=True,
    )
    start = time.time()
    proc.start()
    proc.join(timeout=float(timeout_s) + hard_grace)

    if proc.is_alive():
        try:
            proc.terminate()
            proc.join(timeout=3.0)
        except Exception:
            pass
        # 硬杀前若子进程已 put，尽量取回诊断
        if not q.empty():
            try:
                got = q.get_nowait()
                if isinstance(got, dict):
                    got.setdefault("stop_reason", "timeout")
                    got.setdefault(
                        "error_message",
                        f"task exceeded hard deadline {timeout_s:.0f}s (recovered diag)",
                    )
                    got["execution_time"] = round(float(time.time() - start), 3)
                    return got
            except Exception:
                pass
        return {
            "ok": False,
            "execution_time": round(float(time.time() - start), 3),
            "stop_reason": "timeout",
            "error_message": f"task exceeded hard deadline {timeout_s:.0f}s",
            "collision_during": False,
            "collided_before_task": False,
            "lte_pipeline_ok": False,
            "nav_reach_20m": False,
            "distance_to_gt": None,
            "lte_diagnostics": {},
            "failure_mode": "ambiguous",
            "deadline_hit": True,
        }

    if not q.empty():
        try:
            return q.get_nowait()
        except Exception:
            pass
    # 子进程异常退出且未上报
    return {
        "ok": False,
        "execution_time": round(float(time.time() - start), 3),
        "stop_reason": "crash",
        "error_message": "worker exited unexpectedly",
        "collision_during": False,
        "collided_before_task": False,
        "lte_pipeline_ok": False,
        "nav_reach_20m": False,
        "distance_to_gt": None,
        "lte_diagnostics": {},
        "failure_mode": "ambiguous",
        "deadline_hit": False,
    }


def _print_paper_metrics(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        print("\n===== Batch Eval Report =====")
        print("No records.")
        return

    # 统一类型
    df["is_success"] = df["is_success"].astype(str).str.lower().isin(("1", "true", "yes"))
    df["execution_time"] = pd.to_numeric(df["execution_time"], errors="coerce")

    overall_sr = float(df["is_success"].mean())
    by_bucket = (
        df.groupby("difficulty_bucket", dropna=False)["is_success"]
        .mean()
        .sort_values(ascending=False)
    )

    succ = df[df["is_success"] & df["execution_time"].notna()]
    if succ.empty:
        mean_t = p50_t = p90_t = float("nan")
    else:
        arr = succ["execution_time"].to_numpy(dtype=float)
        mean_t = float(np.mean(arr))
        p50_t = float(np.percentile(arr, 50))
        p90_t = float(np.percentile(arr, 90))

    print("\n===== Batch Eval Report =====")
    print(f"Total Samples: {len(df)}")
    print(f"Overall Success Rate (SR): {overall_sr:.4f}")
    print("\nSuccess Rate by Difficulty:")
    for bucket, sr in by_bucket.items():
        print(f"  - {bucket}: {float(sr):.4f}")
    print("\nExecution Time Metrics (success only):")
    if math.isnan(mean_t):
        print("  - No successful samples for timing stats.")
    else:
        print(f"  - Mean: {mean_t:.3f}s")
        print(f"  - P50 : {p50_t:.3f}s")
        print(f"  - P90 : {p90_t:.3f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ActUAV on an AirInspect task split")
    parser.add_argument("--dataset", type=Path, required=True, help="数据集路径（.json/.jsonl/.csv）")
    parser.add_argument("--config", type=Path, default=_ROOT / "mission_config.json", help="配置文件路径")

    # 【改动1：改成了输出目录，为了生成 records.jsonl】
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "results" / "ActUAV",
        help="输出目录，会在里面生成 records.jsonl",
    )
    parser.add_argument("--owner", type=str, default="BatchEval", help="控制租约 owner")
    parser.add_argument("--settle", type=float, default=1.5, help="reset 后稳定等待秒数")
    parser.add_argument("--max-tasks", type=int, default=None, help="最多评测前 N 条（烟测）")
    parser.add_argument("--resume", action="store_true", help="若结果文件已存在，跳过已完成 task_id")
    add_eval_slice_args(parser)
    parser.add_argument(
        "--no-vlm-midflight-rescue",
        action="store_true",
        help="论文消融：子进程内强制关闭中途 VLM 兜底（覆盖 JSON）",
    )
    parser.add_argument(
        "--no-quality-gate",
        action="store_true",
        help="论文消融 w/o SG：关闭 E 阶段质量门（覆盖 lte_ablation.e_enable_quality_gate）",
    )
    parser.add_argument(
        "--reach-m",
        type=float,
        default=20.0,
        help="Nav-SR 门控：终端位置相对 GT（NED）的欧氏距离阈值（米），默认 20",
    )
    parser.add_argument(
        "--timeout-scale",
        type=float,
        default=1.0,
        help="子进程硬超时倍率（默认 1.0）。>1 可缓解与交互「无外层 kill」不对齐导致的批量超时偏多",
    )
    parser.add_argument(
        "--parser",
        type=str,
        choices=("llm", "rule"),
        default="llm",
        help="Phase P 解析器：llm=Qwen-Turbo（默认）；rule=规则解析消融 w/o LLM-P",
    )
    parser.add_argument(
        "--abort-on-comm-fail",
        dest="abort_on_comm_fail",
        action="store_true",
        default=True,
        help="检测到 UE/AirSim 通信失败时立即中止整批（默认开启，避免假跑完刷 records）",
    )
    parser.add_argument(
        "--no-abort-on-comm-fail",
        dest="abort_on_comm_fail",
        action="store_false",
        help="关闭通信失败中止（不推荐；UE 崩后会继续写假记录）",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        raise SystemExit(f"dataset not found: {args.dataset}")
    if not args.config.is_file():
        raise SystemExit(f"config not found: {args.config}")

    logger.info("初始化在线 Oracle 裁判 (VLMClient)...")
    vlm_oracle = VLMClient()

    dataset_full = _load_dataset(args.dataset)
    src_note = str(args.dataset.resolve())
    if args.dataset.is_dir():
        rf = args.dataset / "episodes_vcr_ready.jsonl"
        if rf.is_file():
            src_note = f"目录优先加载 {rf.name}"
    dataset, slice_meta = apply_eval_slice(
        dataset_full,
        half=args.half,
        part=getattr(args, 'part', None),
        offset=args.offset,
        limit=args.limit,
        max_tasks=args.max_tasks,
    )
    logger.info("数据集: %s | %s", src_note, describe_eval_slice(slice_meta))
    if not dataset:
        raise SystemExit("empty dataset")
    logger.info("本批实际评测条数=%d（循环中 [i/N] 的 N）", len(dataset))

    vlm_midflight_rescue = (
        False
        if args.no_vlm_midflight_rescue
        else _read_vlm_midflight_rescue_from_config(args.config)
    )
    e_enable_quality_gate = not bool(args.no_quality_gate)
    logger.info(
        "批量评测配置: vlm_midflight_rescue=%s e_enable_quality_gate=%s phase_p_parser=%s"
        "（--no-vlm-midflight-rescue=%s --no-quality-gate=%s，config=%s）",
        vlm_midflight_rescue,
        e_enable_quality_gate,
        args.parser,
        args.no_vlm_midflight_rescue,
        args.no_quality_gate,
        args.config,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "records.jsonl"

    done_ids = set()
    skipped_comm_fake = 0
    if jsonl_path.is_file() and args.resume:
        try:
            kept_rows: List[Dict[str, Any]] = []
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sid = obj.get("sample_id")
                    if not sid:
                        kept_rows.append(obj)
                        continue
                    # 历史假跑（api=None / ECONNREFUSED）不当作已完成，并从 jsonl 剔除以便重试
                    if _is_ue_comm_failure(result=obj):
                        skipped_comm_fake += 1
                        continue
                    done_ids.add(str(sid))
                    kept_rows.append(obj)
            if skipped_comm_fake > 0:
                bak = jsonl_path.with_suffix(
                    f".jsonl.bak_comm_{time.strftime('%Y%m%d_%H%M%S')}"
                )
                shutil.copy2(jsonl_path, bak)
                with open(jsonl_path, "w", encoding="utf-8") as f:
                    for obj in kept_rows:
                        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                logger.warning(
                    "resume：已剔除 %d 条通信失败假记录并备份至 %s",
                    skipped_comm_fake,
                    bak.name,
                )
            logger.info(
                "resume 模式：已完成 %d 条；通信失败假记录已忽略/剔除 %d 条",
                len(done_ids),
                skipped_comm_fake,
            )
        except Exception as e:
            logger.warning("读取已有 JSONL 失败: %s", e)

    # 【改动2：写入 JSONL 并包含动态超时与旧版字段映射】
    with open(jsonl_path, "a", encoding="utf-8") as fp:
        for i, item in enumerate(dataset, start=1):
            task_id = _infer_task_id(item, i)
            if args.resume and task_id in done_ids:
                logger.info("跳过已完成任务: %s", task_id)
                continue

            bucket = _infer_bucket(item)
            command = _infer_command(item)
            if not command:
                logger.warning("跳过样本（nl_command 为空）: %s", task_id)
                continue

            # --- 动态计算硬超时 ---
            bucket_upper = str(bucket).upper()
            dynamic_timeout = 180.0
            if "V1" in bucket_upper:
                dynamic_timeout += 30.0
            if "C1" in bucket_upper:
                dynamic_timeout += 60.0
            if "R1" in bucket_upper:
                dynamic_timeout += 30.0
            dynamic_timeout *= max(0.1, float(args.timeout_scale))

            logger.info("========== [%d/%d] %s (%s) ==========", i, len(dataset), task_id, bucket)
            logger.info("分配动态硬超时: %.1fs (timeout_scale=%.2f)", dynamic_timeout, float(args.timeout_scale))
            task_start_ts = time.time()

            result = _run_one_task_sandboxed(
                config_path=args.config,
                episode=item,
                command=command,
                timeout_s=dynamic_timeout,
                owner=args.owner,
                settle_s=float(args.settle),
                no_vlm_midflight_rescue=bool(args.no_vlm_midflight_rescue),
                reach_m=float(args.reach_m),
                parser_mode=str(args.parser),
                no_quality_gate=bool(args.no_quality_gate),
            )

            if bool(getattr(args, "abort_on_comm_fail", True)) and _is_ue_comm_failure(
                result=result
            ):
                err = _safe_str(result.get("error_message")) or _safe_str(
                    result.get("stop_reason")
                )
                logger.error(
                    "检测到 UE/AirSim 通信失败，中止整批以避免假跑完刷 records。"
                    " sample_id=%s error=%s",
                    task_id,
                    err,
                )
                print(
                    f"\n[ABORT] UE/AirSim 通信失败，已中止批量评测（未写入本条 records）。\n"
                    f"  sample_id: {task_id}\n"
                    f"  error: {err}\n"
                    f"  请重启 UE/AirSim 后用同一命令加 --resume 续跑。\n"
                    f"  若确需忽略通信失败继续：加 --no-abort-on-comm-fail",
                    file=sys.stderr,
                )
                raise SystemExit(2)

            lte_ok = bool(result.get("lte_pipeline_ok", result.get("ok", False)))
            nav_ok = bool(result.get("nav_reach_20m", False))
            stop_reason = _safe_str(result.get("stop_reason"))
            oracle_vlm_answer = ""
            oracle_complete = False

            # --- 旧版统计字段 + 论文 Nav-SR（20m）解耦 ---
            row = {
                "sample_id": task_id,
                "bucket": bucket,
                "nl_command": command,
                "lte_pipeline_ok": lte_ok,
                "distance_to_gt": result.get("distance_to_gt"),
                "nav_reach_20m": nav_ok,
                "reach_m_gate": float(args.reach_m),
                "is_complete": False,
                "is_reach": nav_ok,
                "photo_valid": lte_ok,
                "oracle_vlm_answer": "",
                "collided": bool(result.get("collision_during", False))
                or (stop_reason == "collision"),
                "is_timeout": stop_reason == "timeout",
                "exec_time_sec": float(result.get("execution_time", 0.0)),
                "error_message": _safe_str(result.get("error_message")),
                "vlm_midflight_rescue": vlm_midflight_rescue,
                "e_enable_quality_gate": bool(e_enable_quality_gate),
                "ablation_cli_no_vlm_midflight_rescue": bool(args.no_vlm_midflight_rescue),
                "ablation_cli_no_quality_gate": bool(args.no_quality_gate),
                "config_path": str(args.config.resolve()),
                "lte_diagnostics": result.get("lte_diagnostics") or {},
                "deadline_hit": bool(result.get("deadline_hit", False)),
                "failure_mode": _safe_str(result.get("failure_mode") or "ambiguous"),
                "phase_p_parser": str(args.parser),
            }

            # 仅在 Nav 门控通过样本上归档证据图（与 is_reach / Nav-SR 口径一致）
            # 注意：不兜底拍照——无 Final_Evidence 则记 e_incomplete，遵守 SG/E 门控口径
            has_evidence = False
            if bool(row["is_reach"]):
                image_dir = args.output_dir / bucket / "reached" / "images"
                image_dir.mkdir(parents=True, exist_ok=True)
                debug_dir = _ROOT / "debug_evidence"
                picked = _pick_latest_evidence_after(task_start_ts, debug_dir)
                dst: Optional[Path] = None
                if picked is not None and picked.exists():
                    dst = image_dir / f"{task_id}.jpg"
                    try:
                        shutil.copy2(str(picked), str(dst))
                    except Exception as e:
                        logger.warning("证据图拷贝失败(%s -> %s): %s", str(picked), str(dst), e)
                        dst = None

                # Apply the online Oracle after the evidence image has been captured.
                if dst is not None and dst.exists():
                    has_evidence = True
                    try:
                        img_bgr = cv2.imread(str(dst))
                        if img_bgr is not None:
                            oracle_vlm_answer = vlm_oracle.call_vlm(
                                {"front": img_bgr},
                                build_online_oracle_judge_prompt(command),
                                temperature=0.1,
                            )
                            oracle_complete = parse_online_verdict(str(oracle_vlm_answer or ""))
                        else:
                            oracle_vlm_answer = "ORACLE_SKIP: image read failed"
                    except Exception as e:
                        oracle_vlm_answer = f"ORACLE_ERROR: {e}"
                        logger.warning("在线 Oracle 调用失败(%s): %s", task_id, e)
                else:
                    oracle_vlm_answer = "ORACLE_SKIP: no evidence image"

            row["oracle_vlm_answer"] = _safe_str(oracle_vlm_answer)
            row["is_complete"] = bool(nav_ok and oracle_complete)
            row["has_evidence"] = bool(has_evidence)
            row["failure_mode"] = _classify_failure_mode(
                collided=bool(row["collided"]),
                is_reach=bool(row["is_reach"]),
                is_complete=bool(row["is_complete"]),
                has_evidence=bool(has_evidence),
                oracle_text=str(row["oracle_vlm_answer"]),
                dist_gt=row.get("distance_to_gt"),
                deadline_hit=bool(row.get("deadline_hit")),
                diag=row.get("lte_diagnostics") or {},
            )
            logger.info(
                "[%s] failure_mode=%s phase=%s d_gt=%s vli=%s sg=%s",
                task_id,
                row["failure_mode"],
                (row.get("lte_diagnostics") or {}).get("lte_phase"),
                row.get("distance_to_gt"),
                (row.get("lte_diagnostics") or {}).get("vli_calls"),
                (row.get("lte_diagnostics") or {}).get("sg_adjusts"),
            )

            # 增量写入
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())

    print(f"\n批量评测完成！数据已保存至: {jsonl_path}")
    print(f"Records saved to: {jsonl_path}")

if __name__ == "__main__":
    mp.freeze_support()
    main()

