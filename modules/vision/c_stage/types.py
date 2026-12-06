"""
C阶段数据类型定义

正确设计：
- C0 = Anchor Stabilize（站对边 + 把车摆稳）
- C1 = Evidence Search in Anchor ROI（ROI证据搜索）
- C2 = Quality Gate + Visual Servoing（质量门槛 + 高频视觉伺服）
- C3 = Execute（执行与拍照）
"""

from dataclasses import dataclass, field
from typing import Optional, Literal, Tuple
from enum import Enum


class StageResult(Enum):
    """阶段执行结果"""
    RUNNING = "running"  # 继续运行
    PASS = "pass"        # 通过，进入下一阶段
    LOST = "lost"        # 目标丢失，回退
    FAIL = "fail"        # 失败，退出


@dataclass
class CStageState:
    """C阶段运行时状态"""
    # C0输出：Anchor Stabilize
    anchor_bbox: Optional[list] = None  # [x1, y1, x2, y2] - 车的bbox（稳定大参照物）
    side_hint: Optional[str] = None  # 'front'|'rear'|'left'|'right' - 我在车的哪一边
    best_camera: Optional[str] = None  # 'front'|'left'|'right'|'downward' - 用于稳定看到车的相机
    anchor_strength: Optional[str] = None  # 'strong'|'weak' - anchor强度标记（P0修复：阶段契约）
    
    # C1输出：Evidence Search in Anchor ROI
    target_bbox: Optional[list] = None  # [x1, y1, x2, y2] - 目标bbox（在anchor ROI内找到的证据）
    target_detection_img: Optional = None  # 当帧图像（供VLM用，P0-4）
    target_detection_roi: Optional = None  # ROI图像（供VLM用，P0-4）
    
    # C2输出：Quality Gate + Visual Servoing
    quality_ok_frames: int = 0  # 累计稳定帧数（满足质量门槛）
    center_error_ex: Optional[float] = None  # 中心偏差（归一化）
    current_area_ratio: Optional[float] = None  # 当前area ratio
    area_ema: Optional[float] = None  # area ratio的EMA平滑值（避免控高抖动）
    trans_sign: int = 1  # 平移符号（+1或-1，用于自校验）
    trans_sign_calibrated: bool = False  # 平移符号是否已校准
    trans_calib_ex0: Optional[float] = None  # 校准时的初始ex值
    trans_calib_ts: Optional[float] = None  # 校准开始时间戳
    yaw_sign: int = 1  # yaw符号（+1或-1，用于自校验）
    yaw_sign_calibrated: bool = False  # yaw符号是否已校准
    yaw_calib_ex0: Optional[float] = None  # yaw校准时的初始ex值
    yaw_calib_ts: Optional[float] = None  # yaw校准开始时间戳
    height_guard_active: bool = False  # 🔥 P0-2：高度保护状态（滞回机制，避免边界抖动）
    
    # C3输出：Execute
    final_photo_path: Optional[str] = None  # 最终照片路径
    final_task_result: Optional[str] = None  # 任务执行结果
    
    # 通用状态
    last_detection_ts: Optional[float] = None  # 最后一次检测时间戳
    anchor_ts: Optional[float] = None  # anchor检测时间戳（用于判断anchor是否失效）
    current_stage: str = "C0"  # 当前阶段
    yaw_lock_rad: Optional[float] = None  # 锁定的yaw角度（C2使用）
    
    # C1 downward移动验证（watchdog）
    last_move_check_ts: Optional[float] = None  # 最后一次移动检查时间戳
    move_check_pos0: Optional[list] = None  # 移动检查起始位置 [x, y, z]
    
    # 目标位置估计（用于主动靠近）
    target_position_estimate: Optional[Tuple[float, float, float]] = None  # B阶段估计的目标位置 (x, y, z)
    
    # 🔥 任务意图传递（C1→C2，最小契约接入）
    task_intent: Optional[str] = None  # 任务意图（例如"inspect_license_plate"）
    evidence_target: Optional[str] = None  # 证据目标（例如"license_plate"）
    recommended_height: Optional[float] = None  # 推荐高度（m，例如2.2）
    photo_height: Optional[float] = None  # 拍照高度（m，例如1.2）
    
    # 🔥 C2→C3拍照计划传递（不要靠C3猜）
    photo_camera: Optional[str] = None  # 拍照相机（front/downward等）
    photo_h1: Optional[float] = None  # 第一张照片高度（保底，就地拍）
    photo_h2: Optional[float] = None  # 第二张照片高度（下探后拍，例如1.2m）
    photo_need_plate: bool = False  # 是否需要下探拍第二张（只有plate任务才需要）


@dataclass
class C0Config:
    """C0阶段配置：Anchor Stabilize"""
    timeout_s: float = 15.0
    detect_interval_s: float = 0.5  # 检测频率：2Hz
    anchor_confidence_threshold: float = 0.3  # 车（anchor）的置信度阈值
    max_yaw_step_deg: float = 30.0  # 最大yaw步长（度）
    orbit_step_m: float = 0.5  # 横移步长（米）


@dataclass
class C1Config:
    """C1阶段配置：Evidence Search in Anchor ROI"""
    timeout_s: float = 20.0
    detect_interval_s: float = 0.5  # 检测频率：2Hz
    target_confidence_threshold: float = 0.15  # 目标（证据）的置信度阈值
    micro_scan_yaw_range_deg: float = 30.0  # 微小搜索：yaw扫描范围（±30°）
    micro_scan_yaw_step_deg: float = 5.0  # 微小搜索：yaw步长（度）


@dataclass
class C2Config:
    """C2阶段配置：Quality Gate + Visual Servoing"""
    timeout_s: float = 30.0
    control_dt: float = 0.1  # 控制频率：10Hz
    detect_dt: float = 0.3  # 检测频率：约3.3Hz
    vlm_dt: float = 3.0  # VLM频率：0.33Hz（异步，不阻塞）
    
    # 质量门槛
    center_deadzone: float = 0.03  # 中心对齐死区（归一化）
    target_area_min: float = 0.01  # 目标area最小值
    target_area_max: float = 0.05  # 目标area最大值
    height_min_m: float = 1.0  # 最低高度（m）- 🔥 放宽：如果前视图已能看到目标，允许更低高度
    height_max_m: float = 3.5  # 最高高度（m）
    stable_frames_needed: int = 3  # 需要连续稳定帧数
    
    # 视觉伺服参数
    yaw_correction_gain: float = 0.5  # yaw修正增益
    height_correction_gain: float = 0.3  # 高度修正增益
    max_yaw_rate_rad_s: float = 0.8  # 最大yaw角速度（rad/s）- 🔥 修复：从0.2提高到0.8，避免收敛太慢
    max_height_rate_mps: float = 0.5  # 最大高度变化速度（m/s）
    translation_gain: float = 0.8  # 平移速度增益（根据ex/ey计算vx/vy）
    max_translation_velocity_mps: float = 1.0  # 最大平移速度（m/s）
    
    # 丢失判定
    detection_lost_timeout: float = 5.0  # 检测丢失超时（秒）


@dataclass
class C3Config:
    """C3阶段配置：Execute"""
    timeout_s: float = 10.0
    detection_lost_timeout: float = 5.0  # 检测丢失超时（秒）


@dataclass
class CStageConfig:
    """C阶段整体配置"""
    c0: C0Config = field(default_factory=C0Config)
    c1: C1Config = field(default_factory=C1Config)
    c2: C2Config = field(default_factory=C2Config)
    c3: C3Config = field(default_factory=C3Config)
    max_total_timeout: float = 120.0  # C阶段总超时
    # 🔥 消融实验开关
    ablation_no_c0: bool = False  # 消融：跳过C0阶段（直接进入C1）
    ablation_no_quality_gate: bool = False  # 消融：跳过质量门控（C2只要有检测就进入C3）


@dataclass
class StageContext:
    """阶段上下文"""
    controller: "CStageController"
    detector: "Detector"
    state: CStageState
    config: CStageConfig
    semantic_target: str  # 🔥 B阶段目标：目标整体（如"red_car"）
    anchor_target: str = "car"  # 默认anchor是"car"（车）
    evidence_target: Optional[str] = None  # 🔥 C阶段目标：局部（如"license_plate"）
    task_intent: Optional[str] = None  # 🔥 任务意图（如"inspect_license_plate"）
    expected_value: Optional[str] = None  # 🔥 期望值（如"123456"用于车牌验证）
    vlm_question: Optional[str] = None  # 🔥 最终要问VLM的问题（如"车牌号码是否是123456", "垃圾桶有没有满溢出来"）
    answer_type: Optional[str] = None  # 🔥 VLM答案类型（"binary", "ternary", "count", "reasoning", "text"）