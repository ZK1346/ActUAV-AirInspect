"""
视觉伺服控制器（Visual Servoing Controller，方案B设计）

核心功能：
1. 基于像素误差的视觉对齐
2. 死区控制（避免抖动）
3. 冻结平移自由度（v_x = 0, v_y = 0，所有阶段）
4. 时间一致性（多帧bbox中位数）
5. 状态保持机制（连续N帧满足条件才切换）

设计理念（方案B）：
- C0阶段：提高"居中"权重，确保选择的视角已经让目标大致居中
- C1阶段：只控制yaw，微调对齐（C0已经找到了大致居中的视角）
- C2阶段：受控下降，保持对齐
- C3阶段：任务执行，完全零控制
- 不依赖绝对位置，只基于视觉反馈
- 可以绕过位置估计不准确的问题
- 实现精确的视觉对齐和受控下降
"""

import numpy as np
import time
import threading
from typing import Dict, Optional, Tuple, List
from collections import deque
from dataclasses import dataclass
from utils.logger import get_logger

logger = get_logger()


def normalize_angle(angle: float) -> float:
    """归一化角度到[-π, π]范围"""
    return np.arctan2(np.sin(angle), np.cos(angle))


def normalize_angle_deg(angle_deg: float) -> float:
    """归一化角度到[-180°, 180°]范围"""
    while angle_deg > 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return angle_deg


@dataclass
class ViewHypothesis:
    """
    C0'阶段输出的视角假设
    
    Attributes:
        yaw_candidates: 若干可行yaw偏移（度）
        best_yaw: 置信度最高的中心yaw（度，相对于初始yaw的偏移）
        confidence_trend: yaw偏移到置信度的映射
    """
    yaw_candidates: List[float]
    best_yaw: float
    confidence_trend: Dict[float, float]


class VisualServoingController:
    """
    视觉伺服控制器（方案B设计）
    
    功能：
    1. 计算像素误差（bbox中心 vs 图像中心）
    2. 死区控制（避免微小抖动）
    3. 冻结平移自由度（所有阶段都禁止平移，v_x = 0, v_y = 0）
    4. 多帧一致性（使用中位数平滑）
    5. 状态保持（连续N帧满足条件才切换）
    
    设计原则（方案B）：
    - C0：提高"居中"权重，确保选择的视角已经让目标大致居中
    - C1：只控制yaw，微调对齐（C0已经找到了大致居中的视角）
    - C2：受控下降，保持对齐
    - C3：任务执行，完全零控制
    """
    
    def __init__(self,
                 api,
                 detector,
                 image_width: int = 640,
                 image_height: int = 480,
                 deadzone_x: float = 0.03,
                 deadzone_y: float = 0.03,
                 stable_threshold: int = 5,
                 max_yaw_rate: float = 30.0,  # 度/秒
                 max_vertical_rate: float = 0.5,  # 米/秒
                 history_size: int = 5,
                 use_vlm: bool = True,
                 vlm_api_key: Optional[str] = None,
                 use_vlm_detection: bool = False,  # 🔥 新增：是否使用VLM进行精细化检测
                 camera_hfov: float = 90.0,  # 🔥 新增：相机水平视场角（度）
                 use_new_c_stage: bool = False):  # 🔥 新增：是否使用新C阶段设计（C0'/C1'/C2'）
        """
        初始化视觉伺服控制器
        
        Args:
            api: AirSimAPI实例
            detector: VisionTargetDetector实例
            image_width: 图像宽度（默认640）
            image_height: 图像高度（默认480）
            deadzone_x: X方向死区（归一化，默认0.03）
            deadzone_y: Y方向死区（归一化，默认0.03）
            stable_threshold: 状态保持阈值（连续N帧满足条件，默认5）
            max_yaw_rate: 最大yaw角速度（度/秒，默认30.0）
            max_vertical_rate: 最大垂直速度（米/秒，默认0.5）
            history_size: 历史窗口大小（用于多帧平滑，默认5）
            use_vlm: 是否使用VLM辅助决策（默认True）
            vlm_api_key: VLM API密钥（如果为None，从环境变量获取）
            camera_hfov: 相机水平视场角（度，默认90.0）
        """
        self.api = api
        self.detector = detector
        self.use_vlm_detection = use_vlm_detection  # 🔥 是否使用VLM进行精细化检测
        self.vlm_detector = None  # VLM检测器（用于精细化识别）
        self.image_width = image_width
        self.image_height = image_height
        self.image_center = (image_width / 2.0, image_height / 2.0)
        self.camera_hfov = camera_hfov  # 🔥 相机水平视场角（度）
        self.use_new_c_stage = use_new_c_stage  # 🔥 是否使用新C阶段设计
        
        # 死区控制
        self.deadzone_x = deadzone_x
        self.deadzone_y = deadzone_y
        
        # 状态保持
        self.stable_threshold = stable_threshold
        self.stable_count = 0
        
        # 速度限制
        self.max_yaw_rate = max_yaw_rate  # 度/秒
        self.max_vertical_rate = max_vertical_rate  # 米/秒
        
        # 多帧一致性（使用中位数平滑）
        self.history_size = history_size
        self.bbox_history = deque(maxlen=history_size)
        self.error_history = deque(maxlen=history_size)
        
        # 控制频率
        self.control_freq = 10.0  # Hz
        self.dt = 1.0 / self.control_freq
        
        # VLM集成（优先级1.3.2-1.3.5）
        # 注意：需要先验证API接入，见 test_vlm_client.py
        self.use_vlm = use_vlm
        self.vlm_client = None
        if self.use_vlm:
            try:
                from modules.llm.vlm_client import VLMClient
                import os
                
                # 获取VLM API密钥（支持多种方式，优先级：参数 > 环境变量 > 配置文件）
                api_key = vlm_api_key
                if not api_key:
                    # 优先使用VLM专用环境变量
                    api_key = os.getenv("QWEN_VLM_API_KEY")
                if not api_key:
                    # 回退到通用环境变量（兼容旧配置）
                    api_key = os.getenv("QWEN_API_KEY")
                if not api_key:
                    # 尝试从配置文件读取VLM专用配置
                    try:
                        import json
                        from pathlib import Path
                        config_path = Path('mission_config.json')
                        
                        if config_path.exists():
                            with open(config_path, 'r', encoding='utf-8') as f:
                                config = json.load(f)
                            
                            # 优先读取vlm配置
                            vlm_config = config.get('vlm', {})
                            if vlm_config and 'qwen_api_key' in vlm_config:
                                api_key = vlm_config['qwen_api_key']
                            else:
                                # 回退到llm配置（兼容旧配置）
                                llm_config = config.get('llm', {})
                                if llm_config and 'qwen_api_key' in llm_config:
                                    api_key = llm_config['qwen_api_key']
                    except:
                        pass
                
                if api_key:
                    # 尝试初始化VLM客户端（但不立即测试连接，避免阻塞）
                    self.vlm_client = VLMClient(api_key=api_key, model="qwen-vl-plus")
                    logger.info("✓ VLM客户端初始化成功（用于C阶段决策）")
                    logger.info("💡 提示：首次使用前请运行 python test_vlm_client.py 验证API连接")
                else:
                    logger.warning("⚠️ VLM API密钥未找到，VLM功能将禁用")
                    logger.warning("💡 设置方法：")
                    logger.warning("   1. 环境变量: export QWEN_API_KEY='your_key'")
                    logger.warning("   2. 配置文件: mission_config.json 中添加 'llm': {'qwen_api_key': 'your_key'}")
                    logger.warning("   3. 测试连接: python test_vlm_client.py")
                    self.use_vlm = False
            except Exception as e:
                    logger.warning(f"⚠️ VLM客户端初始化失败: {e}，将使用纯规则判断")
                    logger.warning("💡 提示：请运行 python test_vlm_client.py 检查API连接")
                    self.use_vlm = False
        
        # 🔥 初始化VLM检测器（用于精细化识别，替代YOLO）
        if self.use_vlm_detection:
            try:
                from modules.llm.vlm_detector import VLMDetector
                # 使用相同的API密钥
                vlm_detector_key = vlm_api_key
                if not vlm_detector_key and self.vlm_client:
                    vlm_detector_key = self.vlm_client.api_key
                
                if vlm_detector_key:
                    self.vlm_detector = VLMDetector(api_key=vlm_detector_key, model="qwen-vl-plus")
                    logger.info("✓ VLM检测器初始化成功（用于精细化识别，替代YOLO）")
                else:
                    logger.warning("⚠️ VLM检测器初始化失败：未找到API密钥")
                    self.use_vlm_detection = False
            except Exception as e:
                logger.warning(f"⚠️ VLM检测器初始化失败: {e}，将使用YOLO检测")
                self.use_vlm_detection = False
        
        logger.info(f"VisualServoingController初始化: 图像尺寸={image_width}x{image_height}, 死区=({deadzone_x}, {deadzone_y}), 稳定阈值={stable_threshold}, VLM决策={'启用' if self.use_vlm else '禁用'}, VLM检测={'启用' if self.use_vlm_detection else '禁用（使用YOLO）'}")
    
    def compute_pixel_error(self, bbox: List[float]) -> Tuple[float, float]:
        """
        计算像素误差（归一化到[-1, 1]）
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
        
        Returns:
            (e_x, e_y): 归一化的像素误差
        """
        # 计算bbox中心
        bbox_center_x = (bbox[0] + bbox[2]) / 2.0
        bbox_center_y = (bbox[1] + bbox[3]) / 2.0
        
        # 计算相对于图像中心的误差（归一化到[-1, 1]）
        e_x = (bbox_center_x - self.image_center[0]) / (self.image_width / 2.0)
        e_y = (bbox_center_y - self.image_center[1]) / (self.image_height / 2.0)
        
        # 限制在[-1, 1]范围内
        e_x = np.clip(e_x, -1.0, 1.0)
        e_y = np.clip(e_y, -1.0, 1.0)
        
        return (e_x, e_y)
    
    def apply_deadzone(self, e_x: float, e_y: float) -> Tuple[float, float]:
        """
        应用死区控制（避免微小抖动）
        
        Args:
            e_x: X方向误差
            e_y: Y方向误差
        
        Returns:
            (e_x_filtered, e_y_filtered): 死区过滤后的误差
        """
        # 死区控制：如果误差在死区内，设为0
        if abs(e_x) < self.deadzone_x:
            e_x = 0.0
        else:
            # 减去死区大小（避免死区边缘的跳跃）
            e_x = e_x - np.sign(e_x) * self.deadzone_x
        
        if abs(e_y) < self.deadzone_y:
            e_y = 0.0
        else:
            e_y = e_y - np.sign(e_y) * self.deadzone_y
        
        return (e_x, e_y)
    
    def get_smoothed_bbox(self, bbox: List[float]) -> List[float]:
        """
        获取平滑后的bbox（使用多帧中位数）
        
        Args:
            bbox: 当前帧的bbox
        
        Returns:
            平滑后的bbox
        """
        # 添加到历史
        self.bbox_history.append(bbox)
        
        # 如果历史不足，直接返回当前bbox
        if len(self.bbox_history) < 3:
            return bbox
        
        # 使用中位数平滑
        bbox_array = np.array(list(self.bbox_history))
        smoothed = np.median(bbox_array, axis=0)
        
        return smoothed.tolist()
    
    def is_aligned(self, e_x: float, e_y: float) -> bool:
        """
        检查是否已对齐（误差在死区内）
        
        Args:
            e_x: X方向误差
            e_y: Y方向误差
        
        Returns:
            是否已对齐
        """
        return abs(e_x) < self.deadzone_x and abs(e_y) < self.deadzone_y
    
    def update_stable_count(self, is_aligned: bool) -> bool:
        """
        更新状态保持计数
        
        Args:
            is_aligned: 当前是否对齐
        
        Returns:
            是否达到稳定状态（连续N帧都对齐）
        """
        if is_aligned:
            self.stable_count += 1
        else:
            self.stable_count = 0
        
        return self.stable_count >= self.stable_threshold
    
    def compute_control_velocity(self,
                                 e_x: float,
                                 e_y: float,
                                 current_yaw: float,
                                 allow_height_control: bool = False,
                                 allow_translation: bool = False) -> Tuple[float, float, float, float]:
        """
        计算控制速度
        
        🔥 核心原则（基于方案B设计）：
        - v_x, v_y: 始终为0（C1和C2都禁止平移，冻结平移自由度）
        - yaw_rate ← e_x（水平误差控制yaw）
        - v_z ← e_y（仅当allow_height_control=True时，用于C2阶段下降）
        
        Args:
            e_x: X方向像素误差（归一化）
            e_y: Y方向像素误差（归一化）
            current_yaw: 当前yaw角度（弧度）
            allow_height_control: 是否允许高度控制（C1=False, C2=True）
            allow_translation: 是否允许平移控制（已废弃，始终为False，保留参数以兼容）
        
        Returns:
            (v_x, v_y, v_z, yaw_rate): 控制速度
            - v_x: 前后平移速度（始终为0，冻结平移自由度）
            - v_y: 左右平移速度（始终为0）
            - v_z: 垂直速度（C1阶段为0，C2阶段才允许）
            - yaw_rate: yaw角速度（度/秒）
        
        设计说明：
        - C0阶段：通过提高"居中"权重，确保选择的视角已经让目标大致居中
        - C1阶段：只控制yaw，微调对齐（v_x=0, v_y=0, v_z=0）
        - C2阶段：只控制高度和yaw，禁止平移（v_x=0, v_y=0）
        """
        # 应用死区控制
        e_x_filtered, e_y_filtered = self.apply_deadzone(e_x, e_y)
        
        # 🔥 方案B设计：所有阶段都禁止平移（冻结平移自由度）
        # 原因：C0已经找到了大致居中的视角，C1只需要微调yaw即可
        v_x = 0.0
        v_y = 0.0
        
        # 只使用yaw控制（水平误差控制yaw）
        yaw_rate = -e_x_filtered * self.max_yaw_rate
        yaw_rate = np.clip(yaw_rate, -self.max_yaw_rate, self.max_yaw_rate)
        
        # 🔥 C1阶段禁止高度控制，C2阶段才允许
        if allow_height_control:
            v_z = e_y_filtered * self.max_vertical_rate
            v_z = np.clip(v_z, -self.max_vertical_rate, self.max_vertical_rate)
        else:
            v_z = 0.0  # C1阶段禁止改变高度
        
        return (v_x, v_y, v_z, yaw_rate)
    
    # C阶段新设计（C0'/C1'/C2'）- 已提取到 modules/vision/c_stage_new.py
    # ============================================================================
    
    def execute_c_stage_new(self,
                            semantic_target: str,
                            task: str = "inspect",
                            target_area_min: float = 0.02,
                            target_area_max: float = 0.08,
                            target_position: Optional[Tuple[float, float, float]] = None,
                            custom_texts: Optional[List[str]] = None,
                            evidence_target: Optional[str] = None,  # 🔥 新架构：C阶段目标（局部）
                            task_intent: Optional[str] = None,  # 🔥 新架构：任务意图
                            expected_value: Optional[str] = None,  # 🔥 期望值
                            vlm_question: Optional[str] = None,  # 🔥 最终要问VLM的问题
                            answer_type: Optional[str] = None) -> Tuple[bool, Optional[str], Optional[Dict]]:  # 🔥 VLM答案类型
        """
        C阶段新设计统一入口（C0'/C1'/C2'）
        
        使用独立的CStageNew类实现，避免与旧代码混淆
        """
        from modules.vision.c_stage_new import CStageNew
        
        c_stage = CStageNew(
            api=self.api,
            detector=self.detector,
            image_width=self.image_width,
            image_height=self.image_height,
            deadzone_x=self.deadzone_x,
            max_yaw_rate=self.max_yaw_rate,
            max_vertical_rate=self.max_vertical_rate,
            camera_hfov=self.camera_hfov,
            use_vlm_detection=self.use_vlm_detection,
            vlm_detector=self.vlm_detector if hasattr(self, 'vlm_detector') else None,
            dt=self.dt
        )
        
        return c_stage.execute(
            semantic_target=semantic_target,
            task=task,
            target_area_min=target_area_min,
            target_area_max=target_area_max,
            target_position=target_position,
            vlm_client=self.vlm_client if self.use_vlm else None,
            custom_texts=getattr(self, 'custom_texts', None),  # 🔧 YOLO-World集成
            evidence_target=evidence_target,  # 🔥 新架构：C阶段目标（局部）
            task_intent=task_intent,  # 🔥 新架构：任务意图
            expected_value=expected_value,  # 🔥 期望值
            vlm_question=vlm_question,  # 🔥 最终要问VLM的问题
            answer_type=answer_type,  # 🔥 VLM答案类型
            ablation_no_c0=getattr(self, '_ablation_no_c0', False),  # 🔥 消融实验参数
            ablation_no_quality_gate=getattr(self, '_ablation_no_quality_gate', False)  # 🔥 消融实验参数
        )

