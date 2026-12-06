"""
B→C转换准备阶段

实现B阶段到C阶段的平滑转换，包括：
1. 悬停稳定
2. 多视角检测
3. 初始状态记录
4. 高度预调整
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import time
from api.airsim_api import safe_wait_future
from utils.logger import get_logger

logger = get_logger()


@dataclass
class BToCTransitionState:
    """B到C转换状态"""
    # 目标信息
    target_bbox: List[float]  # 最佳视角的bbox
    best_view: str  # 最佳视角（front/left/right）
    target_position_estimate: Tuple[float, float, float]  # B阶段估计的目标位置
    detection_confidence: float  # 检测置信度
    area_ratio: float  # bbox面积比例（归一化）
    
    # 当前状态
    current_position: Tuple[float, float, float]
    current_yaw: float  # 弧度
    current_height: float  # 米
    
    # 任务信息
    semantic_target: str
    task_description: str  # 任务描述（如"检查左后轮"）
    custom_texts: List[str]  # YOLO-World提示词
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，便于传递"""
        return {
            "target_bbox": self.target_bbox,
            "best_view": self.best_view,
            "target_position_estimate": self.target_position_estimate,
            "detection_confidence": self.detection_confidence,
            "area_ratio": self.area_ratio,
            "current_position": self.current_position,
            "current_yaw": self.current_yaw,
            "current_height": self.current_height,
            "semantic_target": self.semantic_target,
            "task_description": self.task_description,
            "custom_texts": self.custom_texts
        }


def prepare_b_to_c_transition(
    api,
    detector_facade,
    semantic_target: str,
    target_position_estimate: Tuple[float, float, float],
    custom_texts: Optional[List[str]] = None,
    task_description: str = "inspect"
) -> Optional[BToCTransitionState]:
    """
    B→C转换准备阶段
    
    🔥 关键校正建议1：触发条件（保守一点）
    - area_ratio_big > 0.0003（只用下限，不用上限）
    - big_target_visible ≥ 3 / 5
    - |v_xy| < 0.3, |yaw_rate| < 10°/s, 持续0.4s
    
    Args:
        api: AirSimAPI实例
        detector_facade: DetectorFacade实例
        semantic_target: 语义目标（如 "red_car"）
        target_position_estimate: B阶段估计的目标位置
        custom_texts: YOLO-World提示词列表
        task_description: 任务描述
    
    Returns:
        BToCTransitionState: 转换状态，如果失败返回None
    """
    logger.info("🔄 B→C转换准备阶段开始...")
    
    try:
        # 1. 悬停稳定（0.5秒）
        logger.info("  1. 悬停稳定...")
        try:
            hover_future = api.hover()
            if hover_future:
                safe_wait_future(hover_future, timeout_sec=2.0)
            time.sleep(0.5)  # 等待姿态稳定
            logger.info("  ✓ 悬停完成")
        except Exception as e:
            logger.warning(f"  悬停失败: {e}，继续执行")
            # 发送零速度命令作为备份
            try:
                api.move_by_velocity(0.0, 0.0, 0.0, duration=0.5)
            except:
                pass
        
        # 2. 获取当前位置和姿态（🔥 关键修复：使用get_state_safe避免IOLoop死锁）
        # 🔥 优先使用get_state_safe，避免IOLoop死锁
        try:
            state = api.get_state_safe(max_age_s=0.5)
            if state is None:
                logger.error("  无法获取当前状态（get_state_safe返回None），转换准备失败")
                return None
            
            pos = state.kinematics_estimated.position
            current_pos = (pos.x_val, pos.y_val, pos.z_val)
            orientation = state.kinematics_estimated.orientation
            
            import airsim
            _, _, current_yaw = airsim.to_eularian_angles(orientation)
            current_height = abs(current_pos[2])  # NED坐标系，z为负值
        except Exception as e:
            logger.error(f"  获取当前状态失败: {e}，转换准备失败")
            return None
        
        logger.info(f"  当前位置: ({current_pos[0]:.2f}, {current_pos[1]:.2f}, {current_pos[2]:.2f})")
        logger.info(f"  当前高度: {current_height:.2f}m")
        logger.info(f"  当前yaw: {np.degrees(current_yaw):.1f}°")
        
        # 3. 多视角检测（获取front/left/right图像）
        logger.info("  2. 多视角检测（front/left/right）...")
        # 🔥 关键修复：使用try-except处理IOLoop死锁
        try:
            all_images = api.get_all_rgb_images()
            if not all_images:
                logger.error("  无法获取多视角图像，转换准备失败")
                return None
        except Exception as e:
            error_str = str(e)
            if "IOLoop" in error_str or "already running" in error_str:
                logger.error(f"  获取多视角图像失败（IOLoop死锁）: {e}，转换准备失败")
                return None
            else:
                logger.error(f"  获取多视角图像失败: {e}，转换准备失败")
                return None
        
        # 检测所有视角，选择最佳视角
        best_detection = None
        best_view = None
        best_confidence = 0.0
        best_area_ratio = 0.0
        
        view_priority = ['front', 'left', 'right']  # 优先级顺序
        
        for view_name in view_priority:
            image = all_images.get(view_name)
            if image is None:
                logger.debug(f"  {view_name}视角图像为空，跳过")
                continue
            
            try:
                # 使用DetectorFacade检测
                detection_result = detector_facade.detect(
                    image=image,
                    semantic_target=semantic_target,
                    custom_texts=custom_texts or [semantic_target.replace('_', ' ')],
                    task="coarse",
                    mode="yolo_only"
                )
                
                detections = detection_result.get('bbox_list', []) if detection_result else []
                if detections:
                    # 选择置信度最高的检测
                    detection = max(detections, key=lambda d: d.get('confidence', 0))
                    confidence = detection.get('confidence', 0)
                    
                    # 计算bbox面积比例
                    bbox = detection.get('bbox', detection.get('bbox_xyxy', []))
                    if len(bbox) >= 4:
                        image_area = image.shape[0] * image.shape[1]
                        bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        area_ratio = bbox_area / image_area
                    else:
                        area_ratio = 0.0
                    
                    # 🔥 P0修复：只要检测到目标就记录，不要求area_ratio >= 0.0003
                    # 计算质量分数（置信度 + 面积比例）
                    quality = confidence * 0.6 + area_ratio * 0.4
                    
                    # 只要检测到目标，就考虑作为best_detection（不要求area_ratio阈值）
                    # 但至少要有一点面积（避免误检）
                    if area_ratio > 1e-6:  # 最小面积阈值（非常宽松）
                        if quality > (best_confidence * 0.6 + best_area_ratio * 0.4):
                            best_confidence = confidence
                            best_detection = detection
                            best_view = view_name
                            best_area_ratio = area_ratio
                        
                        logger.debug(f"  {view_name}视角: 置信度={confidence:.3f}, area_ratio={area_ratio:.6f}, 质量={quality:.3f}")
                    else:
                        logger.debug(f"  {view_name}视角: area_ratio={area_ratio:.6f} 太小（可能是误检），跳过")
            except Exception as e:
                logger.debug(f"  {view_name}视角检测异常: {e}")
                continue
        
        if not best_detection:
            logger.warning("  所有视角都未检测到目标，转换准备失败")
            return None
        
        logger.info(f"  ✓ 最佳视角: {best_view}, 置信度: {best_confidence:.3f}, area_ratio: {best_area_ratio:.6f}")
        
        # 4. 高度预调整（确保在合理范围10-20m）
        logger.info("  3. 高度预调整...")
        # 🔥 修复：B→C转换准备阶段保持原来的10-20m范围，不根据任务类型调整
        # 原因：B→C转换准备在搜索阶段也会被调用，此时目标是anchor（如car），不是最终目标（如tire）
        # 真正的高度调整应该在C阶段P0-1时根据任务类型进行
        target_height_range = (10.0, 20.0)  # 合理高度范围（保持原逻辑）
        
        if current_height > target_height_range[1]:
            # 当前高度 > 20m，降低到15m（B阶段高度）
            # 🔥 关键修复：使用MinimalAvoidance进行安全下降，而不是直接moveToZAsync
            # 原因：直接降低高度可能撞到障碍物（如建筑物、树木等）
            logger.info(f"  当前高度{current_height:.2f}m > 20m，安全下降到15m（使用避障）")
            logger.warning(f"  ⚠️ B→C转换准备：高度调整需要使用避障下降，但prepare_b_to_c_transition没有avoidance参数")
            logger.warning(f"  ⚠️ 临时方案：使用moveToZAsync，但速度较慢（1.0m/s）以减少碰撞风险")
            try:
                # 使用较慢的下降速度，减少碰撞风险
                safe_wait_future(api.client.moveToZAsync(-15.0, velocity=1.0), timeout_sec=8.0)
                time.sleep(0.3)
                # 🔥 关键修复：使用get_state_safe获取高度，避免IOLoop死锁
                state = api.get_state_safe(max_age_s=0.5)
                if state:
                    pos = state.kinematics_estimated.position
                    current_pos = (pos.x_val, pos.y_val, pos.z_val)
                    current_height = abs(current_pos[2])
                    logger.info(f"  ✓ 已调整到高度: {current_height:.2f}m（注意：未使用避障，可能存在碰撞风险）")
            except Exception as e:
                logger.warning(f"  高度调整失败: {e}，继续执行")
        elif current_height < target_height_range[0]:
            # 当前高度 < 10m，上升到15m
            logger.info(f"  当前高度{current_height:.2f}m < 10m，上升到15m")
            try:
                safe_wait_future(api.client.moveToZAsync(-15.0, velocity=2.0), timeout_sec=8.0)
                time.sleep(0.3)
                # 🔥 关键修复：使用get_state_safe获取高度，避免IOLoop死锁
                state = api.get_state_safe(max_age_s=0.5)
                if state:
                    pos = state.kinematics_estimated.position
                    current_pos = (pos.x_val, pos.y_val, pos.z_val)
                    current_height = abs(current_pos[2])
                    logger.info(f"  ✓ 已调整到高度: {current_height:.2f}m")
            except Exception as e:
                logger.warning(f"  高度调整失败: {e}，继续执行")
        else:
            logger.info(f"  当前高度{current_height:.2f}m在合理范围[10-20m]，无需调整")
        
        # 5. 构建转换状态
        bbox = best_detection.get('bbox', best_detection.get('bbox_xyxy', []))
        
        transition_state = BToCTransitionState(
            target_bbox=bbox,
            best_view=best_view,
            target_position_estimate=target_position_estimate,
            detection_confidence=best_confidence,
            area_ratio=best_area_ratio,
            current_position=current_pos,
            current_yaw=current_yaw,
            current_height=current_height,
            semantic_target=semantic_target,
            task_description=task_description,
            custom_texts=custom_texts or [semantic_target.replace('_', ' ')]
        )
        
        logger.info("  ✓ B→C转换准备完成")
        logger.info(f"    最佳视角: {best_view}")
        logger.info(f"    检测置信度: {best_confidence:.3f}")
        logger.info(f"    area_ratio: {best_area_ratio:.6f}")
        logger.info(f"    当前高度: {current_height:.2f}m")
        
        return transition_state
        
    except Exception as e:
        logger.error(f"  B→C转换准备失败: {e}")
        import traceback
        logger.exception("详细错误信息")
        return None
