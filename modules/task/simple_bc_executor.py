"""
简单BC执行器
直接从B-C衔接开始，跳过复杂的A阶段导航
适用于近距离（<5m）精确视觉伺服任务
"""

import time
from typing import Optional, Tuple, Dict, Any
from utils.logger import get_logger
from modules.vision.c_stage import CStageController, CStageConfig, CStageManager, DetectorFacadeAdapter

logger = get_logger()


class SimpleBCExecutor:
    """简单BC执行器：直接从近距离视觉伺服开始"""

    def __init__(self, api, detector_facade):
        """
        初始化简单BC执行器

        Args:
            api: AirSim API实例
            detector_facade: 检测器facade
        """
        self.api = api
        self.detector_facade = detector_facade

        # 初始化C阶段组件
        self.controller = CStageController(
            api=self.api,
            owner="SimpleBCExecutor",
            lease_ttl_s=300.0
        )

        # 创建C阶段配置（近距离优化）
        self.config = CStageConfig()
        self.config.max_total_timeout = 60.0  # 60秒超时
        self.config.c0_timeout = 15.0         # C0阶段15秒
        self.config.c1_timeout = 20.0         # C1阶段20秒
        self.config.c2_timeout = 25.0         # C2阶段25秒

    def execute_nearby_inspection(self,
                                 semantic_target: str,
                                 evidence_target: str,
                                 task_intent: str,
                                 vlm_question: Optional[str] = None,
                                 expected_value: Optional[str] = None,
                                 answer_type: Optional[str] = None,
                                 initial_distance: float = 3.0,
                                 target_height: Optional[float] = None) -> Dict[str, Any]:
        """
        执行近距离检查任务
        假设无人机已经距离目标很近（<5m），直接开始C阶段视觉伺服

        Args:
            semantic_target: 目标整体（如"car"）
            evidence_target: 检查目标（如"tire", "license_plate"）
            task_intent: 任务意图（如"check_tire_leaking"）
            vlm_question: VLM问题（如"轮胎是否漏气"）
            expected_value: 期望值
            answer_type: 答案类型
            initial_distance: 初始距离估计（米）
            target_height: 目标高度（米），可选

        Returns:
            执行结果字典
        """
        logger.info("=" * 60)
        logger.info("🚀 简单BC执行器：近距离视觉伺服开始")
        logger.info(f"   目标整体: {semantic_target}")
        logger.info(f"   检查目标: {evidence_target}")
        logger.info(f"   任务意图: {task_intent}")
        logger.info(f"   初始距离: {initial_distance}m")
        logger.info("=" * 60)

        try:
            # 步骤1：创建检测器适配器
            detector_adapter = DetectorFacadeAdapter(
                detector_facade=self.detector_facade,
                semantic_target=semantic_target,
                custom_texts=[semantic_target]  # 简化yolo查询
            )

            # 步骤2：创建C阶段管理器
            manager = CStageManager(
                controller=self.controller,
                detector=detector_adapter,
                config=self.config
            )

            # 步骤3：准备初始状态（可选）
            initial_state = None
            if target_height:
                # 如果知道目标高度，可以设置初始高度
                from modules.vision.c_stage.types import CStageState
                initial_state = CStageState()
                # 可以在这里设置一些初始参数
                pass

            # 步骤4：执行C阶段
            logger.info("🎯 开始C阶段视觉伺服...")
            start_time = time.time()

            success = manager.run(
                semantic_target=semantic_target,
                b_phase_target_pos=None,  # 近距离不需要精确位置
                initial_state=initial_state,
                evidence_target=evidence_target,
                task_intent=task_intent,
                vlm_question=vlm_question,
                expected_value=expected_value,
                answer_type=answer_type
            )

            execution_time = time.time() - start_time

            # 步骤5：返回结果
            result = {
                "success": success,
                "execution_time": execution_time,
                "semantic_target": semantic_target,
                "evidence_target": evidence_target,
                "task_intent": task_intent,
                "initial_distance": initial_distance,
                "error": None
            }

            if success:
                logger.info(f"✅ 近距离视觉伺服成功完成，耗时{execution_time:.1f}秒")

                # 获取最终结果（如果有）
                if hasattr(manager, 'get_final_result'):
                    final_result = manager.get_final_result()
                    result.update(final_result)

            else:
                logger.warning(f"❌ 近距离视觉伺服失败，耗时{execution_time:.1f}秒")
                result["error"] = "C阶段执行失败"

            return result

        except Exception as e:
            logger.error(f"❌ 简单BC执行器异常: {e}")
            return {
                "success": False,
                "execution_time": 0.0,
                "semantic_target": semantic_target,
                "evidence_target": evidence_target,
                "task_intent": task_intent,
                "error": str(e)
            }

    def execute_tire_inspection(self,
                               car_color: Optional[str] = None,
                               tire_position: str = "rear",
                               vlm_question: str = "后轮胎是否漏气？",
                               expected_value: str = "no") -> Dict[str, Any]:
        """
        执行轮胎检查任务的便捷方法

        Args:
            car_color: 汽车颜色（如"red"）
            tire_position: 轮胎位置（"front", "rear", "left", "right"）
            vlm_question: VLM问题
            expected_value: 期望答案

        Returns:
            执行结果
        """
        # 构造semantic_target
        semantic_target = "car"
        if car_color:
            semantic_target = f"{car_color}_car"

        # 构造evidence_target
        evidence_target = f"{tire_position}_tire"

        # 构造task_intent
        task_intent = f"check_{tire_position}_tire_leaking"

        return self.execute_nearby_inspection(
            semantic_target=semantic_target,
            evidence_target=evidence_target,
            task_intent=task_intent,
            vlm_question=vlm_question,
            expected_value=expected_value,
            answer_type="binary",
            initial_distance=3.0
        )

    def execute_license_plate_check(self,
                                   car_color: Optional[str] = None,
                                   expected_plate: Optional[str] = None) -> Dict[str, Any]:
        """
        执行车牌检查任务的便捷方法

        Args:
            car_color: 汽车颜色
            expected_plate: 期望的车牌号

        Returns:
            执行结果
        """
        # 构造semantic_target
        semantic_target = "car"
        if car_color:
            semantic_target = f"{car_color}_car"

        # 构造VLM问题
        if expected_plate:
            vlm_question = f"车牌号码是否是{expected_plate}？"
            expected_value = expected_plate
            answer_type = "text"
        else:
            vlm_question = "请识别车牌号码"
            expected_value = None
            answer_type = "text"

        return self.execute_nearby_inspection(
            semantic_target=semantic_target,
            evidence_target="license_plate",
            task_intent="read_license_plate",
            vlm_question=vlm_question,
            expected_value=expected_value,
            answer_type=answer_type,
            initial_distance=2.0,
            target_height=1.5  # 车牌通常在较低高度
        )