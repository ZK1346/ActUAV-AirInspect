"""
C阶段检测器接口

应用修补点：
- 修补点5：Detector职责明确（Stage抓图，Detector只做inference）
"""

from typing import Optional, Dict
from concurrent.futures import Future
import numpy as np


class Detector:
    """
    检测器接口
    
    P0-4修复：Detector负责一次抓图+推理，Stage禁止直接get_rgb_image
    - Stage只调用detect_from_camera(camera, ...)，detector内部完成抓图+推理
    - Detector返回结果中包含图像/ROI（供VLM使用）
    - 保证一tick一帧，避免重复抓图/IOloop死锁
    """
    
    def detect_from_camera(self, controller, camera: str, semantic_target: str, roi: Optional[np.ndarray] = None) -> Optional[Dict]:
        """
        从相机检测（一次抓图+推理）
        
        P0-4修复：Stage禁止直接get_rgb_image，统一走detector一次抓图
        
        Args:
            controller: CStageController实例（用于抓图）
            camera: 相机名称
            semantic_target: 语义目标
            roi: 可选的ROI图像（如果提供，直接检测ROI，不抓图）
        
        Returns:
            detection: dict or None
            {
                'bbox': [x1, y1, x2, y2],  # 全图坐标（如果roi提供，需要转换）
                'bbox_space': 'img'|'roi',  # bbox坐标系标记
                'confidence': float,
                'area_ratio': float,
                'view': str,
                '_img': np.ndarray,  # 保存当帧图像（供VLM用）
                '_roi': np.ndarray,  # 保存ROI（供VLM用）
                'source': 'yolo'
            }
        """
        # 子类实现具体检测逻辑
        raise NotImplementedError
    
    def yolo_detect(self, image: np.ndarray, semantic_target: str, view: str) -> Optional[Dict]:
        """
        YOLO检测（只做inference，不抓图）
        
        修补点5：Stage抓图，Detector只做inference
        
        Args:
            image: 输入图像（由Stage提供）
            semantic_target: 语义目标
            view: 视角名称
        
        Returns:
            detection: dict or None
            {
                'bbox': [x1, y1, x2, y2],
                'confidence': float,
                'area_ratio': float,
                'view': str,
                '_img': np.ndarray,  # 保存当帧图像（供VLM用）
                '_roi': np.ndarray,  # 保存ROI（供VLM用）
                'source': 'yolo'
            }
        """
        # 子类实现具体检测逻辑
        raise NotImplementedError
    
    def vlm_verify_async(self, roi_or_img: np.ndarray, prompt: str) -> Future:
        """
        异步VLM验证
        
        Args:
            roi_or_img: ROI或完整图像
            prompt: VLM提示词
        
        Returns:
            Future: 异步结果
        """
        # 子类实现具体VLM验证逻辑
        raise NotImplementedError
