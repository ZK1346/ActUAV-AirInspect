"""
C阶段模块 - 简化模块化实现

基于draft.py简化版本，应用所有8个修补点

模块结构：
- types: 数据类型定义
- utils: 工具函数
- controller: CStageController（控制接口）
- detector: Detector（检测接口）
- stage_c0: C0阶段（粗定位）
- stage_c1: C1阶段（精对齐）
- stage_c2: C2阶段（主动搜索）
- stage_c3: C3阶段（检视拍照）
- manager: CStageManager（状态机管理器）
"""

from .types import (
    CStageState,
    C0Config,
    C1Config,
    C2Config,
    C3Config,
    CStageConfig,
    StageContext,
    StageResult,
)
from .controller import CStageController
from .detector import Detector
from .detector_adapter import DetectorFacadeAdapter
from .stage_c0 import C0Stage
from .stage_c1 import C1Stage
from .stage_c2 import C2Stage
from .stage_c3 import C3Stage
from .manager import CStageManager

__all__ = [
    # 数据类型
    "CStageState",
    "C0Config",
    "C1Config",
    "C2Config",
    "C3Config",
    "CStageConfig",
    "StageContext",
    "StageResult",
    # 控制器和检测器
    "CStageController",
    "Detector",
    "DetectorFacadeAdapter",
    # 阶段
    "C0Stage",
    "C1Stage",
    "C2Stage",
    "C3Stage",
    # 管理器
    "CStageManager",
]
