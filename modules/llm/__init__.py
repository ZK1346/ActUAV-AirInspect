"""
大模型接口模块
支持自然语言任务解析、语义理解、视觉-语言模型
"""

from .qwen_client import QwenClient
from .task_parser import TaskParser
from .semantic_planner import SemanticPlanner

# 尝试导入VLM客户端（可选）
try:
    from .vlm_client import VLMClient
    HAS_VLM = True
except ImportError:
    HAS_VLM = False
    VLMClient = None

__all__ = [
    'QwenClient',
    'TaskParser',
    'SemanticPlanner',
]

if HAS_VLM:
    __all__.append('VLMClient')

