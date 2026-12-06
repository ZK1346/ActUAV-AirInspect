"""
千问API客户端
调用阿里云通义千问API进行自然语言理解
"""

import json
import base64
import re
from typing import Dict, Optional, List
from utils.logger import get_logger
from utils.exceptions import ConfigurationError
from modules.llm.prompts.nl_parse_task import (
    build_nl_parse_task_prompt,
    parse_llm_json_task_response,
)

# 尝试导入requests，如果没有则使用模拟模式
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logger = get_logger()


class QwenClient:
    """千问API客户端"""
    
    def __init__(self, api_key: str, base_url: str = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"):
        """
        初始化千问客户端
        
        Args:
            api_key: 千问API密钥
            base_url: API基础URL（默认使用通义千问）
        """
        self.api_key = api_key
        self.base_url = base_url
        if not api_key:
            raise ConfigurationError("千问API密钥未配置")
    
    def call_api(
        self,
        prompt: str,
        model: str = "qwen-turbo",
        temperature: float = 0.3,
        timeout: int = 30,
    ) -> str:
        """
        调用千问API
        
        Args:
            prompt: 输入提示词
            model: 模型名称（qwen-turbo, qwen-plus, qwen-max等）
            temperature: 温度参数（0-1，越低越确定）
            timeout: HTTP 超时秒数
        
        Returns:
            API返回的文本内容
        """
        if not HAS_REQUESTS:
            raise ImportError("requests模块未安装，请运行: pip install requests")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            },
            "parameters": {
                "temperature": temperature,
                "result_format": "message"  # 返回消息格式
            }
        }
        
        try:
            response = requests.post(
                self.base_url, headers=headers, json=data, timeout=timeout
            )
            response.raise_for_status()
            
            result = response.json()
            
            # 解析响应
            if "output" in result and "choices" in result["output"]:
                if len(result["output"]["choices"]) > 0:
                    content = result["output"]["choices"][0]["message"]["content"]
                    return content
            
            logger.error(f"千问API响应格式异常: {result}")
            return ""
        
        except requests.exceptions.RequestException as e:
            logger.error(f"千问API调用失败: {e}")
            raise
        except Exception as e:
            logger.error(f"千问API解析失败: {e}")
            raise

    @staticmethod
    def _encode_image_to_base64(image_bgr) -> str:
        import cv2

        ok, buffer = cv2.imencode(".jpg", image_bgr)
        if not ok:
            raise ValueError("图像编码失败")
        return base64.b64encode(buffer).decode("utf-8")

    def call_vlm_multi_image(
        self,
        images_bgr_list: List,
        prompt: str,
        model: str = "qwen-vl-plus",
        temperature: float = 0.1,
    ) -> str:
        """
        支持 1~N 张图片同时输入的 VLM 调用（DashScope 兼容格式）。
        """
        if not HAS_REQUESTS:
            raise ImportError("requests模块未安装，请运行: pip install requests")
        if not images_bgr_list:
            raise ValueError("images_bgr_list 不能为空")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        content_list = []
        for img in images_bgr_list:
            b64 = self._encode_image_to_base64(img)
            content_list.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        content_list.append({"type": "text", "text": prompt})

        data = {
            "model": model,
            "input": {"messages": [{"role": "user", "content": content_list}]},
            "parameters": {"temperature": temperature, "result_format": "message"},
        }

        try:
            response = requests.post(self.base_url, headers=headers, json=data, timeout=60)
            response.raise_for_status()
            result = response.json()
            if "output" in result and "choices" in result["output"] and len(result["output"]["choices"]) > 0:
                return result["output"]["choices"][0]["message"]["content"]
            logger.error(f"千问多图API响应格式异常: {result}")
            return ""
        except requests.exceptions.RequestException as e:
            logger.error(f"千问多图API调用失败: {e}")
            raise
        except Exception as e:
            logger.error(f"千问多图API解析失败: {e}")
            raise
    
    def parse_natural_language_task(self, user_input: str) -> Dict:
        """
        解析自然语言任务
        
        Args:
            user_input: 用户自然语言输入
        
        Returns:
            解析后的任务结构
        """
        prompt = build_nl_parse_task_prompt(user_input)

        try:
            raw = self.call_api(prompt, model="qwen-turbo", temperature=0.3)
            task_data, cleaned = parse_llm_json_task_response(raw)
            if task_data is not None:
                logger.info(
                    f"成功解析自然语言任务: {task_data.get('task_type', 'unknown')}"
                )
                return task_data
            logger.error(f"JSON解析失败, 响应: {cleaned[:200]}")
            return {
                "task_type": "navigation",
                "sub_tasks": [],
                "estimated_goal_points": [],
            }
        except Exception as e:
            logger.error(f"解析自然语言任务失败: {e}")
            raise

    def call_vlm_semantic_takeover(self, image_bgr, target_desc: str) -> Dict:
        """YOLO 连续丢失目标时，VLM 统帅介入指导方向。"""
        from modules.llm.eval_judge_prompts import (
            build_semantic_takeover_prompt,
            parse_semantic_takeover_json,
        )

        fallback = {"action": "move_backward", "distance": 2.0, "reasoning": ""}
        prompt = build_semantic_takeover_prompt(str(target_desc or "target"))
        try:
            if image_bgr is None:
                return dict(fallback)
            raw = self.call_vlm_multi_image([image_bgr], prompt, model="qwen-vl-plus", temperature=0.1)
            return parse_semantic_takeover_json(raw)
        except Exception as e:
            logger.warning("call_vlm_semantic_takeover 失败，使用兜底: %s", e)
            return dict(fallback)

