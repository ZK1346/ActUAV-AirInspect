"""
视觉-语言模型（VLM）客户端。

用途：飞行中结构化决策（抢断、绕行向量、取景微调）、在线/离线评测调用封装。
优先 DashScope SDK；离线审计见 utils/check_images_quality.py。
"""

import json
import base64
import os
import re
import threading
import time
from typing import Dict, Optional, List, Tuple, Callable, Any
from io import BytesIO
import numpy as np
import cv2
from utils.logger import get_logger

# 尝试导入DashScope SDK（官方推荐，优先级最高）
try:
    import dashscope
    from dashscope import MultiModalConversation
    HAS_DASHSCOPE = True
except ImportError:
    HAS_DASHSCOPE = False

# 尝试导入OpenAI客户端（备选方案）
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

logger = get_logger()


class VLMClient:
    """
    视觉-语言模型客户端（使用 qwen-vl-max）
    
    核心原则：VLM是决策器，不是控制器
    - VLM负责：语义判断、任务完成判断、视角质量评估
    - 控制系统负责：视觉伺服、位置控制、轨迹规划
    """
    
    def __init__(self, api_key: Optional[str] = None, 
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 use_dashscope_sdk: bool = True):
        """
        初始化VLM客户端
        
        优先使用 DashScope SDK（官方推荐），如果不可用则回退到 OpenAI 兼容模式
        
        Args:
            api_key: 千问API密钥（如果为None，将从环境变量获取）
            base_url: API基础URL（仅用于OpenAI兼容模式，DashScope SDK不需要）
            model: 模型名称（qwen-vl-max, qwen-vl-turbo, qwen-vl-plus等）
                  如果为None，将从环境变量VLM_MODEL读取，默认使用qwen-vl-plus（平衡速度和准确性）
            use_dashscope_sdk: 是否优先使用DashScope SDK（默认True）
        """
        # 🔥 模型选择：优先环境变量，其次参数，最后默认值
        if model is None:
            model = os.getenv("VLM_MODEL", "qwen-vl-plus")  # 默认使用qwen-vl-plus（平衡速度和准确性）
        self.model = model
        # 检查可用的调用方式
        if use_dashscope_sdk and HAS_DASHSCOPE:
            self.use_dashscope = True
            logger.info("✓ 使用 DashScope SDK（官方推荐）")
        elif HAS_OPENAI:
            self.use_dashscope = False
            logger.info("✓ 使用 OpenAI 兼容模式（DashScope SDK不可用）")
        else:
            raise ImportError(
                "未找到可用的VLM调用方式。请安装以下之一：\n"
                "  1. DashScope SDK（推荐）: pip install dashscope\n"
                "  2. OpenAI 兼容模式: pip install openai"
            )
        
        # 获取API密钥（优先级：参数 > 环境变量 > 配置文件）
        if not api_key:
            # 优先使用 DASHSCOPE_API_KEY（官方推荐）
            api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            # 回退到 QWEN_VLM_API_KEY
            api_key = os.getenv("QWEN_VLM_API_KEY")
        if not api_key:
            # 回退到 QWEN_API_KEY（兼容旧配置）
            api_key = os.getenv("QWEN_API_KEY")
        
        # 如果环境变量都没有，尝试从配置文件读取（最后回退）
        if not api_key:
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
                        logger.info("✓ 从配置文件读取VLM API密钥")
                    else:
                        # 回退到llm配置（兼容旧配置）
                        llm_config = config.get('llm', {})
                        if llm_config and 'qwen_api_key' in llm_config:
                            api_key = llm_config['qwen_api_key']
                            logger.info("✓ 从配置文件读取LLM API密钥（用于VLM）")
            except Exception as e:
                logger.debug(f"从配置文件读取API密钥失败: {e}")
        
        if not api_key:
            raise ValueError("千问API密钥未配置。请设置环境变量 DASHSCOPE_API_KEY、QWEN_VLM_API_KEY 或 QWEN_API_KEY，或在 mission_config.json 中配置")
        
        # 清理API密钥（去除首尾空格）
        self.api_key = api_key.strip()
        # self.model 已在上面设置
        
        # 根据选择的调用方式初始化
        if self.use_dashscope:
            # DashScope SDK：设置API密钥（全局设置）
            dashscope.api_key = self.api_key
            self.base_url = None  # DashScope SDK不需要base_url
            logger.info(f"✓ VLM客户端初始化成功（使用DashScope SDK，model={self.model}）")
            logger.debug(f"API密钥已设置: {self.api_key[:10]}...{self.api_key[-5:]}")
        else:
            # OpenAI兼容模式：初始化客户端
            self.base_url = base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1"
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            logger.info(f"✓ VLM客户端初始化成功（使用OpenAI兼容模式，base_url={self.base_url}）")

        self.heartbeat_callback: Optional[Callable[[], None]] = None

    def _encode_image(self, image: np.ndarray) -> str:
        """
        将图像编码为base64字符串
        
        Args:
            image: RGB图像 (H, W, 3)
        
        Returns:
            base64编码的字符串
        """
        # 确保是RGB格式
        if len(image.shape) == 3 and image.shape[2] == 3:
            # 如果是BGR，转换为RGB
            if image.dtype == np.uint8:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
        else:
            image_rgb = image
        
        # 转换为JPEG格式
        _, buffer = cv2.imencode('.jpg', image_rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        return image_base64
    
    def _build_messages_dashscope(self, images: Dict[str, np.ndarray], prompt: str) -> List[Dict]:
        """
        构建多模态消息（DashScope SDK格式）
        
        Args:
            images: 图像字典，key为视角名称（如"front", "left"），value为图像
            prompt: 文本提示词
        
        Returns:
            消息列表（DashScope格式）
        """
        content = []
        
        # 添加图像内容（DashScope格式：image + base64）
        for view_name, image in images.items():
            if image is not None and image.size > 0:
                image_base64 = self._encode_image(image)
                content.append({
                    "image": f"data:image/jpeg;base64,{image_base64}"
                })
        
        # 添加文本内容
        content.append({
            "text": prompt
        })
        
        messages = [{
            "role": "user",
            "content": content
        }]
        
        return messages
    
    def _build_messages_openai(self, images: Dict[str, np.ndarray], prompt: str) -> List[Dict]:
        """
        构建多模态消息（OpenAI兼容格式）
        
        Args:
            images: 图像字典，key为视角名称（如"front", "left"），value为图像
            prompt: 文本提示词
        
        Returns:
            消息列表（OpenAI格式）
        """
        content = []
        
        # 添加图像内容（OpenAI格式：image_url）
        for view_name, image in images.items():
            if image is not None and image.size > 0:
                image_base64 = self._encode_image(image)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_base64}"
                    }
                })
        
        # 添加文本内容
        content.append({
            "type": "text",
            "text": prompt
        })
        
        messages = [{
            "role": "user",
            "content": content
        }]
        
        return messages
    
    def _call_vlm_core(self, images: Dict[str, np.ndarray], prompt: str, temperature: float) -> str:
        if self.use_dashscope:
            return self._call_vlm_dashscope(images, prompt, temperature, max_retries=3)
        return self._call_vlm_openai(images, prompt, temperature)

    def call_vlm(self, 
                 images: Dict[str, np.ndarray],
                 prompt: str,
                 temperature: float = 0.3) -> str:
        """
        调用VLM API
        
        优先使用 DashScope SDK，如果不可用则使用 OpenAI 兼容模式
        
        Args:
            images: 图像字典，key为视角名称，value为图像数组
            prompt: 文本提示词
            temperature: 温度参数（0-1，越低越确定）
        
        Returns:
            API返回的文本内容
        """
        hb = self.heartbeat_callback
        if hb is None:
            try:
                return self._call_vlm_core(images, prompt, temperature)
            except Exception as e:
                self._log_vlm_error(e)
                raise

        holder: Dict[str, Any] = {"r": None, "e": None}

        def _worker() -> None:
            try:
                holder["r"] = self._call_vlm_core(images, prompt, temperature)
            except Exception as ex:
                holder["e"] = ex

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        while th.is_alive():
            try:
                hb()
            except Exception:
                pass
            time.sleep(0.2)
        if holder["e"] is not None:
            self._log_vlm_error(holder["e"])
            raise holder["e"]
        return str(holder["r"] if holder["r"] is not None else "")

    def _log_vlm_error(self, e: Exception) -> None:
        try:
            error_msg = str(e)
            if "401" in error_msg or "Unauthorized" in error_msg:
                logger.error(f"VLM API认证失败（401 Unauthorized）")
                logger.error(f"请检查API密钥是否正确：")
                logger.error(f"  1. 环境变量: DASHSCOPE_API_KEY（推荐）、QWEN_VLM_API_KEY 或 QWEN_API_KEY")
                logger.error(f"  2. 配置文件: mission_config.json 中的 vlm.qwen_api_key 或 llm.qwen_api_key")
                logger.error(f"  3. 当前使用的密钥前缀: {self.api_key[:10]}...{self.api_key[-5:] if len(self.api_key) > 15 else 'N/A'}")
                logger.error(f"  4. 运行 python check_vlm_api.py 验证API连接")
            else:
                logger.error(f"VLM API调用失败: {e}")
        except Exception:
            logger.error("VLM API调用失败")

    def _call_vlm_dashscope(self, 
                            images: Dict[str, np.ndarray],
                            prompt: str,
                            temperature: float = 0.3,
                            max_retries: int = 3,
                            retry_delay: float = 1.0) -> str:
        """
        使用 DashScope SDK 调用VLM API（带重试机制）
        
        Args:
            images: 图像字典
            prompt: 文本提示词
            temperature: 温度参数
            max_retries: 最大重试次数（默认3次）
            retry_delay: 重试延迟（秒，默认1.0秒）
        
        Returns:
            API返回的文本内容
        """
        if not HAS_DASHSCOPE:
            raise ImportError("dashscope模块未安装，请运行: pip install dashscope")
        
        messages = self._build_messages_dashscope(images, prompt)
        
        # 调用 DashScope SDK（带重试机制）
        # 注意：DashScope SDK使用全局设置的api_key，不需要在call中传递api_key参数
        # 但为了确保使用正确的密钥，我们再次设置（防止多实例冲突）
        dashscope.api_key = self.api_key
        
        last_error = None
        for retry in range(max_retries):
            try:
                # 🔥 添加timeout参数（根据模型选择不同的超时时间）
                timeout_map = {
                    "qwen-vl-turbo": 10.0,
                    "qwen-vl-plus": 15.0,
                    "qwen-vl-max": 30.0,
                    "qwen-vl-max-latest": 30.0,
                    "qwen3-vl-plus": 15.0,
                    "qwen3.7-max": 45.0,
                }
                timeout = timeout_map.get(self.model, 20.0)  # 默认20秒
                # 未显式登记的 *-max / qwen3* 系列给更长超时
                if timeout == 20.0 and (
                    self.model.endswith("-max")
                    or self.model.endswith("-max-latest")
                    or "qwen3" in self.model.lower()
                ):
                    timeout = 30.0
                
                response = MultiModalConversation.call(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    stream=False,  # 非流式调用，简化处理
                    timeout=timeout  # 🔥 添加超时参数
                )
                # 调用成功，跳出重试循环
                break
            except Exception as e:
                last_error = e
                error_msg = str(e).lower()
                
                # 检查是否是网络错误（DNS解析失败、连接超时等）
                is_network_error = any(keyword in error_msg for keyword in [
                    "name resolution", "dns", "connection", "timeout", "network",
                    "failed to resolve", "temporary failure", "max retries exceeded"
                ])
                
                # 检查是否是API密钥问题
                is_auth_error = any(keyword in error_msg for keyword in [
                    "401", "unauthorized", "invalid", "api"
                ])
                
                if is_auth_error:
                    # API密钥问题，不重试
                    logger.error(f"DashScope API调用失败，可能是API密钥问题")
                    logger.error(f"当前使用的密钥前缀: {self.api_key[:10]}...{self.api_key[-5:] if len(self.api_key) > 15 else 'N/A'}")
                    logger.error(f"请检查密钥是否正确: {self.api_key}")
                    raise
                elif is_network_error and retry < max_retries - 1:
                    # 网络错误，重试
                    logger.warning(f"VLM API调用网络错误（重试 {retry + 1}/{max_retries}）: {e}")
                    import time
                    time.sleep(retry_delay * (retry + 1))  # 指数退避
                    continue
                else:
                    # 其他错误或已达到最大重试次数
                    if retry < max_retries - 1:
                        logger.warning(f"VLM API调用失败（重试 {retry + 1}/{max_retries}）: {e}")
                        import time
                        time.sleep(retry_delay * (retry + 1))
                    else:
                        logger.error(f"VLM API调用失败（已达到最大重试次数 {max_retries}）: {e}")
                        raise
        
        # 如果所有重试都失败，抛出最后一个错误
        if last_error:
            raise last_error
        
        # 解析响应（DashScope格式）
        # DashScope SDK返回的是Response对象，需要检查status_code
        if response and hasattr(response, 'status_code') and response.status_code == 200:
            if hasattr(response, 'output') and response.output:
                if hasattr(response.output, 'choices') and len(response.output.choices) > 0:
                    message = response.output.choices[0].message
                    # DashScope返回的content可能是列表或字符串
                    if hasattr(message, 'content'):
                        content = message.content
                        if isinstance(content, list):
                            # 如果是列表，提取文本部分
                            text_parts = []
                            for item in content:
                                if isinstance(item, dict) and "text" in item:
                                    text_parts.append(item["text"])
                                elif isinstance(item, str):
                                    text_parts.append(item)
                            return "".join(text_parts)
                        elif isinstance(content, str):
                            return content
                        else:
                            return str(content) if content else ""
        
        # 如果响应格式不符合预期，记录详细信息
        logger.error(f"VLM API响应格式异常")
        logger.error(f"响应类型: {type(response)}")
        if hasattr(response, 'status_code'):
            logger.error(f"状态码: {response.status_code}")
        if hasattr(response, 'message'):
            logger.error(f"错误消息: {response.message}")
        logger.error(f"完整响应: {response}")
        return ""
    
    def _call_vlm_openai(self, 
                        images: Dict[str, np.ndarray],
                        prompt: str,
                        temperature: float = 0.3) -> str:
        """
        使用 OpenAI 兼容模式调用VLM API
        
        Args:
            images: 图像字典
            prompt: 文本提示词
            temperature: 温度参数
        
        Returns:
            API返回的文本内容
        """
        if not HAS_OPENAI:
            raise ImportError("openai模块未安装，请运行: pip install openai")
        
        messages = self._build_messages_openai(images, prompt)
        
        # 使用OpenAI兼容模式调用
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature
        )
        
        # 解析响应（OpenAI格式）
        if completion.choices and len(completion.choices) > 0:
            content = completion.choices[0].message.content
            return content if content else ""
        
        logger.error(f"VLM API响应格式异常: {completion}")
        return ""

    def _parse_json_object_from_text(self, text: str) -> Optional[Dict]:
        from modules.llm.eval_judge_prompts import extract_json_object
        return extract_json_object(text)

    def call_vlm_for_spatial_vector(self, image_bgr: np.ndarray, relation_text: str) -> Dict:
        """
        结构化：空间绕行/越过参照物的三维增量向量（NED 米，由模型主观估计）。
        解析失败时返回零向量，由上层决定是否改用机头前推等回退（避免伪造 10m）。
        """
        from modules.llm.eval_judge_prompts import build_spatial_vector_prompt

        default = {"action": "bypass", "vector_x": 0.0, "vector_y": 0.0, "vector_z": 0.0, "reasoning": ""}
        prompt = build_spatial_vector_prompt(relation_text)
        try:
            raw = self.call_vlm({"front": image_bgr}, prompt, temperature=0.2)
            obj = self._parse_json_object_from_text(raw)
            if not isinstance(obj, dict):
                return dict(default)
            out = dict(default)
            out["reasoning"] = str(obj.get("reasoning", obj.get("reason", "")))
            out["action"] = str(obj.get("action", "bypass"))
            out["vector_x"] = float(obj.get("vector_x", default["vector_x"]))
            out["vector_y"] = float(obj.get("vector_y", default["vector_y"]))
            out["vector_z"] = float(obj.get("vector_z", default["vector_z"]))
            return out
        except Exception as e:
            logger.warning("call_vlm_for_spatial_vector 失败，使用兜底: %s", e)
            return dict(default)

    def call_vlm_for_micro_adjust(self, image_bgr: np.ndarray, target_evidence: str) -> Dict:
        """结构化：证据取景微调（偏航/平移/下降）。"""
        from modules.llm.eval_judge_prompts import build_micro_adjust_prompt

        default = {"adjust": "pass", "distance": 0.0, "reasoning": ""}
        prompt = build_micro_adjust_prompt(target_evidence)
        try:
            raw = self.call_vlm({"front": image_bgr}, prompt, temperature=0.2)
            obj = self._parse_json_object_from_text(raw)
            if not isinstance(obj, dict):
                return dict(default)
            out = dict(default)
            out["reasoning"] = str(obj.get("reasoning", obj.get("reason", "")))
            adj = str(obj.get("adjust", "pass")).strip().lower()
            if adj not in ("move_left", "move_right", "move_forward", "move_backward", "descend", "pass"):
                adj = "pass"
            out["adjust"] = adj
            try:
                out["distance"] = float(obj.get("distance", 1.5))
            except (TypeError, ValueError):
                out["distance"] = 1.5
            return out
        except Exception as e:
            logger.warning("call_vlm_for_micro_adjust 失败，使用兜底: %s", e)
            return dict(default)

    def call_vlm_semantic_takeover(self, image_bgr: np.ndarray, target_desc: str) -> Dict:
        """YOLO 连续无信息增益时的 VLM 统帅动作（结构化 JSON，reasoning 在前）。"""
        from modules.llm.eval_judge_prompts import (
            build_semantic_takeover_prompt,
            parse_semantic_takeover_json,
        )

        prompt = build_semantic_takeover_prompt(target_desc)
        try:
            raw = self.call_vlm({"front": image_bgr}, prompt, temperature=0.1)
            return parse_semantic_takeover_json(raw)
        except Exception as e:
            logger.warning("call_vlm_semantic_takeover 失败，使用兜底: %s", e)
            return {"reasoning": "", "action": "move_backward", "distance": 2.0}
