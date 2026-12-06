"""
VLM精细化目标检测器
使用VLM替代YOLO进行精细化目标识别（颜色、型号、车牌等）

用途：
- C阶段精细化目标检测和定位
- 替代YOLO的粗粒度检测
- 提供bbox和语义信息
"""

import json
import base64
import os
from typing import Dict, Optional, List, Tuple
import numpy as np
import cv2
from utils.logger import get_logger

# 尝试导入DashScope SDK
try:
    import dashscope
    from dashscope import MultiModalConversation
    HAS_DASHSCOPE = True
except ImportError:
    HAS_DASHSCOPE = False

logger = get_logger()


class VLMDetector:
    """
    VLM精细化目标检测器
    
    功能：
    1. 使用VLM进行精细化目标检测（颜色、型号、属性）
    2. 返回bbox和语义信息
    3. 替代YOLO的粗粒度检测
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "qwen-vl-max"):
        """
        初始化VLM检测器
        
        Args:
            api_key: VLM API密钥（如果为None，将从环境变量获取）
            model: 模型名称（qwen-vl-max, qwen-vl-turbo, qwen3-vl-plus等）
        """
        if not HAS_DASHSCOPE:
            raise ImportError("dashscope模块未安装，请运行: pip install dashscope")
        
        # 获取API密钥（优先级：参数 > 环境变量 > 配置文件）
        if not api_key:
            api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            api_key = os.getenv("QWEN_VLM_API_KEY")
        if not api_key:
            api_key = os.getenv("QWEN_API_KEY")
        
        # 如果环境变量都没有，尝试从配置文件读取
        if not api_key:
            try:
                import json
                from pathlib import Path
                config_path = Path('mission_config.json')
                if config_path.exists():
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config = json.load(f)
                    vlm_config = config.get('vlm', {})
                    if vlm_config and 'qwen_api_key' in vlm_config:
                        api_key = vlm_config['qwen_api_key']
                    else:
                        llm_config = config.get('llm', {})
                        if llm_config and 'qwen_api_key' in llm_config:
                            api_key = llm_config['qwen_api_key']
            except Exception as e:
                logger.debug(f"从配置文件读取API密钥失败: {e}")
        
        if not api_key:
            raise ValueError("VLM API密钥未配置")
        
        self.api_key = api_key.strip()
        self.model = model
        
        # 设置DashScope API密钥
        dashscope.api_key = self.api_key
        
        logger.info(f"✓ VLM检测器初始化成功（model={self.model}）")
    
    def _encode_image(self, image: np.ndarray) -> str:
        """将图像编码为base64字符串"""
        if len(image.shape) == 3 and image.shape[2] == 3:
            if image.dtype == np.uint8:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
        else:
            image_rgb = image
        
        _, buffer = cv2.imencode('.jpg', image_rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        return image_base64
    
    def detect_fine_grained(self, 
                            image: np.ndarray,
                            semantic_target: str,
                            task: str = "inspect") -> List[Dict]:
        """
        使用VLM进行精细化目标检测
        
        Args:
            image: RGB图像 (H, W, 3)
            semantic_target: 语义目标（如 "red_car", "license plate"）
            task: 任务描述（如 "inspect", "read license plate"）
        
        Returns:
            检测结果列表，每个结果包含：
            {
                'bbox': [x1, y1, x2, y2],
                'class_name': 'car',
                'confidence': 0.9,
                'attributes': {
                    'color': 'red',
                    'model': 'sedan',
                    'license_plate': 'ABC123'
                }
            }
        """
        try:
            # 构建VLM提示词
            # 🔥 Patch 1: 根据task参数区分"coarse"（整车框）和"inspect"（细节框）
            if task == "coarse":
                # 粗粒度检测：返回整车bbox，用于控制
                prompt = f"""You are an object detector for a drone navigation system.

Task: Detect the target object (coarse detection for navigation control)
Target: {semantic_target}

Analyze the image and detect the target object. Return the bounding box of the ENTIRE object (e.g., the whole car, not just the license plate).

Return JSON with:
{{
    "detections": [
        {{
            "bbox": [x1, y1, x2, y2],  // 归一化坐标 (0-1), bounding box of the ENTIRE object
            "class_name": "car",
            "confidence": 0.9,
            "matches_target": true  // 是否匹配语义目标
        }}
    ]
}}

Important:
- bbox coordinates should be normalized (0-1 range)
- Return the bounding box of the ENTIRE object (whole car, whole truck, etc.)
- Do NOT return small parts like license plates or windows
- Only return objects that match the semantic target

Return JSON only, no other text:"""
            else:
                # 精细化检测：返回细节bbox（如车牌），用于任务执行
                prompt = f"""You are a fine-grained object detector for a drone inspection system.

Task: {task}
Target: {semantic_target}

Analyze the image and detect the target object with fine-grained attributes.

Return JSON with:
{{
    "detections": [
        {{
            "bbox": [x1, y1, x2, y2],  // 归一化坐标 (0-1)
            "class_name": "car",
            "confidence": 0.9,
            "attributes": {{
                "color": "red",
                "model": "sedan",
                "license_plate": "ABC123",  // 如果可见
                "state": "parked"  // 如果可见
            }},
            "matches_target": true  // 是否匹配语义目标
        }}
    ]
}}

Important:
- bbox coordinates should be normalized (0-1 range)
- Only return objects that match the semantic target
- Extract fine-grained attributes (color, model, etc.)
- If license plate is visible, extract it

Return JSON only, no other text:"""
            
            # 编码图像
            image_base64 = self._encode_image(image)
            
            # 构建消息
            messages = [{
                "role": "user",
                "content": [
                    {
                        "image": f"data:image/jpeg;base64,{image_base64}"
                    },
                    {
                        "text": prompt
                    }
                ]
            }]
            
            # 调用VLM
            dashscope.api_key = self.api_key  # 确保使用正确的密钥
            response = MultiModalConversation.call(
                model=self.model,
                messages=messages,
                temperature=0.1,  # 低温度，更确定
                stream=False
            )
            
            # 解析响应
            if response and hasattr(response, 'status_code') and response.status_code == 200:
                if hasattr(response, 'output') and response.output:
                    if hasattr(response.output, 'choices') and len(response.output.choices) > 0:
                        message = response.output.choices[0].message
                        if hasattr(message, 'content'):
                            content = message.content
                            
                            # 提取文本内容
                            if isinstance(content, list):
                                text_parts = []
                                for item in content:
                                    if isinstance(item, dict) and "text" in item:
                                        text_parts.append(item["text"])
                                    elif isinstance(item, str):
                                        text_parts.append(item)
                                response_text = "".join(text_parts)
                            elif isinstance(content, str):
                                response_text = content
                            else:
                                response_text = str(content) if content else ""
                            
                            # 解析JSON
                            response_text = response_text.strip()
                            if "```json" in response_text:
                                response_text = response_text.split("```json")[1].split("```")[0]
                            elif "```" in response_text:
                                response_text = response_text.split("```")[1].split("```")[0]
                            response_text = response_text.strip()
                            
                            result = json.loads(response_text)
                            
                            # 转换bbox为像素坐标
                            detections = []
                            image_h, image_w = image.shape[:2]
                            
                            for det in result.get("detections", []):
                                if not det.get("matches_target", False):
                                    continue
                                
                                # 🔥 修复：使用稳健的bbox转换函数
                                bbox_raw = det.get("bbox", [0, 0, 1, 1])
                                
                                # 🔥 调试：打印原始bbox值（用于格式诊断）
                                logger.debug(f"[vlm_det_raw] bbox_raw={bbox_raw}, image_size=({image_w}, {image_h})")
                                
                                # 使用稳健转换函数
                                bbox_pixel, fmt = self._to_xyxy_pixels(bbox_raw, image_w, image_h)
                                logger.debug(f"[vlm_bbox] fmt={fmt}, raw={bbox_raw} -> px={bbox_pixel}, size=({image_w},{image_h})")
                                
                                # 确保bbox有效
                                if bbox_pixel[2] <= bbox_pixel[0] or bbox_pixel[3] <= bbox_pixel[1]:
                                    logger.warning(f"VLM检测：无效bbox {bbox_pixel}，跳过")
                                    continue
                                
                                detections.append({
                                    'bbox': bbox_pixel,
                                    'class_name': det.get("class_name", "unknown"),
                                    'confidence': det.get("confidence", 0.5),
                                    'attributes': det.get("attributes", {})
                                })
                            
                            logger.debug(f"VLM检测到 {len(detections)} 个匹配目标")
                            return detections
            
            # 如果解析失败
            logger.warning(f"VLM检测失败或未找到匹配目标")
            if hasattr(response, 'status_code'):
                logger.warning(f"状态码: {response.status_code}")
            if hasattr(response, 'message'):
                logger.warning(f"错误消息: {response.message}")
            
            return []
        
        except json.JSONDecodeError as e:
            logger.error(f"VLM响应JSON解析失败: {e}")
            return []
        except Exception as e:
            logger.error(f"VLM检测失败: {e}")
            return []
    
    def _to_xyxy_pixels(self, bbox_raw, image_w, image_h):
        """
        稳健的bbox转换函数：自动识别归一化/像素、xyxy/xywh格式
        
        Args:
            bbox_raw: 原始bbox值（可能是归一化或像素，可能是xyxy或xywh）
            image_w: 图像宽度
            image_h: 图像高度
        
        Returns:
            (bbox_pixel, fmt): 转换后的像素坐标[x1,y1,x2,y2]和格式标识
        """
        import math
        
        # 统一 float
        b = [float(x) for x in bbox_raw[:4]]
        mn, mx = min(b), max(b)
        
        # 🔥 GPT建议：更稳健的归一化判断
        # 只要 max(bbox_raw) <= 1.5 基本就是归一化
        is_norm = (mx <= 1.5)
        
        # 2) 判断是 xyxy 还是 xywh
        # 若后两项不大于前两项，很可能是 w/h 而非 x2/y2
        is_xyxy_like = (b[2] > b[0] and b[3] > b[1])
        
        if is_norm:
            if is_xyxy_like:
                # 归一化 xyxy: [x1, y1, x2, y2] (0-1)
                x1, y1, x2, y2 = b[0]*image_w, b[1]*image_h, b[2]*image_w, b[3]*image_h
                fmt = "norm_xyxy"
            else:
                # 认为是 norm_xywh: [x, y, w, h] (归一化)
                x1, y1 = b[0]*image_w, b[1]*image_h
                x2, y2 = (b[0]+b[2])*image_w, (b[1]+b[3])*image_h
                fmt = "norm_xywh"
        else:
            # 可能是 0-1000 标尺：比如很多模型喜欢用 [0,1000]
            if mx > max(image_w, image_h) and mx <= 2000:
                # 认为是 1000 标尺
                s = 1000.0
                bb = [v/s for v in b]
                # 再走一遍 norm 逻辑
                if bb[2] > bb[0] and bb[3] > bb[1]:
                    x1, y1, x2, y2 = bb[0]*image_w, bb[1]*image_h, bb[2]*image_w, bb[3]*image_h
                    fmt = "1000_xyxy"
                else:
                    x1, y1 = bb[0]*image_w, bb[1]*image_h
                    x2, y2 = (bb[0]+bb[2])*image_w, (bb[1]+bb[3])*image_h
                    fmt = "1000_xywh"
            else:
                # 像素坐标
                if is_xyxy_like:
                    # 像素 xyxy: [x1, y1, x2, y2]
                    x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
                    fmt = "px_xyxy"
                else:
                    # 认为是 px_xywh: [x, y, w, h]
                    x1, y1 = b[0], b[1]
                    x2, y2 = b[0]+b[2], b[1]+b[3]
                    fmt = "px_xywh"
        
        # 3) 🔥 GPT建议：转换后做一次"xyxy vs xywh"判别
        # 如果出现 x2 <= x1 或 y2 <= y1，就按 xywh 修正
        if x2 <= x1 or y2 <= y1:
            # 可能是xywh格式被误判，尝试修正
            if not is_xyxy_like:  # 原始判断就是xywh
                # 已经是xywh，但转换后仍然无效，可能是归一化判断错误
                logger.warning(f"[bbox_fix] 检测到无效bbox (x2={x2}<=x1={x1} 或 y2={y2}<=y1={y1})，尝试xywh修正")
                # 重新按xywh处理（假设原始值就是xywh）
                if is_norm:
                    x1, y1 = b[0]*image_w, b[1]*image_h
                    x2, y2 = (b[0]+b[2])*image_w, (b[1]+b[3])*image_h
                    fmt = fmt.replace("xyxy", "xywh")  # 更新格式标识
                else:
                    x1, y1 = b[0], b[1]
                    x2, y2 = b[0]+b[2], b[1]+b[3]
                    fmt = fmt.replace("xyxy", "xywh")  # 更新格式标识
        
        # 4) 用 floor/ceil 防止被 int 截断成 1px（避免薄框被截到过小）
        x1 = int(math.floor(max(0, min(x1, image_w - 1))))
        y1 = int(math.floor(max(0, min(y1, image_h - 1))))
        x2 = int(math.ceil(max(0, min(x2, image_w))))
        y2 = int(math.ceil(max(0, min(y2, image_h))))
        
        # 5) 保底至少 1px
        x2 = max(x2, x1 + 1)
        y2 = max(y2, y1 + 1)
        
        return [x1, y1, x2, y2], fmt

