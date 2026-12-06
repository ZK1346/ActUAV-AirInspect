"""
从T³-Nav任务规范提取检测文本
"""
from typing import Dict, List, Optional
from utils.logger import get_logger

logger = get_logger()


def extract_detection_texts(task_spec: Optional[Dict] = None, 
                           semantic_target: Optional[str] = None) -> Optional[List[str]]:
    """
    提取检测文本列表
    
    优先级：
    1. task_spec["search_params"]["detector_prompt"]（如果提供）
    2. 从semantic_target生成（fallback）
    
    Args:
        task_spec: T³-Nav格式的任务规范
        semantic_target: 语义目标（fallback）
    
    Returns:
        文本列表，如["blue sign", "directional sign", "park sign"]
        如果为None，表示使用默认COCO类别
    """
    # 优先使用task_spec
    if task_spec and "search_params" in task_spec:
        prompts = task_spec["search_params"].get("detector_prompt", [])
        if prompts and isinstance(prompts, list) and len(prompts) > 0:
            # 去重降噪：3-5个prompt最合适
            cleaned = _clean_prompts(prompts)
            if len(cleaned) > 0:
                return cleaned
    
    # Fallback：从semantic_target生成
    if semantic_target:
        # 🔥 确保semantic_target是字符串
        if not isinstance(semantic_target, str):
            semantic_target = str(semantic_target) if semantic_target is not None else "target"
        generated = generate_texts_from_semantic_target(semantic_target)
        cleaned = _clean_prompts(generated)
        if len(cleaned) > 0:
            return cleaned
    
    return None


def generate_texts_from_semantic_target(semantic_target: str) -> List[str]:
    """
    从semantic_target生成文本列表
    
    示例：
    "blue_sign" -> ["blue sign", "sign"]
    "age_restriction_sign" -> ["age restriction sign", "restriction sign", "sign"]
    "red_car" -> ["car"]  # 🔥 优化：根据测试结果，优先使用类别名
    
    策略：自动补类别（最多3-5个）
    """
    # 🔥 确保semantic_target不为None且为字符串
    if not semantic_target or not isinstance(semantic_target, str):
        logger.warning(f"generate_texts_from_semantic_target: semantic_target为空或不是字符串: {type(semantic_target)}")
        return ["target"]  # 返回默认值
    
    semantic_target = str(semantic_target).strip()
    if not semantic_target:
        return ["target"]  # 返回默认值
    
    texts = []
    
    # 🔥 优化：根据测试结果，优先提取类别名（如"red_car" -> "car"）
    if "_" in semantic_target:
        parts = semantic_target.split("_")
        if len(parts) > 1:
            # 优先添加类别名（最后一部分）
            category = parts[-1]
            texts.append(category)  # 如 "car"
            
            # 添加完整描述（如 "red car"）
            full_desc = semantic_target.replace("_", " ")
            if full_desc != category:
                texts.append(full_desc)
    else:
        # 没有下划线，直接使用
        texts.append(semantic_target)
    
    return texts


def _clean_prompts(prompts: List[str], max_count: int = 5) -> List[str]:
    """
    清理prompt列表：去重、降噪、限制数量
    
    Args:
        prompts: 原始prompt列表
        max_count: 最大数量（默认5）
    
    Returns:
        清理后的prompt列表
    """
    if not prompts:
        return []
    
    # 去重、小写、strip
    seen = set()
    cleaned = []
    for prompt in prompts:
        # 🔥 确保prompt是字符串且不为None
        if prompt is None:
            continue
        if not isinstance(prompt, str):
            prompt = str(prompt) if prompt is not None else ""
        if not prompt:
            continue
        
        try:
            prompt_clean = prompt.strip().lower()
            if prompt_clean and prompt_clean not in seen:
                cleaned.append(prompt_clean)
                seen.add(prompt_clean)
                if len(cleaned) >= max_count:
                    break
        except (AttributeError, TypeError) as e:
            logger.warning(f"_clean_prompts: 无法处理prompt {prompt} (type={type(prompt)}): {e}")
            continue
    
    return cleaned

