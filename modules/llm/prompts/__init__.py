"""共享 LLM 提示词（与 QwenClient 等共用）。"""

from modules.llm.prompts.nl_parse_task import (
    build_nl_parse_task_prompt,
    parse_llm_json_task_response,
)

__all__ = ["build_nl_parse_task_prompt", "parse_llm_json_task_response"]
