"""
语义本体映射：将 LLM/任务中的概念 ID 展开为 YOLO-World 更友好的开放词表短语列表。
配置驱动：config/semantic_mapping.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from utils.logger import get_logger

logger = get_logger()

_DEFAULT_REL = Path("config") / "semantic_mapping.yaml"


class ConceptAligner:
    """
    读取 YAML mapping，将 target 展开为用于 YOLO-World set_classes 的短语列表。
    - expand(): 小写 strip；命中 mapping 则返回配置列表；否则下划线→空格兜底为单元素列表。
    """

    def __init__(self, yaml_path: Optional[Path] = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self._path = Path(yaml_path) if yaml_path else (root / _DEFAULT_REL)
        self._mapping: Dict[str, List[str]] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            logger.warning("ConceptAligner: 未找到配置文件 %s，仅使用下划线→空格兜底。", self._path)
            return
        try:
            import yaml  # type: ignore
        except ImportError:
            logger.warning(
                "ConceptAligner: 未安装 PyYAML，无法加载 %s。请 pip install pyyaml",
                self._path,
            )
            return
        try:
            data = yaml.safe_load(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                logger.warning("ConceptAligner: YAML 根节点应为 dict，已忽略。")
                return

            # 兼容两种 schema：
            # 1) 旧版：mapping: {concept: [phrases...]}
            # 2) LTE 结构：anchors/targets/evidences 三段（本类默认展平 anchors + targets）
            raw: Dict[str, object] = {}
            if isinstance(data.get("mapping"), dict):
                raw = data.get("mapping")  # type: ignore[assignment]
            else:
                anchors = data.get("anchors")
                targets = data.get("targets")
                if isinstance(anchors, dict):
                    raw.update(anchors)
                if isinstance(targets, dict):
                    raw.update(targets)

            if not isinstance(raw, dict) or not raw:
                logger.warning("ConceptAligner: 未找到 mapping / anchors+targets 字典，已忽略。")
                return

            for k, v in raw.items():
                key = str(k).strip().lower()
                if isinstance(v, str):
                    phrases = [v]
                elif isinstance(v, list):
                    phrases = [str(x).strip() for x in v if str(x).strip()]
                else:
                    continue
                canon = []
                seen: set[str] = set()
                for p in phrases:
                    pl = p.strip().lower()
                    if pl and pl not in seen:
                        seen.add(pl)
                        canon.append(pl)
                if key:
                    self._mapping[key] = canon
            logger.info(
                "ConceptAligner: 已加载 %s（%d 个概念条目）",
                self._path,
                len(self._mapping),
            )
        except Exception as e:
            logger.error("ConceptAligner: 解析 YAML 失败: %s", e)

    def _lookup_key(self, normalized: str) -> Optional[List[str]]:
        if normalized in self._mapping:
            return list(self._mapping[normalized])
        underscored = normalized.replace(" ", "_").replace("-", "_")
        if underscored in self._mapping:
            return list(self._mapping[underscored])
        return None

    def expand(self, target: str) -> List[str]:
        raw = (target or "").strip().lower()
        if not raw:
            return []

        hit = self._lookup_key(raw)
        if hit:
            logger.info("已将目标 %r 语义展开为: %s", target, hit)
            return hit

        fallback = raw.replace("_", " ").strip()
        out = [fallback] if fallback else []
        if out:
            logger.debug("目标 %r 未命中 ontology，兜底为: %s", target, out)
        return out


_aligner_singleton: Optional[ConceptAligner] = None


def get_concept_aligner(yaml_path: Optional[Path] = None) -> ConceptAligner:
    global _aligner_singleton
    if _aligner_singleton is None:
        _aligner_singleton = ConceptAligner(yaml_path=yaml_path)
    return _aligner_singleton
