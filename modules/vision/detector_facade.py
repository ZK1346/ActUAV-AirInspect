"""
检测统一入口：包装原始 YOLO / YOLO-World，供 SearchExecutor 等调用。
（精简迁移补全）
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np


class DetectorFacade:
    def __init__(
        self,
        yolo_detector,
        vlm_detector=None,
        use_vlm: bool = False,
        cache_ttl: float = 2.0,
        yolo_fail_to_vlm: int = 3,
        logger=None,
    ):
        self.yolo_detector = yolo_detector
        self.vlm_detector = vlm_detector
        self.use_vlm = bool(use_vlm and vlm_detector is not None)
        self.cache_ttl = float(cache_ttl)
        self.yolo_fail_to_vlm = int(yolo_fail_to_vlm)
        self._logger = logger

    def detect(
        self,
        image: np.ndarray,
        semantic_target: Optional[str] = None,
        task: str = "coarse",
        mode: str = "yolo_only",
        custom_texts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        raw: List[Dict] = []
        try:
            yolo = self.yolo_detector
            if getattr(yolo, "supports_text_prompts", False):
                texts = custom_texts
                if not texts and semantic_target:
                    texts = [semantic_target]
                raw = yolo.detect(image, custom_texts=texts, task=task)
            else:
                raw = yolo.detect(image)
        except Exception as e:
            if self._logger:
                self._logger.debug("DetectorFacade.detect: %s", e)
            raw = []

        bbox_list: List[Dict] = []
        for d in raw:
            bb = d.get("bbox_xyxy") or d.get("bbox")
            if bb is None or len(bb) < 4:
                continue
            entry = dict(d)
            entry["bbox"] = list(bb)
            entry["bbox_xyxy"] = list(bb)
            bbox_list.append(entry)

        return {
            "bbox_list": bbox_list,
            "source": "yolo",
            "latency": time.time() - t0,
            "ts": time.time(),
        }
