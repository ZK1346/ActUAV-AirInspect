"""评测任务列表分片：643 条对半跑、offset/limit、烟测 max-tasks。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def half_bounds(total: int, half: int) -> Tuple[int, int]:
    """返回 [start, end) 下标；half=1 前半（多 1 条时前半更长），half=2 后半。"""
    if total < 0:
        raise ValueError("total must be non-negative")
    if half not in (1, 2):
        raise ValueError("--half must be 1 or 2")
    mid = (total + 1) // 2
    if half == 1:
        return 0, mid
    return mid, total


def part_bounds(total: int, part: int, n_parts: int = 4) -> Tuple[int, int]:
    """返回第 part 段 [start, end)；前几段多分余数。"""
    if total < 0:
        raise ValueError("total must be non-negative")
    if n_parts < 2:
        raise ValueError("n_parts must be >= 2")
    if part < 1 or part > n_parts:
        raise ValueError(f"--part must be in 1..{n_parts}")
    base = total // n_parts
    rem = total % n_parts
    # 前 rem 段每段 base+1
    sizes = [base + (1 if i < rem else 0) for i in range(n_parts)]
    start = sum(sizes[: part - 1])
    end = start + sizes[part - 1]
    return start, end


def apply_eval_slice(
    episodes: Sequence[Dict[str, Any]],
    *,
    half: Optional[int] = None,
    part: Optional[int] = None,
    n_parts: int = 4,
    offset: int = 0,
    limit: Optional[int] = None,
    max_tasks: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    对载入后的 episode 列表做分片。

    优先级：--half > --part > --offset/--limit > --max-tasks（烟测，在分片结果上再取前 N）。
    """
    total = len(episodes)
    meta: Dict[str, Any] = {
        "total_loaded": total,
        "half": half,
        "part": part,
        "n_parts": n_parts,
        "offset": offset,
        "limit": limit,
    }

    if half is not None and part is not None:
        raise ValueError("--half 与 --part 不能同时使用")

    if half is not None:
        start, end = half_bounds(total, int(half))
        sliced = list(episodes[start:end])
        meta.update({"slice_start": start, "slice_end": end, "slice_count": len(sliced)})
    elif part is not None:
        start, end = part_bounds(total, int(part), int(n_parts))
        sliced = list(episodes[start:end])
        meta.update({"slice_start": start, "slice_end": end, "slice_count": len(sliced)})
    else:
        off = max(0, int(offset))
        if off > total:
            sliced = []
        else:
            sliced = list(episodes[off:])
            if limit is not None:
                sliced = sliced[: max(0, int(limit))]
        meta.update({"slice_start": off, "slice_end": off + len(sliced), "slice_count": len(sliced)})

    if max_tasks is not None and int(max_tasks) > 0:
        n = int(max_tasks)
        sliced = sliced[:n]
        meta["smoke_max_tasks"] = n

    meta["final_count"] = len(sliced)
    return sliced, meta


def describe_eval_slice(meta: Dict[str, Any]) -> str:
    total = meta.get("total_loaded", "?")
    if meta.get("half") in (1, 2):
        h = meta["half"]
        return (
            f"📎 分片模式：--half {h} | 全量 {total} 条 → "
            f"本批 [{meta.get('slice_start')}:{meta.get('slice_end')}) 共 {meta.get('final_count')} 条"
        )
    if meta.get("part") is not None:
        return (
            f"📎 分片模式：--part {meta['part']}/{meta.get('n_parts', 4)} | 全量 {total} 条 → "
            f"本批 [{meta.get('slice_start')}:{meta.get('slice_end')}) 共 {meta.get('final_count')} 条"
        )
    if meta.get("slice_start", 0) or meta.get("limit") is not None:
        return (
            f"📎 分片模式：offset={meta.get('slice_start', 0)} "
            f"→ 本批 {meta.get('final_count')} 条（全量 {total}）"
        )
    if meta.get("smoke_max_tasks"):
        return f"⚠️ 烟测模式：仅执行前 {meta['smoke_max_tasks']} 条（全量 {total} 载入后截取）"
    return f"📂 全量 {meta.get('final_count', total)} 条，未分片"


def add_eval_slice_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("数据集分片（长跑防中断）")
    g.add_argument(
        "--half",
        type=int,
        choices=[1, 2],
        default=None,
        help="643 条对半：1=前半(约322) 2=后半(约321)。两批用同一 --out，第二批加 --resume",
    )
    g.add_argument(
        "--part",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="643 条四分：1..4（约每段 160–161 条）。与 --half 互斥；同 --out 后续段加 --resume",
    )
    g.add_argument(
        "--offset",
        type=int,
        default=0,
        metavar="K",
        help="跳过前 K 条（与 --half/--part 互斥，高级用法）",
    )
    g.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="从 offset 起最多取 N 条（与 --half/--part 互斥）",
    )


def load_completed_sample_ids(out_root: Path) -> set[str]:
    """扫描输出目录下所有 records.jsonl，收集已有 sample_id。"""
    done: set[str] = set()
    if not out_root.is_dir():
        return done
    for jf in sorted(out_root.rglob("records.jsonl")):
        try:
            with jf.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    sid = obj.get("sample_id") or obj.get("task_id")
                    if sid:
                        done.add(str(sid))
        except Exception:
            continue
    return done


def write_episode_halves(
    src: Path,
    out_dir: Path,
    *,
    stem: str = "episodes_vcr_ready",
) -> Tuple[Path, Path, int, int]:
    """将 jsonl 对半写出 h1/h2 文件，返回路径与条数。"""
    lines: List[str] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                lines.append(line.rstrip("\n"))
    total = len(lines)
    mid = (total + 1) // 2
    out_dir.mkdir(parents=True, exist_ok=True)
    h1 = out_dir / f"{stem}_h1.jsonl"
    h2 = out_dir / f"{stem}_h2.jsonl"
    h1.write_text("\n".join(lines[:mid]) + ("\n" if mid else ""), encoding="utf-8")
    h2.write_text("\n".join(lines[mid:]) + ("\n" if total > mid else ""), encoding="utf-8")
    return h1, h2, mid, total - mid
