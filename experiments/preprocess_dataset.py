import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

# =====================================================================
# 🔴 司令专属配置区：将 calibrate_offset.py 算出的结果填入此处
# =====================================================================
GLOBAL_OFFSET = {
    "tx": 169.300,
    "ty": 15.200,
    "tz": 1.689
}

# 数据集起飞点在竖直方向整体抬高（米）。仅作用于 start_pose_ned；gt 不变。
# NED：Z 轴向下为正，故“上移”对应 z 数值减小。
START_POSE_Z_LIFT_M = 0.5

_UE_POSE_RE = re.compile(
    r"X\s*=?\s*([-+]?\d*\.?\d+)\.?\s*[,，]\s*Y\s*=?\s*([-+]?\d*\.?\d+)\.?\s*[,，]\s*Z\s*=?\s*([-+]?\d*\.?\d+)",
    re.IGNORECASE,
)
_SID_BUCKET_RE = re.compile(r"_V(\d+)_C(\d+)_R(\d+)_", re.IGNORECASE)


def ue_to_airsim_ned(ue_str: str) -> list[float]:
    """使用实测的经验标定偏移量进行精准转换"""
    match = _UE_POSE_RE.search(ue_str)
    if not match:
        raise ValueError(f"无法解析 UE 坐标字符串: {ue_str}")

    ue_x, ue_y, ue_z = (float(match.group(1)), float(match.group(2)), float(match.group(3)))

    ned_x = round(ue_x / 100.0 + GLOBAL_OFFSET["tx"], 3)
    ned_y = round(ue_y / 100.0 + GLOBAL_OFFSET["ty"], 3)
    ned_z = round(-ue_z / 100.0 + GLOBAL_OFFSET["tz"], 3)

    return [ned_x, ned_y, ned_z]


def apply_start_pose_vertical_lift(ned_xyz: Sequence[float]) -> list[float]:
    """对起飞点 NED 施加 START_POSE_Z_LIFT_M（仅用于 start_pose_ned，与 gt 分离）。"""
    x, y, z = (float(ned_xyz[0]), float(ned_xyz[1]), float(ned_xyz[2]))
    return [round(x, 3), round(y, 3), round(z - START_POSE_Z_LIFT_M, 3)]


def load_all_records(input_path: Path, output_path: Path | None = None) -> list:
    """智能读取模块：支持读单个文件，也支持直接吃掉整个目录下的所有 json/jsonl"""
    records = []

    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        # 优先严格使用 1.json ~ 8.json，避免把历史 ready/jsonl 一起吸进来
        numbered = [input_path / f"{i}.json" for i in range(1, 9)]
        numbered_existing = [p for p in numbered if p.exists()]
        if numbered_existing:
            files = numbered_existing
        else:
            # 回退模式：目录下所有 json/jsonl，但排除 ready 输出文件
            files = list(input_path.glob("*.json")) + list(input_path.glob("*.jsonl"))
            files = [p for p in files if p.name != "episodes_vcr_ready.jsonl"]
        if output_path is not None:
            files = [p for p in files if p.resolve() != output_path.resolve()]
    else:
        raise FileNotFoundError(f"❌ 找不到输入路径: {input_path}")

    for f in files:
        # utf-8-sig：兼容 Windows / 编辑器写入的 BOM（如 dataset/9.json）
        text = f.read_text(encoding="utf-8-sig").strip()
        if not text:
            continue

        # 尝试按照标准 JSON (数组或单个对象) 解析
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                records.extend([x for x in obj if isinstance(x, dict)])
            elif isinstance(obj, dict):
                records.append(obj)
            continue  # 如果成功解析为标准 JSON，就跳过下面的 JSONL 解析
        except json.JSONDecodeError:
            pass

        # 如果上面报错了，说明可能是按行存储的 JSONL
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    return records


def _normalize_bucket(record: dict) -> str:
    """
    统一 bucket 口径：
    1) 优先使用 difficulty.{V,C,R}
    2) 其次从 sample_id 解析
    3) 最后回退原始 bucket/UNKNOWN_BUCKET
    """
    difficulty = record.get("difficulty")
    if isinstance(difficulty, dict):
        try:
            v = int(difficulty.get("V"))
            c = int(difficulty.get("C"))
            r = int(difficulty.get("R"))
            return f"V{v}_C{c}_R{r}"
        except (TypeError, ValueError):
            pass

    sample_id = str(record.get("sample_id", ""))
    m = _SID_BUCKET_RE.search(sample_id)
    if m:
        return f"V{int(m.group(1))}_C{int(m.group(2))}_R{int(m.group(3))}"

    raw_bucket = str(record.get("bucket", "")).strip()
    return raw_bucket if raw_bucket else "UNKNOWN_BUCKET"


def preprocess_dataset(input_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    success_count, error_count = 0, 0

    print(f"🌍 当前使用的新场景偏移量 (tx, ty, tz) 为: {GLOBAL_OFFSET}")
    print(f"📐 起飞点竖直抬高: START_POSE_Z_LIFT_M = {START_POSE_Z_LIFT_M} m（NED z 减小该值）")
    print(f"📂 正在读取路径: {input_path}")

    records = load_all_records(input_path, output_path=output_path)
    if not records:
        print("⚠️ 未在该路径下找到任何有效的 JSON 数据！")
        return

    with output_path.open("w", encoding="utf-8") as fout:
        for i, record in enumerate(records, 1):
            try:
                route_layer = record.get("route_layer")
                if not route_layer:
                    raise ValueError("缺少 route_layer 字段")

                normalized_bucket = _normalize_bucket(record)
                raw_bucket = str(record.get("bucket", "")).strip()
                if raw_bucket and raw_bucket != normalized_bucket:
                    print(
                        f"⚠️ bucket 与 difficulty/sample_id 不一致，已修正 "
                        f"(Sample ID: {record.get('sample_id', 'Unknown')}) "
                        f"{raw_bucket} -> {normalized_bucket}"
                    )
                record["bucket"] = normalized_bucket

                # 转换坐标并覆写（仅起点抬高，终点标定不变）
                record["route_layer"]["start_pose_ned"] = apply_start_pose_vertical_lift(
                    ue_to_airsim_ned(route_layer.get("start_pose", ""))
                )
                record["route_layer"]["gt_pose_ned"] = ue_to_airsim_ned(route_layer.get("gt_pose", ""))

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                success_count += 1
            except Exception as e:
                print(f"⚠️ 跳过异常数据 (Sample ID: {record.get('sample_id', 'Unknown')}) | 错误: {e}")
                error_count += 1

    print(f"✅ 处理完成！成功合并并转换了 {success_count} 条数据。")
    print(f"💾 最终的就绪文件已输出至: {output_path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    # 默认输入直接指向 dataset 目录！
    default_input = project_root / "dataset"
    default_output = project_root / "dataset" / "episodes_vcr_ready.jsonl"

    parser = argparse.ArgumentParser(description="自动合并并转换数据集坐标")
    parser.add_argument("--input", type=Path, default=default_input, help="输入文件或目录")
    parser.add_argument("--output", type=Path, default=default_output, help="输出合并后的 jsonl 文件")
    args = parser.parse_args()

    preprocess_dataset(args.input, args.output)


if __name__ == "__main__":
    main()

