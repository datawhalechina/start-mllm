"""将第四章的多模态 SFT 样本转换为 ms-swift 3.12 的 messages + images 格式。"""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

from learner_io import validate_output_paths
from prepare_dataset_manifest import validate_sft_format


def convert_record(record, line_num, dataset_dir):
    errors = validate_sft_format(record, line_num, dataset_dir=dataset_dir)
    if errors:
        raise ValueError("\n".join(errors))

    images, messages = [], []
    for msg in record["messages"]:
        parts = []
        for part in msg["content"]:
            if part["type"] == "image":
                path = (dataset_dir / part["image"]).resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"[{line_num}] 找不到图片 {path}")
                images.append(str(path))
                parts.append("<image>")
            else:
                if "<image>" in part["text"]:
                    raise ValueError(f"[{line_num}] 文本中有额外的 <image> 占位符")
                parts.append(part["text"])
        messages.append({"role": msg["role"], "content": "".join(parts)})
    if sum(m["content"].count("<image>") for m in messages) != len(images):
        raise ValueError(f"[{line_num}] 图片占位符数量与图片数不符")
    return {"messages": messages, "images": images}


def convert_dataset(dataset, output, *, overwrite=False):
    """先检查整份教学集，失败时不留下只有前几条的训练文件。"""
    rows = []
    with dataset.open(encoding="utf-8-sig") as source:
        for n, line in enumerate(source, 1):
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"[{n}] JSON 解析失败：{exc.msg}") from exc
                rows.append(convert_record(record, n, dataset.resolve().parent))
    if not rows:
        raise ValueError("训练集为空")
    inputs = [dataset, *(Path(p) for row in rows for p in row["images"])]
    validate_output_paths(inputs, output, overwrite=overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "sample_multimodal_sft.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="本机训练文件，包含图片绝对路径")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有转换结果")
    args = parser.parse_args()
    try:
        count = convert_dataset(args.dataset, args.output, overwrite=args.overwrite)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"已转换 {count} 条样本。输出包含本机路径，请在训练机上使用。")


if __name__ == "__main__":
    main()
