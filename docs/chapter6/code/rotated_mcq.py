"""从 DocQA 中取四道题，每道循环移动选项四次，检查模型是否依赖选项位置。"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

DOCS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DOCS))
from learner_io import validate_output_paths

DOCQA = DOCS / "projects" / "docqa_flagship"
LETTERS = "ABCD"
# 保留题目来源 ID。参考答案只用于生成选项和记分，不放进指令。
ITEMS = {
    "docqa-004": ("这张发票的 TOTAL DUE USD 是多少？", ("360.00", "28.80", "388.00")),
    "docqa-006": ("表中 SGLANG-BF16 并发 16 的 P95 是多少毫秒？", ("890", "1080", "8900")),
    "docqa-013": ("账表中 NODE-024 的 CHECK-CODE 是什么？", ("CHK-7397", "CHK-7319", "CHK-7891")),
    "docqa-016": ("合同 FOOTNOTE A2 的 ESCALATION TOKEN 是什么？",
                  ("SLA-6193-K7", "SLA-6198-K2", "SLA-6913-K2")),
}


def variants():
    lines = (DOCQA / "dataset_v1.jsonl").read_text(encoding="utf-8").splitlines()
    corpus = {r["id"]: r for r in map(json.loads, lines)}
    for key, (question, distractors) in ITEMS.items():
        record = corpus[key]
        options = (record["reference"], *distractors)
        if len(set(options)) != len(LETTERS) or len(record["pages"]) != 1:
            raise ValueError(f"{key} 需要单页和四个互异选项")
        for i in range(len(LETTERS)):
            choices = dict(zip(LETTERS, options[i:] + options[:i]))
            prompt = "\n".join([question, *(f"{k}. {v}" for k, v in choices.items()),
                                "只回答正确选项的一个大写英文字母。"])
            yield {
                "id": f"{key}-r{i}", "image": DOCQA / record["pages"][0],
                "question": prompt, "choices": choices, "reference": LETTERS[-i],
                "tags": [key, record["category"]],
            }


def build_dataset(output):
    rows = list(variants())
    validate_output_paths([DOCQA / "dataset_v1.jsonl", *(r["image"] for r in rows)], output)
    for row in rows:
        if not row["image"].is_file():
            raise FileNotFoundError(f"缺少 {row['image'].name}，请先运行 build_docqa_dataset.py")
        row["image"] = Path(os.path.relpath(row["image"], output.parent)).as_posix()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def score(rows, matcher=None):
    expected = {v["id"]: v for v in variants()}
    groups = defaultdict(list)
    by_position = dict.fromkeys(LETTERS, 0)
    invalid = []
    models = set()
    for row in rows:
        key = row["id"]
        item = expected.pop(key, None)
        if item is None or row.get("dry_run") is not False:
            raise ValueError(f"{key} 重复、未知或来自离线回放")
        if any(row.get(k) != item[k] for k in ("reference", "question")):
            raise ValueError(f"{key} 题目或参考答案与本版不一致")
        models.add(row["model"])
        letter = None
        if row["status"] == "ok" and row.get("finish_reason") != "length":
            answer = row["prediction"].strip()
            letter = matcher(answer, item["choices"]) if matcher else answer
        if letter not in by_position:
            invalid.append(key)
        correct = letter == item["reference"]
        by_position[item["reference"]] += int(correct)
        groups[item["tags"][0]].append(correct)
    if expected or len(models) != 1:
        raise ValueError("需提供同一模型的完整 16 条记录")
    return {"model": models.pop(), "correct": sum(by_position.values()), "total": len(rows),
            "all_rotations_correct": [k for k in ITEMS if all(groups[k])],
            "correct_by_reference": by_position, "invalid": invalid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path, help="创建评测集，不覆盖已有文件")
    mode.add_argument("--score", type=Path, help="检查 eval_vlm_dataset.py 的实测结果")
    parser.add_argument("--vlmevalkit", action="store_true", help="另用 VLMEvalKit 解析选项")
    args = parser.parse_args()
    if args.build:
        if args.vlmevalkit:
            parser.error("--vlmevalkit 仅用于 --score")
        build_dataset(args.build)
        return
    rows = [json.loads(line) for line in args.score.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = {"strict": score(rows)}
    if args.vlmevalkit:
        from vlmeval.utils.matching_util import can_infer
        results["can_infer"] = score(rows, can_infer)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
