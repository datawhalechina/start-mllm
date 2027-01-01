"""跨页任务中只让模型选择运算与单位，按页核验 OCR 后用 Decimal 执行。"""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

from page_lab import READER_ID, READER_REV, interventions, load_corpus, load_ranking
from read_pages import generate, load_reader, prepare_batch
from score import correct, rows

GROUPS = ("fusion", "first_only", "second_only", "wrong")
PROMPT = (
    "把问题转换为跨页计算指令。两个操作数依次来自第一页和第二页。合计或求和用 ADD，"
    "第一页减第二页用 SUB。单位只能从 KWH、MWH、USD 中选一个，美元用 USD。"
    "只输出操作名、一个空格、单位，不要输出数字或解释。问题："
)


def calculate(plan, sources):
    """仅处理本页库的双页表单。保留拒绝理由，禁止猜测 OCR 中的字母 O。"""
    parsed = re.fullmatch(r"(ADD|SUB) (KWH|MWH|USD)", plan.strip())
    if not parsed:
        return None, "invalid_plan"
    operation, unit = parsed.groups()
    keys = sorted(sources)
    if len(keys) != 2 or not keys[0].endswith("P1") or keys[1] != keys[0][:-1] + "2":
        return None, "missing_pair"
    values = []
    for key in keys:
        # 合成表单每页只允许一行以该单位结尾。先数候选行，再校验完整数值。
        lines = [line.strip() for line in sources[key].splitlines() if line.strip().endswith(unit)]
        if len(lines) != 1:
            return None, "ambiguous_or_missing"
        match = re.fullmatch(r"[^:]+:\s*([0-9]{1,12}(?:\.[0-9]{1,6})?)\s*" + unit, lines[0])
        if not match:
            return None, "invalid_ocr"
        values.append(Decimal(match.group(1)))
    a, b = values
    return str(a + b if operation == "ADD" else a - b), "ok"


def measure(target, subset, weights):
    model, processor = load_reader(weights)
    with target.open("x", encoding="utf-8") as out:
        for q in subset:
            messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT + q["question"]}]}]
            batch = prepare_batch(processor, messages, model.device)
            plan = generate(model, processor, batch)
            row = dict(id=q["id"], model=READER_ID, revision=READER_REV, question=q["question"], plan=plan)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)


def report(root):
    pages, cases = load_corpus(root)
    ranking = load_ranking(root / "ranking.json", pages, cases)
    subset = [q for q in cases if len(q["gold"]) == 2]
    records = rows(root / "plans.jsonl", subset)
    for q in subset:
        row = records[q["id"]]
        if row["question"] != q["question"]:
            raise ValueError("计划与问题不匹配")
        plan = row["plan"]["text"].strip() if row["plan"]["finished"] else ""
        groups = interventions(ranking[q["id"]], q["gold"])
        for group in GROUPS:
            sources = {k: pages[k]["ocr"] for k in groups[group]}
            answer, status = calculate(plan, sources)
            hit = answer is not None and correct(q, {"text": answer, "finished": True})
            yield q["id"], group, plan, status, answer, hit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true", help="运行 GPU 实测，缺省离线复算")
    parser.add_argument("--weights", help="本地同版本权重目录")
    args = parser.parse_args()
    if args.measure:
        _, cases = load_corpus(args.directory)
        target = args.directory / "plans.jsonl"
        if target.exists():
            parser.error("plans.jsonl 已存在")
        measure(target, [q for q in cases if len(q["gold"]) == 2], args.weights)
    for result in report(args.directory):
        print(*result)


if __name__ == "__main__":
    main()
