"""仅用标准库复算检索覆盖、问答、拒答与视觉 token 干预。"""
import argparse
from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from statistics import fmean

from page_lab import (
    READER_ID, READER_REV, RETRIEVERS, interventions, load_corpus, load_ranking, output_key,
)
from prune import POLICIES, SEED


def correct(case, output):
    """完整字符串匹配；标识符不沿用旧版 substring，数值允许末尾的零。"""
    if not output["finished"]:
        return False
    text = output["text"].strip()
    if case["match_mode"] == "numeric":
        return bool(re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", text)) and (
            Decimal(text) == Decimal(case["reference"])
        )
    if case["match_mode"] != "substring":
        raise ValueError("未知的标注格式")
    return text == case["reference"]


def rows(path, cases):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in records or (row["model"], row["revision"]) != (READER_ID, READER_REV):
            raise ValueError(f"{path.name} 含重复样本或模型版本不符")
        records[row["id"]] = row
    if set(records) != {q["id"] for q in cases}:
        raise ValueError(f"{path.name} 题目集合不符，请勿忽略失败样本")
    return records


def coverage(order, gold):
    return (bool(set(order[:1]) & set(gold)), bool(set(order[:2]) & set(gold)),
            set(gold) <= set(order[:2]), not order)


def check_pruning(q, row, oracle):
    full = row["policies"]["full"]["image_tokens"]
    if (not 0 <= row["neutral_nll"] < math.inf
            or row["seed"] != SEED or row["replay_equal"] is not True or row["gold"] != q["gold"]
            or row["reference"] != q["reference"] or row["answer_tokens"] < 1
            or full != oracle["image_tokens"] or row["prompt_tokens"] != oracle["prompt_tokens"]
            or set(row["policies"]) != set(POLICIES)):
        raise ValueError(f"{q['id']} 剪枝对照与原始输入不符")
    for policy, value in row["policies"].items():
        if (not math.isfinite(value["nll"]) or value["nll"] < 0
                or value["image_tokens"] * (1 if policy == "full" else 2) != full):
            raise ValueError(f"{q['id']} 剪枝预算或 NLL 异常")


def evaluate(directory):
    pages, cases = load_corpus(directory)
    alt = json.loads(Path(__file__).with_name("paraphrases.json").read_text(encoding="utf-8"))
    original = load_ranking(directory / "ranking.json", pages, cases)
    changed = load_ranking(directory / "ranking.json", pages, cases, paraphrases=alt)
    answers = rows(directory / "answers.jsonl", cases)
    pruning = rows(directory / "pruning.jsonl", cases)
    evaluated = []
    for q in cases:
        key, gold = q["id"], q["gold"]
        groups = interventions(original[key], gold)
        raw = answers[key]["outputs"]
        if set(raw) != {output_key(g, v) for g, v in groups.items()}:
            raise ValueError(f"{key} 的读图记录缺失或选页变化")
        results = {}
        for group, pages_used in groups.items():
            output = raw[output_key(group, pages_used)]
            if (not isinstance(output["finished"], bool) or not 1 <= output["generated_tokens"] <= 24
                    or (output["image_tokens"] > 0) != (group not in ("empty", "ocr") and bool(pages_used))):
                raise ValueError(f"{key} 生成状态不符")
            hit = correct(q, output)
            results[group] = dict(
                text=output["text"].strip(), exact=hit, complete=set(gold) <= set(pages_used),
                refused=output["finished"] and output["text"].strip() == "MISSING",
                truncated=not output["finished"],
            )
        check_pruning(q, pruning[key], raw[output_key("oracle", gold)])
        retrieval = {
            f"{variant}/{method}": coverage(orders[method], gold)
            for variant, orders in (("original", original[key]), ("paraphrase", changed[key]))
            for method in RETRIEVERS
        }
        evaluated.append(dict(id=key, split=q["split"], gold=gold, retrieval=retrieval,
                              outputs=results, calls=len(raw), policies=pruning[key]["policies"],
                              neutral=pruning[key]["neutral_nll"]))
    return evaluated


def summarize(data):
    print(f"\nN={len(data)} calls={sum(d['calls'] for d in data)}")
    print("query/method             any@1 any@2 all@2 empty")
    for name in data[0]["retrieval"]:
        counts = [sum(col) for col in zip(*(d["retrieval"][name] for d in data))]
        print(f"{name:24}", *(f"{v:5}" for v in counts))
    print("reader        n  all  exact  all&exact  refused  truncated")
    groups = Counter(g for row in data for g in row["outputs"])
    for group in groups:
        items = [d["outputs"][group] for d in data if group in d["outputs"]]
        print(f"{group:11} {len(items):3} {sum(i['complete'] for i in items):4}"
              f" {sum(i['exact'] for i in items):6} {sum(i['complete'] and i['exact'] for i in items):10}"
              f" {sum(i['refused'] for i in items):8} {sum(i['truncated'] for i in items):10}")
    pairs = [(d["outputs"]["fusion"], d["outputs"]["reverse"]) for d in data]
    print("reverse: text changed", sum(a["text"] != b["text"] for a, b in pairs),
          "correctness changed", sum(a["exact"] != b["exact"] for a, b in pairs))
    gaps = [d["neutral"] - d["policies"]["full"]["nll"] for d in data]
    print(f"neutral NLL {fmean(d['neutral'] for d in data):.4f}, mean gap {fmean(gaps):.4f},"
          f" positive {sum(g > 0 for g in gaps)}")
    print("policy     image_tokens  mean NLL    delta    worse")
    for p in POLICIES:
        values = [d["policies"][p] for d in data]
        delta = [v["nll"] - d["policies"]["full"]["nll"] for v, d in zip(values, data)]
        print(f"{p:9} {sum(v['image_tokens'] for v in values):13} "
              f"{fmean(v['nll'] for v in values):9.4f} {fmean(delta):8.4f} {sum(t > 0 for t in delta):8}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", help="查看指定题的标注、选页和原始生成")
    args = parser.parse_args()
    data = evaluate(args.directory)
    if args.case:
        pages, cases = load_corpus(args.directory)
        ranking = load_ranking(args.directory / "ranking.json", pages, cases)
        case = next((q for q in cases if q["id"] == args.case), None)
        if case is None:
            parser.error("题号不存在")
        print(json.dumps(case, ensure_ascii=False))
        row = next(d for d in data if d["id"] == args.case)
        for group, keys in interventions(ranking[args.case], case["gold"]).items():
            print(group, keys, row["outputs"][group])
        return
    for split in ("all", "ext", "holdout"):
        print(split)
        summarize([d for d in data if split == "all" or d["split"] == split])


if __name__ == "__main__":
    main()
