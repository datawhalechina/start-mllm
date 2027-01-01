"""六张小票的受控实验。默认只做手算，用 --prepare 生成第六章数据，用 --results 复核日志。"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chapter2.code.clip_alignment_toy import contrastive_loss
from chapter4.code.sft_learning_lab import supervised_pairs
from chapter6.code.benchmark_protocol_lab import docvqa_anls
from chapter11.code.mini_llava import expand_multimodal_sequence_spec
from chapter12.code.length_grouped_sampler import build_length_grouped_batches, compute_padding_waste_ratio
from learner_compare import is_dry_run, load_results
from learner_scoring import score_prediction
from sample_images import render_receipt


QUESTION = "只抄写 TOTAL CNY 行的金额，保留两位小数。该行不存在则只答 MISSING。不要计算或解释。"
# 金额由人工独立核对，不从渲染器取答案。每组只改变版式或移除整行。
CASES = {
    "A1": (2, 0, False, "58.60"),
    "B1": (3, 0, False, "87.90"),
    "A2": (2, 100, False, "58.60"),
    "B2": (3, 100, False, "87.90"),
    "A3": (2, 0, True, "MISSING"),
    "B3": (3, 0, True, "MISSING"),
}


def samples():
    for key, (qty, offset, hidden, answer) in CASES.items():
        image = render_receipt(qty, offset=offset, hide_total=hidden)
        yield {"id": key, "image": f"{key}.png", "question": QUESTION, "reference": answer}, image


def prepare(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    dataset = directory / "cases.jsonl"
    with dataset.open("x", encoding="utf-8") as stream:
        for sample, png in samples():
            (directory / sample["image"]).write_bytes(png)
            print(json.dumps(sample, ensure_ascii=False), file=stream)
    return dataset


def report(answers: dict[str, str]) -> dict:
    """严格抄写，忽略首尾空白。成对指标要求两题各自答对，防止恒定输出得高分。"""
    if answers.keys() != CASES.keys():
        raise ValueError("必须保留全部六题，失败时填空字符串")
    ok = {key: answers[key].strip() == case[-1] for key, case in CASES.items()}
    return {
        "逐题命中": sum(ok.values()),
        "换金额两题都对": sum(ok["A" + i] and ok["B" + i] for i in "12"),
        "平移前后都对": sum(ok[g + "1"] and ok[g + "2"] for g in "AB"),
        "缺行正确拒答": sum(ok[g + "3"] for g in "AB"),
        "错题": [k for k in CASES if not ok[k]],
    }


def review(rows: list[dict]) -> dict:
    dry = is_dry_run(rows)
    if (len(rows) != len(CASES) or any(not isinstance(r.get("id"), str) for r in rows)
            or {r["id"] for r in rows} != CASES.keys()):
        raise ValueError("请提供同一轮六题的完整记录，每个 id 恰好一次")
    if any(not isinstance(r.get("model"), str) or not r["model"].strip() for r in rows):
        raise ValueError("第六章日志应保留模型名称")
    if len({r["model"] for r in rows}) != 1 or (not dry and rows[0]["model"] == "dry_run"):
        raise ValueError("同一轮不能混用不同模型或自检标记")
    by_id = {r["id"]: r for r in rows}
    answers, errors = {}, []
    for sample, png in samples():
        key = sample["id"]
        row = by_id[key]
        if any(row.get(field) != sample[field] for field in ("question", "reference")):
            raise ValueError(f"{key} 题面或参考答案发生变化")
        # 第六章对发送的完整 data URL 做摘要。读图阶段失败的记录可能还没有摘要。
        fingerprint = hashlib.sha256(b"data:image/png;base64," + base64.b64encode(png)).hexdigest()
        if row["status"] == "ok" or "image_sha256" in row:
            if row.get("image_sha256") != fingerprint:
                raise ValueError(f"{key} 图像与本地生成版本不符，请核对输入和 PNG 编码环境")
        if row["status"] == "error":
            answers[key] = ""
            errors.append(key)
        elif isinstance(row.get("prediction"), str):
            answers[key] = row["prediction"]
        else:
            raise ValueError(f"{key} 缺少文本预测")
    if dry:
        return {"模式": "仅校验输入和流程，回放参考答案不计分", "失败请求": errors}
    return {"模式": "第六章日志", "模型": rows[0].get("model"), "失败请求": errors, **report(answers)}


def walkthrough() -> None:
    print("手算实验 · 不运行模型")
    # 玩具二维向量和固定词表仅用于算机制，与票据像素无关。
    vectors = [[1, 0], [0, 1]]
    for captions in (vectors, vectors[::-1]):
        _, rows, _, _, _, loss = contrastive_loss(vectors, captions, temperature=1.0)
        print(f"图 1 选文本 1 的概率 {rows[0][0]:.3f}，对称损失 {loss:.3f}")
    _, mask, labels = expand_multimodal_sequence_spec([2, 1, 3, 10, 4], [-100] * 3 + [10, 4], 1, 16)
    print(f"展开后长度 {len(mask)}，监督 (logit 位置, 目标 ID) {supervised_pairs(labels)}")
    for guess in ("58.60", "58.6", "58.61", "55.28"):
        hit = score_prediction(guess, "58.60", "numeric")
        similarity = docvqa_anls(guess, ["58.60"])
        print(f"{guess:>5}  严格抄写={guess == '58.60'}  容差匹配={hit}  ANLS={similarity:.2f}")
    lengths = [20, 68, 20, 68]
    for batches in ([[0, 1], [2, 3]], build_length_grouped_batches(lengths, batch_size=2)):
        print(f"批次 {batches}  填充占比 {compute_padding_waste_ratio(lengths, batches):.2%}")
    compare_rules()


def compare_rules() -> None:
    print("两组人工规则，不运行模型")
    for name, values in [
        ("按明细推算，即使缺行也报金额", ["58.60", "87.90"] * 3),
        ("只认原位置，找不到就拒答", ["58.60", "87.90"] + ["MISSING"] * 4),
    ]:
        result = report(dict(zip(CASES, values)))
        print(name, f"{result['逐题命中']}/{len(CASES)}", result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--brief", action="store_true", help="只看两组规则的分数与错题")
    mode.add_argument("--prepare", type=Path, help="在新目录写入六张 PNG 和 cases.jsonl")
    mode.add_argument("--results", type=Path, help="核对第六章生成的六题 JSONL")
    args = parser.parse_args()
    try:
        if args.brief:
            compare_rules()
        elif args.prepare is not None:
            print(prepare(args.prepare))
        elif args.results is not None:
            result = review(load_results(args.results))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return int(bool(result["失败请求"]))
        else:
            walkthrough()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
