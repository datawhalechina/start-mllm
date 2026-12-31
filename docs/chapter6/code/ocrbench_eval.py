"""评测固定版本的 OCRBench v1。只记录题号、题型与统计信息，默认不保存原文。"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learner_io import validate_output_paths

PARQUET_SHA256 = "d9cc9f488e5310143d8d89956c19d0bdfd71e7089025da5202643f73720df7f5"
TOTAL = 1000
ANSWER_ONLY = "\nGive only the answer, without any explanation."


def matches(prediction, answers, dataset):
    """先复现官方包含匹配，再用相同的归一化规则计算整串相等。"""
    def normalize(text):
        value = text.strip().replace("\n", " ")
        return value.replace(" ", "") if dataset == "HME100k" else value.lower()

    if isinstance(answers, str):
        answers = [answers]
    refs = [normalize(answer) for answer in answers]
    if not refs or not all(refs):
        raise ValueError("参考答案为空")
    pred = normalize(prediction)
    return any(ref in pred for ref in refs), pred in refs


def image_url(blob, max_side):
    from PIL import Image

    with Image.open(io.BytesIO(blob)) as img:
        mime = Image.MIME[img.format]
        resized = max(img.size) > max_side
        if resized:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=95)
            blob, mime = buf.getvalue(), "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(blob).decode("ascii"), resized


def evaluate_one(index, example, client, args):
    row = dict(index=index, category=example["question_type"], correct=False, exact=False,
               finish_reason=None, error=None)
    try:
        url, row["resized"] = image_url(example["image"]["bytes"], args.max_side)
        start = time.perf_counter()
        response = client.chat.completions.create(
            model=args.model, max_tokens=args.max_tokens, temperature=0,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": example["question"] + (ANSWER_ONLY if args.answer_only else "")},
            ]}],
        )
        row["latency_ms"] = round((time.perf_counter() - start) * 1000)
        choice = response.choices[0]
        row["finish_reason"] = choice.finish_reason
        if response.usage:
            row["prompt_tokens"] = response.usage.prompt_tokens
            row["completion_tokens"] = response.usage.completion_tokens
        text = choice.message.content
        if not isinstance(text, str) or not text.strip():
            row["error"] = "empty"
        else:
            row["correct"], row["exact"] = matches(text, example["answer"], example["dataset"])
    except Exception as exc:
        row["error"] = type(exc).__name__  # 不把请求正文、URL 或认证信息写入报告
    return row


def summarize(rows, expected=TOTAL):
    if sorted(r["index"] for r in rows) != list(range(expected)):
        raise ValueError("题号缺失、重复或超出范围")

    def counts(items):
        return dict(n=len(items), correct=sum(r["correct"] for r in items),
                    exact=sum(r["exact"] for r in items),
                    errors=sum(r["error"] is not None for r in items),
                    truncated=sum(r["finish_reason"] == "length" for r in items))

    categories = sorted({r["category"] for r in rows})
    return dict(**counts(rows), resized=sum(r.get("resized", False) for r in rows),
                categories={key: counts([r for r in rows if r["category"] == key])
                            for key in categories})


def compare(paths):
    """核对数据版本和请求参数，逐题统计提示词干预的收益与代价。"""
    runs = []
    for path in paths:
        report = json.loads(path.with_suffix(".summary.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        stats = summarize(rows)
        if report["parquet_sha256"] != PARQUET_SHA256 or any(report[k] != v for k, v in stats.items()):
            raise ValueError("数据版本或逐题统计与报告不符")
        runs.append((report, sorted(rows, key=lambda r: r["index"])))
    (before, base), (after, other) = runs
    if before.get("answer_only", False) or not after["answer_only"]:
        raise ValueError("请依次传入原题和只给答案的结果")
    for key in ("model", "max_tokens", "max_side", "temperature", "concurrency"):
        if before[key] != after[key]:
            raise ValueError(f"两次请求的 {key} 不同")
    if any(a["category"] != b["category"] for a, b in zip(base, other)):
        raise ValueError("同题号的类别不同")
    result = {}
    for key in ("correct", "exact", "truncated"):
        def ids(rows):
            return {r["index"] for r in rows
                    if (r["finish_reason"] == "length" if key == "truncated" else r[key])}

        a, b = ids(base), ids(other)
        result[key] = dict(both=len(a & b), neither=TOTAL - len(a | b),
                           gained=sorted(b - a), lost=sorted(a - b))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BASE", "SHORT"), help="离线配对两个全量 JSONL")
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--output", type=Path, help="逐题 JSONL，旁边生成 .summary.json")
    parser.add_argument("--answer-only", action="store_true", help="给每道题附加只输出答案的要求")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model", default=os.getenv("MODEL_ID", "qwen3vl"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=TOTAL, help="只取前 N 题调试，不能作为全量分数")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(args.compare)))
        return 0
    if not args.parquet or not args.output:
        parser.error("请提供 --parquet 与 --output")
    if min(args.max_side, args.max_tokens, args.concurrency, args.limit) < 1 or args.limit > TOTAL:
        parser.error("参数必须为正数且 limit 不超过 1000")
    summary = args.output.with_suffix(".summary.json")
    validate_output_paths([args.parquet], args.output, summary, overwrite=args.overwrite)
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != PARQUET_SHA256:
        parser.error("数据版本不匹配，请核对第六章指定的 OCRBench v1 文件及 SHA-256")

    import pyarrow.parquet as pq
    from openai import OpenAI

    table = pq.read_table(args.parquet)
    if len(table) != TOTAL:
        parser.error("需要 1000 条数据")
    examples = table.slice(0, args.limit).to_pylist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with OpenAI(base_url=args.base_url, api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
                timeout=120, max_retries=0) as client, args.output.open("w", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            def run(index):
                return evaluate_one(index, examples[index], client, args)

            for row in pool.map(run, range(args.limit)):
                print(json.dumps(row), file=out, flush=True)
                rows.append(row)
                if len(rows) % 25 == 0:
                    print(f"{len(rows)}/{args.limit}", flush=True)

    result = summarize(rows, args.limit)
    result.update(model=args.model, max_tokens=args.max_tokens, max_side=args.max_side,
                  concurrency=args.concurrency, parquet_sha256=PARQUET_SHA256,
                  full_dataset=args.limit == TOTAL, temperature=0, answer_only=args.answer_only)
    report = json.dumps(result, indent=2, ensure_ascii=False)
    summary.write_text(report + "\n", encoding="utf-8")
    print(report)
    return int(result["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
