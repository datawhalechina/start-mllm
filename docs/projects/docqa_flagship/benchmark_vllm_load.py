"""P0 旗舰项目固定负载压测脚本：面向 vLLM / OpenAI 兼容多模态服务。

在固定图片、固定提示词与固定并发度下发送 N 次请求，保存逐条原始 JSONL 日志，
并汇总 QPS、错误率、P50/P95 延迟（ms）与总耗时。支持 --mock 离线自检。

运行示例：
  python docs/projects/docqa_flagship/benchmark_vllm_load.py --mock --num-requests 8 --concurrency 4
  python docs/projects/docqa_flagship/benchmark_vllm_load.py \\
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-4B-Instruct \\
    --image docs/projects/docqa_flagship/images/invoice_table_p1.png \\
    --num-requests 20 --concurrency 4 --output vllm_load_c4.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))

from learner_io import to_data_url


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = max(0, min(len(xs) - 1, math.ceil(p * len(xs)) - 1))
    return xs[k]


def summarize_load(records: list[dict], wall_seconds: float, concurrency: int) -> dict:
    total = len(records)
    ok = [r for r in records if r["status"] == "ok"]
    latencies = [float(r["elapsed_ms"]) for r in ok]
    qps = (len(ok) / wall_seconds) if wall_seconds > 0 else 0.0
    err_rate = ((total - len(ok)) / total) if total else 0.0
    return {
        "concurrency": concurrency,
        "requests": total,
        "ok": len(ok),
        "errors": total - len(ok),
        "error_rate": round(err_rate, 4),
        "wall_seconds": round(wall_seconds, 3),
        "qps": round(qps, 2),
        "p50_ms": round(percentile(latencies, 0.50), 1),
        "p95_ms": round(percentile(latencies, 0.95), 1),
    }


def run_load_test(
    image_path: Path | None,
    question: str,
    *,
    num_requests: int = 12,
    concurrency: int = 4,
    base_url: str | None = None,
    api_key: str | None = None,
    model_id: str | None = None,
    max_tokens: int = 128,
    mock: bool = False,
    output_path: Path | None = None,
) -> dict:
    if num_requests <= 0 or concurrency <= 0:
        raise ValueError("num_requests 与 concurrency 必须为正整数")

    data_url = None
    if not mock:
        if image_path is None:
            raise ValueError("非 mock 模式下必须提供 --image")
        data_url = to_data_url(image_path)
        from openai import OpenAI
        client = OpenAI(
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        )
        model_id = model_id or os.getenv("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")
    else:
        client = None

    def worker(req_idx: int) -> dict:
        t0 = time.perf_counter()
        try:
            if mock:
                time.sleep(0.005)
                text = f"mock-ok-{req_idx}"
            else:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }],
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                text = (resp.choices[0].message.content or "").strip()
            return {
                "request_id": req_idx,
                "status": "ok",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "output_chars": len(text),
                "error": None,
            }
        except Exception as exc:
            return {
                "request_id": req_idx,
                "status": "error",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "output_chars": 0,
                "error": str(exc),
            }

    wall_t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(worker, range(num_requests)))
    wall_s = time.perf_counter() - wall_t0

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
    return summarize_load(records, wall_s, concurrency)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--question", default="请提取图中总金额，只返回数字。")
    parser.add_argument("--num-requests", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mock", action="store_true", help="离线自检模式，不请求真实服务")
    args = parser.parse_args()

    summary = run_load_test(
        args.image,
        args.question,
        num_requests=args.num_requests,
        concurrency=args.concurrency,
        base_url=args.base_url,
        api_key=args.api_key,
        model_id=args.model,
        max_tokens=args.max_tokens,
        mock=args.mock,
        output_path=args.output,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
