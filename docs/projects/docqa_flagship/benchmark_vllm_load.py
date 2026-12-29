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

from learner_io import to_data_url, validate_output_paths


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
    queue_vals = [float(r["queue_ms"]) for r in ok if r.get("queue_ms") is not None]
    infer_vals = [float(r["infer_ms"]) for r in ok if r.get("infer_ms") is not None]
    vram_vals = [float(r["peak_vram_mb"]) for r in ok if r.get("peak_vram_mb") is not None]
    out = {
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
    if queue_vals:
        out["queue_p50_ms"] = round(percentile(queue_vals, 0.50), 1)
        out["queue_p95_ms"] = round(percentile(queue_vals, 0.95), 1)
    if infer_vals:
        out["infer_p50_ms"] = round(percentile(infer_vals, 0.50), 1)
        out["infer_p95_ms"] = round(percentile(infer_vals, 0.95), 1)
    if vram_vals:
        out["peak_vram_mb"] = round(max(vram_vals), 1)
    return out


def run_load_test(
    image_path: Path | None,
    question: str,
    *,
    num_requests: int = 12,
    concurrency: int = 4,
    warmup_requests: int = 0,
    base_url: str | None = None,
    api_key: str | None = None,
    model_id: str | None = None,
    max_tokens: int = 128,
    mock: bool = False,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> dict:
    if num_requests <= 0 or concurrency <= 0:
        raise ValueError("num_requests 与 concurrency 必须为正整数")
    if warmup_requests < 0:
        raise ValueError("warmup_requests 必须 >= 0")
    if output_path is not None:
        summary_path = output_path.with_suffix(".summary.json")
        inputs = {image_path} if image_path is not None else set()
        validate_output_paths(inputs, output_path, summary_path)
        if not overwrite and (output_path.exists() or summary_path.exists()):
            raise FileExistsError(f"Output already exists: {output_path}; pass --overwrite to replace")

    import urllib.request

    data_url = None
    endpoint = ""
    hdrs: dict[str, str] = {"Content-Type": "application/json"}
    if not mock:
        if image_path is None:
            raise ValueError("非 mock 模式下必须提供 --image")
        data_url = to_data_url(image_path)
        root_url = (base_url or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        endpoint = root_url + "/chat/completions"
        key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")
        if key:
            hdrs["Authorization"] = f"Bearer {key}"
        model_id = model_id or os.getenv("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")

    def worker(req_idx: int) -> dict:
        t0 = time.perf_counter()
        try:
            queue_ms = None
            infer_ms = None
            peak_vram_mb = None
            if mock:
                time.sleep(0.005)
                text = f"mock-ok-{req_idx}"
            else:
                body = json.dumps({
                    "model": model_id,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }).encode("utf-8")
                req = urllib.request.Request(endpoint, data=body, headers=hdrs, method="POST")
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = (data["choices"][0]["message"].get("content") or "").strip()
                if not text:
                    raise ValueError("empty model reply")
                xt = data.get("x_timing") or {}
                queue_ms = xt.get("queue_ms")
                infer_ms = xt.get("infer_ms")
                peak_vram_mb = xt.get("peak_vram_mb")
            return {
                "request_id": req_idx,
                "mock": mock,
                "status": "ok",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "queue_ms": queue_ms,
                "infer_ms": infer_ms,
                "peak_vram_mb": peak_vram_mb,
                "output_chars": len(text),
                "answer_preview": text[:80],
                "error": None,
            }
        except Exception as exc:
            return {
                "request_id": req_idx,
                "mock": mock,
                "status": "error",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "output_chars": 0,
                "error": str(exc),
            }

    for w_idx in range(warmup_requests):
        result = worker(-(w_idx + 1))
        if result["status"] != "ok":
            raise RuntimeError(f"warmup {w_idx + 1} failed: {result['error']}")

    wall_t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(worker, range(num_requests)))
    wall_s = time.perf_counter() - wall_t0

    summary = summarize_load(records, wall_s, concurrency)
    summary["mock"] = mock
    summary["warmup_requests"] = warmup_requests
    summary["model"] = Path(model_id).name if model_id and Path(model_id).is_absolute() else model_id or "mock"
    summary["question"] = question
    summary["image"] = (image_path.name if image_path.is_absolute() else image_path.as_posix()) if image_path else None
    summary["max_tokens"] = max_tokens

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--question", default="请提取图中总金额，只返回数字。")
    parser.add_argument("--num-requests", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=0, help="正式计时前运行的预热请求数（不计入压测统计）")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的输出文件")
    parser.add_argument("--fail-on-error", action="store_true", help="任一请求失败时返回非零退出码")
    parser.add_argument("--mock", action="store_true", help="离线自检模式，不请求真实服务")
    args = parser.parse_args()

    try:
        summary = run_load_test(
            args.image,
            args.question,
            num_requests=args.num_requests,
            concurrency=args.concurrency,
            warmup_requests=args.warmup,
            base_url=args.base_url,
            api_key=args.api_key,
            model_id=args.model,
            max_tokens=args.max_tokens,
            mock=args.mock,
            output_path=args.output,
            overwrite=args.overwrite,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int((args.fail_on_error or args.mock) and summary["errors"] > 0)
    return int(summary["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
