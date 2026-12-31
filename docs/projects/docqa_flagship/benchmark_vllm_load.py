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
        raise ValueError("空样本没有分位数")
    xs = sorted(values)
    k = max(0, min(len(xs) - 1, math.ceil(p * len(xs)) - 1))
    return xs[k]


def _measurement(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须是非负有限数")
    return float(value)


def summarize_load(records: list[dict], wall_seconds: float, concurrency: int) -> dict:
    """按成功请求统计延迟。QPS 的分母包含失败请求占用的整段墙钟时间。"""
    if not records or concurrency < 1 or _measurement(wall_seconds, "wall_seconds") == 0:
        raise ValueError("压测必须有请求记录、正并发数和正耗时")
    if any(r.get("status") not in ("ok", "error") for r in records):
        raise ValueError("请求 status 应为 ok 或 error")
    if any("mock" in r and not isinstance(r["mock"], bool) for r in records):
        raise ValueError("mock 必须是布尔值")
    if len({r.get("mock") for r in records}) != 1:
        raise ValueError("不能混合不同 mock 标记的请求")
    total = len(records)
    ok = [r for r in records if r["status"] == "ok"]
    latencies = [_measurement(r.get("elapsed_ms"), "elapsed_ms") for r in ok]
    qps = len(ok) / wall_seconds
    err_rate = (total - len(ok)) / total

    def measurements(name: str) -> list[float]:
        return [_measurement(r[name], name) for r in ok if r.get(name) is not None]

    queue_vals = measurements("queue_ms")
    infer_vals = measurements("infer_ms")
    vram_vals = measurements("peak_vram_mb")
    out = {
        "concurrency": concurrency,
        "requests": total,
        "ok": len(ok),
        "errors": total - len(ok),
        "error_rate": round(err_rate, 4),
        # 归档保留计算 QPS 时的原始耗时，避免短压测回放时放大舍入误差。
        "wall_seconds": wall_seconds,
        "qps": round(qps, 2),
        "p50_ms": round(percentile(latencies, 0.50), 1) if ok else None,
        "p95_ms": round(percentile(latencies, 0.95), 1) if ok else None,
    }
    if queue_vals:
        out["queue_p50_ms"] = round(percentile(queue_vals, 0.50), 1)
        out["queue_p95_ms"] = round(percentile(queue_vals, 0.95), 1)
    if infer_vals:
        out["infer_p50_ms"] = round(percentile(infer_vals, 0.50), 1)
        out["infer_p95_ms"] = round(percentile(infer_vals, 0.95), 1)
    if vram_vals:
        out["peak_vram_mb"] = round(max(vram_vals), 1)
    # 缺少 usage 或停止原因时保持未报告，不能当成 0。兼容已有的旧版记录。
    if ok and all(r.get("finish_reason") for r in ok):
        out["length_stops"] = sum(r["finish_reason"] == "length" for r in ok)
    if ok and all(r.get("completion_tokens") is not None for r in ok):
        counts = [r["completion_tokens"] for r in ok]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("completion_tokens 必须为非负整数")
        out["completion_tokens"] = sum(counts)
        out["output_tokens_per_second"] = round(sum(counts) / wall_seconds, 2)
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
    if not question.strip():
        raise ValueError("问题不能为空")
    if output_path is not None:
        summary_path = output_path.with_suffix(".summary.json")
        inputs = {image_path} if image_path is not None else set()
        validate_output_paths(inputs, output_path, summary_path, overwrite=overwrite, flag_name="--output")

    import urllib.request

    data_url = None
    endpoint = ""
    hdrs: dict[str, str] = {"Content-Type": "application/json"}
    if mock:
        model_id = "mock"
    else:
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
            generation = {}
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
                generation["finish_reason"] = data["choices"][0].get("finish_reason")
                tokens = (data.get("usage") or {}).get("completion_tokens")
                if tokens is not None:
                    if type(tokens) is not int or tokens < 0:
                        raise ValueError("invalid completion_tokens")
                    generation["completion_tokens"] = tokens
                xt = data.get("x_timing") or {}
                # 服务端可省略扩展字段。若提供，拒绝异常值，保留该次失败记录。
                queue_ms, infer_ms, peak_vram_mb = (
                    _measurement(xt[k], k) if xt.get(k) is not None else None
                    for k in ("queue_ms", "infer_ms", "peak_vram_mb")
                )
            return {
                "request_id": req_idx,
                "mock": mock,
                "status": "ok",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "queue_ms": queue_ms,
                "infer_ms": infer_ms,
                "peak_vram_mb": peak_vram_mb,
                "output_chars": len(text),
                **generation,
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
    summary["model"] = Path(model_id).name if Path(model_id).is_absolute() else model_id
    summary["question"] = question
    summary["image"] = (image_path.name if image_path.is_absolute() else image_path.as_posix()) if image_path else None
    summary["max_tokens"] = max_tokens

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        summary_path = output_path.with_suffix(".summary.json")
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
    parser.add_argument("--fail-on-error", action="store_true", help="任一请求失败时返回非零退出码，全部失败默认非零")
    parser.add_argument("--mock", action="store_true", help="离线自检模式，不请求真实服务")
    args = parser.parse_args()
    # Python 接口允许给本地服务发送越界参数，测试服务端的错误响应。命令行压测提前拦截。
    if args.max_tokens < 1:
        parser.error("--max-tokens 必须为正整数")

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
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(not summary["ok"] or ((args.fail_on_error or args.mock) and summary["errors"] > 0))


if __name__ == "__main__":
    raise SystemExit(main())
