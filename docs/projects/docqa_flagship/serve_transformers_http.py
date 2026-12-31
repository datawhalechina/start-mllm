"""本机轻量 OpenAI 兼容 HTTP 服务（复用 Transformers 推理与 8GB 图像尺寸预算）。

设计目的：在 Windows / 8GB 单卡无 vLLM 环境下，提供标准的 `127.0.0.1` HTTP 接口
（`GET /health`、`GET /metrics`、`POST /v1/chat/completions`），供压测客户端与 Web Demo 调用，
并在响应中返回真实排队时间（queue_ms）、推理时间（infer_ms）与峰值显存（peak_vram_mb）。

运行：
    # 离线模拟模式（供 CI 校验协议与并发排队）
    python docs/projects/docqa_flagship/serve_transformers_http.py --mock --port 8000

    # 本机 RTX 4060 8GB 真实服务
    python docs/projects/docqa_flagship/serve_transformers_http.py \
      --model output/models/Qwen3-VL-2B-Instruct --max-image-side 1280 --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_docqa_benchmark import _build_transformers_caller


class InferenceEngine:
    """线程安全的单卡串行执行器：并发请求在锁外排队并精确记录 queue_ms 与 infer_ms。"""

    def __init__(self, model_id: str, *, max_image_side: int = 1280, mock: bool = False):
        self.model_id = model_id
        self.max_image_side = max_image_side
        self.mock = mock
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        if mock:
            self._call_fn = lambda _msgs, _rec: ("MOCK_HTTP_OK", "stop")
            self._peak_vram_fn = lambda: 0.0
        else:
            self._call_fn, self._peak_vram_fn = _build_transformers_caller(
                model_id, max_image_side=max_image_side, return_finish_reason=True,
            )

    def chat_completion(self, messages: list[dict], *, max_tokens: int = 256) -> dict:
        t_arrive = time.perf_counter()
        with self._lock:
            t_start = time.perf_counter()
            queue_ms = round((t_start - t_arrive) * 1000.0, 2)
            self.requests_total += 1
            try:
                if self.mock:
                    time.sleep(0.03)
                answer, reason = self._call_fn(messages, {"max_new_tokens": max_tokens})
                if not answer.strip():
                    raise RuntimeError("empty model reply")
                infer_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                total_ms = round((time.perf_counter() - t_arrive) * 1000.0, 2)
                peak_vram = self._peak_vram_fn()
                return {
                    "id": f"chatcmpl-local-{self.requests_total}",
                    "object": "chat.completion",
                    "model": self.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": reason,
                        }
                    ],
                    "x_timing": {
                        "queue_ms": queue_ms,
                        "infer_ms": infer_ms,
                        "total_ms": total_ms,
                        "peak_vram_mb": peak_vram,
                    },
                }
            except Exception:
                self.errors_total += 1
                raise

    def metrics(self) -> dict:
        return {
            "model": self.model_id,
            "max_image_side": self.max_image_side,
            "mock": self.mock,
            "requests_total": self.requests_total,
            "errors_total": self.errors_total,
            "peak_vram_mb": self._peak_vram_fn(),
        }


def make_http_server(host: str, port: int, engine: InferenceEngine) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": engine.model_id})
                return
            if self.path == "/metrics":
                self._send_json(200, engine.metrics())
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("invalid request size")
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict) or req.get("model", engine.model_id) != engine.model_id:
                    raise ValueError("unknown model")
                limit = req.get("max_tokens", 256)
                if type(limit) is not int or not 1 <= limit <= 256:
                    raise ValueError("max_tokens must be an integer in [1, 256]")
                if req.get("temperature", 0) != 0 or req.get("stream", False):
                    raise ValueError("only greedy, non-streaming generation supported")
                messages = req.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": "messages must be a non-empty list"})
                    return
                for msg in messages:
                    if not isinstance(msg, dict) or not isinstance(msg.get("content"), (str, list)):
                        raise ValueError("invalid message")
                    if isinstance(msg["content"], list):
                        for item in msg["content"]:
                            if not isinstance(item, dict) or item.get("type") not in ("text", "image_url"):
                                raise ValueError("invalid content")
                            if item["type"] == "image_url":
                                image = item.get("image_url")
                                if not isinstance(image, dict) or not str(image.get("url")).startswith("data:image/"):
                                    raise ValueError("local server requires embedded image data")
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            try:
                resp = engine.chat_completion(messages, max_tokens=limit)
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="output/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--max-image-side", type=int, default=1280)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    engine = InferenceEngine(args.model, max_image_side=args.max_image_side, mock=args.mock)
    server = make_http_server(args.host, args.port, engine)
    print(f"[Local HTTP Server] listening on http://{args.host}:{args.port} (model={args.model}, max_image_side={args.max_image_side}, mock={args.mock})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
