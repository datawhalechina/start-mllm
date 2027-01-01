"""在本机验收 InferSSD 的图文服务。只发送仓库生成的合成小票。"""

import argparse
import base64
import hashlib
import http.client
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sample_images import render_receipt


QUESTION = "请只回答小票总金额。"
CASES = {"A": (2, "58.60"), "B": (3, "87.90")}


class CheckError(Exception):
    """服务响应不符合这个练习的约定。"""


def get_json(port, path, timeout=5):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if path == "/health" and response.status == 503:
            return {}
        if response.status != 200:
            raise CheckError(f"{path} 返回 HTTP {response.status}，检查服务和端口")
        data = json.load(response)
        if not isinstance(data, dict):
            raise CheckError(f"{path} 应返回 JSON 对象")
        return data
    finally:
        conn.close()


def probe(port, wait):
    deadline = time.monotonic() + wait
    while True:
        try:
            status = get_json(port, "/health", min(5, max(1, deadline - time.monotonic())))
            if status.get("status") == "ok":
                break
        except (ConnectionError, TimeoutError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CheckError("/health 未就绪，请检查服务日志、端口或增加 --wait")
        time.sleep(min(1, remaining))

    modalities = get_json(port, "/props").get("modalities")
    if not isinstance(modalities, dict) or modalities.get("vision") is not True:
        raise CheckError("/props 未启用 vision，检查模型与 --mmproj 是否配套")
    models = get_json(port, "/v1/models").get("data")
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        raise CheckError("/v1/models 应列出一个模型，请使用本教程的单模型服务")
    name = models[0].get("id")
    if not isinstance(name, str) or not name.strip():
        raise CheckError("/v1/models 缺少模型 ID")
    return name


def read_stream(lines, start):
    """解析此版本每个事件占一个 data 行的 SSE，忽略只有角色或思考的片段。"""
    parts, first, finish = [], None, None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if not isinstance(event, dict) or "error" in event:
            raise CheckError("流中返回错误事件")
        choices = event.get("choices")
        if choices == []:  # 可选的用量尾包
            continue
        if not isinstance(choices, list) or not isinstance(choices[0], dict):
            raise CheckError("流缺少 choices")
        choice = choices[0]
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            raise CheckError("流缺少 delta")
        text = delta.get("content")
        if text is not None:
            if not isinstance(text, str):
                raise CheckError("content 应为文本")
            if first is None and text.strip():
                first = time.perf_counter() - start
            parts.append(text)
        if choice.get("finish_reason") is not None:
            finish = choice["finish_reason"]
    else:
        raise CheckError("流提前中断，未收到 [DONE]")
    if first is None or not finish:
        raise CheckError(f"缺少可见回答或结束原因，finish_reason={finish!r}")
    return {"answer": "".join(parts).strip(), "finish_reason": finish,
            "first_text_s": round(first, 3), "elapsed_s": round(time.perf_counter() - start, 3)}


def send_image(port, model, image, question, max_tokens, timeout):
    url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    content = [{"type": "text", "text": question},
               {"type": "image_url", "image_url": {"url": url}}]
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": content}],
        "temperature": 0, "max_tokens": max_tokens, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise CheckError(f"图文请求返回 HTTP {response.status}，查看服务端日志")
        return read_stream(response, start)
    finally:
        conn.close()


def ask(port, model, case, timeout):
    quantity, expected = CASES[case]
    image = render_receipt(quantity)
    result = send_image(port, model, image, QUESTION, 32, timeout)
    ok = result["finish_reason"] == "stop" and result["answer"] == expected
    return {"case": case, "image_sha256": hashlib.sha256(image).hexdigest(),
            "expected": expected, **result, "ok": ok}


def read_events(file, start=0):
    """只读本次实验所需字段。文件由同机单个服务独占，新记录从上次的文件位置开始。"""
    for seq, line in enumerate(file, start):
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("v") != 1 or row.get("seq") != seq:
            raise CheckError(f"请确认是同一次启动的 JSONL v1，期望 seq={seq}")
        yield row


def mark(file):
    first = next(read_events(file), {})
    values = first.get("values")
    if first.get("ev") != "ssd.settings" or not isinstance(values, dict):
        raise CheckError("事件文件首行应为 ssd.settings")
    sources = values.get("expert.source")
    if not isinstance(sources, list) or not sources:
        raise CheckError("expert.source 为空，检查 --ssd-settings 中的分片列表")
    # 模型载入也可能产生多条逐层事件，只保留游标。
    return 1 + sum(1 for _ in read_events(file, 1))


def summarize_events(file, start):
    graphs, layers, read_bytes = [], 0, 0
    for row in read_events(file, start):
        if row.get("ev") == "ssd.prefill.graph":
            graphs.append(row.get("requested_tokens"))
        if row.get("ev") == "ssd.prefill.layer":
            count = row.get("read_bytes")
            if type(count) is not int or count < 0:
                raise CheckError("无效的逐层 read_bytes")
            layers += 1
            read_bytes += count
    if len(graphs) != 1 or type(graphs[0]) is not int or graphs[0] < 1 or not layers:
        raise CheckError("需恰好一次新图文预填充和逐层事件，检查事件路径、并发、前缀复用和 --ssd-no-layer-events")
    return {"seq_start": start, "requested_tokens": graphs[0],
            "prefill_layer_events": layers, "prefill_read_bytes": read_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18961, help="本机监听端口")
    parser.add_argument("--wait", type=int, default=30, help="等待健康检查的秒数")
    parser.add_argument("--timeout", type=int, default=300, help="图文请求每次网络操作超时秒数")
    parser.add_argument("--events", type=Path, help="核对 35B 服务本次单图请求的本机 JSONL v1 事件")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="只检查服务、视觉能力和模型 ID")
    mode.add_argument("--sequence", choices=("A", "B", "AABA", "BBAB"), default="A")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.wait < 0 or args.timeout <= 0:
        parser.error("端口须在 1～65535 内，等待时间非负，超时须为正")
    if args.events and (args.check_only or len(args.sequence) != 1):
        parser.error("--events 只搭配单图 A 或 B 使用")
    try:
        model = probe(args.port, args.wait)
        print(json.dumps({"health": "ok", "vision": True, "model": model}), flush=True)
        if args.check_only:
            return 0
        passed = True
        for index, case in enumerate(args.sequence, 1):
            if args.events:
                with args.events.open(encoding="utf-8") as file:
                    start = mark(file)
                    result = ask(args.port, model, case, args.timeout)
                    result["events"] = summarize_events(file, start)
            else:
                result = ask(args.port, model, case, args.timeout)
            print(json.dumps({"index": index, **result}, ensure_ascii=False), flush=True)
            passed &= result["ok"]
        return 0 if passed else 1
    except (OSError, http.client.HTTPException, ValueError, CheckError) as exc:
        print(f"验收失败（127.0.0.1:{args.port}）{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
