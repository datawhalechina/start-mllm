"""在只监听本机的临时 HTTP 服务上，比较相同题集的排队与完成时间。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import ceil
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter

from decode_pruned import decode
from page_lab import load_corpus, read_image
from read_pages import load_reader, messages
from score import correct

CONDITIONS = ((1, "full"), (1, "random"), (4, "random"), (4, "full"))


def measure(root, weights):
    import torch

    pages, cases = load_corpus(root)
    single = [q for q in cases if len(q["gold"]) == 1]
    model, processor = load_reader(weights)
    routes = {f"/{p}/{q['id']}": (p, q) for q in single for p in ("full", "random")}

    @torch.inference_mode()
    def infer(path, arrived):
        queued = perf_counter() - arrived
        policy, q = routes[path]
        key = q["gold"][0]
        request = messages(q["question"], [(key, read_image(root, pages, key, full=True), None)])
        result = decode(model, processor, request, policy)
        return dict(id=q["id"], text=result["text"], finished=result["finished"],
                    queue_ms=round(queued * 1000, 3), compute_ms=result["total_ms"])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in routes:
                self.send_error(404)
                return
            result = worker.submit(infer, self.path, perf_counter()).result()
            payload = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    def fetch(path):
        started = perf_counter()
        client = HTTPConnection(*server.server_address, timeout=180)
        try:
            client.request("GET", path)
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            record = json.loads(response.read())
        finally:
            client.close()
        record["latency_ms"] = round((perf_counter() - started) * 1000, 3)
        return record

    with ThreadPoolExecutor(1) as worker, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            with (root / "service.jsonl").open("x", encoding="utf-8") as out:
                for concurrency, policy in CONDITIONS:
                    paths = [f"/{policy}/{q['id']}" for q in single]
                    fetch(paths[0])
                    with ThreadPoolExecutor(concurrency) as pool:
                        start = perf_counter()
                        records = list(pool.map(fetch, paths))
                        seconds = perf_counter() - start
                    row = dict(concurrency=concurrency, policy=policy, wall_s=round(seconds, 5), rows=records)
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
                    print(concurrency, policy, seconds, flush=True)
        finally:
            server.shutdown()
            listener.join()


def report(root):
    _, cases = load_corpus(root)
    single = [q for q in cases if len(q["gold"]) == 1]
    batches = [json.loads(s) for s in (root / "service.jsonl").read_text("utf-8").splitlines()]
    if tuple((b["concurrency"], b["policy"]) for b in batches) != CONDITIONS:
        raise ValueError("缺少并发条件")
    for batch in batches:
        rows = batch["rows"]
        if ([r["id"] for r in rows] != [q["id"] for q in single]
                or not 0 < batch["wall_s"] < float("inf")):
            raise ValueError("请求与题目集合不符")
        latencies = sorted(r["latency_ms"] for r in rows)
        if any(not (0 <= r["queue_ms"] and 0 < r["compute_ms"]
                    and r["queue_ms"] + r["compute_ms"] <= r["latency_ms"] + .002
                    and r["latency_ms"] <= batch["wall_s"] * 1000 + .01) for r in rows):
            raise ValueError("请求计时异常")
        yield dict(concurrency=batch["concurrency"], policy=batch["policy"],
                   correct=sum(correct(q, r) for q, r in zip(single, rows)),
                   qps=round(len(rows) / batch["wall_s"], 3), p50_ms=round(median(latencies), 1),
                   p95_ms=round(latencies[ceil(len(rows)*.95)-1], 1),
                   queue_ms=round(median(r["queue_ms"] for r in rows), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--weights")
    args = parser.parse_args()
    if args.measure:
        measure(args.directory, args.weights)
    for row in report(args.directory):
        print(row)


if __name__ == "__main__":
    main()
