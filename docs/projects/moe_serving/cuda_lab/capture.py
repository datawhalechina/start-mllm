"""Linux 单机单 GPU。每次启动用一个新 cgroup，逐张送图，原始日志留在本机。"""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check_server

SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=4G", "-p", "MemorySwapMax=0"]
FLAGS = """--host 127.0.0.1 --no-webui --no-warmup -c 4096 -np 1 -ngl 99 -t 4 -tb 4
--timeout 300 --cache-ram 0 --defer-experts --ssd-vram-budget auto
--ssd-vram-reserve-mib 1536 --ssd-vram-max-slots 5120 --ssd-host-headroom-mib 1536""".split()
GPU = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
       "--format=csv,noheader,nounits", "-lms", "200"]


TRANSCRIBE = (
    "Read this receipt. Return just one JSON object with exactly these keys, in this order: "
    "store (name only), date (YYYY-MM-DD), item (name only), quantity, unit_price, subtotal, tax, total. "
    "Use numbers for quantity and the four monetary amounts. Copy printed values. No markdown."
)


def reference(case):
    quantity, subtotal, tax, total = {"A": (2, 55.28, 3.32, 58.60), "B": (3, 82.92, 4.98, 87.90)}[case]
    return dict(store="DEMO STORE", date="2025-03-01", item="BOX", quantity=quantity,
                unit_price=27.64, subtotal=subtotal, tax=tax, total=total)


def transcribe(port, tag, case):
    expected = reference(case)
    image = check_server.render_receipt(expected["quantity"])
    result = check_server.send_image(port, tag, image, TRANSCRIBE, 160, 300)
    try:
        correct = json.loads(result["answer"]) == expected
    except ValueError:
        correct = False
    return dict(case=case, **result, ok=correct and result["finish_reason"] == "stop")


def schedule(pairs, decode=False):
    """每四对覆盖两种启动顺序和两种首图的交叉组合。"""
    for pair in range(1, pairs + 1):
        sequence = "ABA" if (pair - 1) % 4 < 2 else "BAB"
        for order, flag in enumerate((0, 1) if pair % 2 else (1, 0), 1):
            yield pair, order, flag, sequence[:1] if decode else sequence


def wait_ready(proc, port):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"加载失败，查看 server.log，退出码 {proc.returncode}")
        try:
            if check_server.get_json(port, "/health", 3).get("status") == "ok":
                return check_server.probe(port, 5)
        except (ConnectionError, TimeoutError):
            pass
        time.sleep(.25)
    raise TimeoutError("等待模型超时")


def stop(proc, sig):
    if proc.poll() is None:
        proc.send_signal(sig)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def counters(pid, samples):
    io = Path(f"/proc/{pid}/io").read_text().splitlines()
    disk = int(next(line.split()[1] for line in io if line.startswith("read_bytes:")))
    return {"io": disk, "samples": len(samples.read_text().splitlines())}


def capture(path, pair, order, flag, sequence, decode=False):
    lookahead, depth = (1, 64 * flag) if decode else (flag, 64)
    path.mkdir()
    engine, model, proj = [str(Path(os.environ[k]).resolve(strict=True)) for k in ("ENGINE", "M", "P")]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "INFERSSD_"))}
    env["CUDA_VISIBLE_DEVICES"] = "0"
    facts = json.loads(subprocess.check_output([engine, "--ssd-model-facts", model],
                                               env=env, stderr=subprocess.DEVNULL))
    if facts["architecture"] != "qwen4exp" or facts["layers"] != 40 or len(facts["files"]) != 2:
        raise ValueError("请指定 Qwen4-35B-A3B 的第一片 GGUF")
    settings, events = path / "settings.txt", path / "events.jsonl"
    settings.write_text("inferssd-settings 1\nexpert.source = " + json.dumps(facts["files"]) + "\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [engine, "-m", model, "--mmproj", proj, *FLAGS, "--port", str(port),
            "--ssd-settings", str(settings), "--ssd-telemetry", str(events),
            "--ssd-prefill-lookahead", str(lookahead), "--ssd-prefetch-depth", str(depth)]
    meta = dict(pair=pair, order=order, lookahead=lookahead, depth=depth, sequence=sequence, requests=[])
    samples = path / "gpu.csv"
    with samples.open("xb") as gpu, (path / "server.log").open("xb") as log:
        monitor = subprocess.Popen(GPU, stdout=gpu)
        try:
            start = time.perf_counter()
            proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            try:
                tag = wait_ready(proc, port)
                meta["ready_s"] = round(time.perf_counter() - start, 3)
                for case in sequence:
                    with events.open(encoding="utf-8") as file:
                        seq = check_server.mark(file)
                        before = counters(proc.pid, samples)
                        answer = transcribe(port, tag, case) if decode else check_server.ask(port, tag, case, 300)
                        after = counters(proc.pid, samples)
                        stats = check_server.summarize_events(file, seq)
                    meta["requests"].append(dict(**answer, **stats, before=before, after=after))
                    (path / "client.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    print(path.name, case, answer["answer"], answer["elapsed_s"], stats["prefill_layer_events"],
                          flush=True)
            finally:
                stop(proc, signal.SIGINT)
        finally:
            stop(monitor, signal.SIGTERM)
    if proc.returncode:
        raise RuntimeError("服务异常退出，保留本次记录，请查看原始结果")
    if not all(row["ok"] for row in meta["requests"]):
        print("回答未通过，将错误样本保留在实验中", file=sys.stderr)
    (path / "complete").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新的本地实验目录")
    parser.add_argument("--pairs", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--decode", action="store_true", help="固定预填充预读，比较解码预读 0 和 64")
    parser.add_argument("--run", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    runs = list(schedule(args.pairs, args.decode))
    if args.run is not None:
        if not 1 <= args.run <= len(runs):
            parser.error(f"--run 必须在 1 到 {len(runs)} 之间")
        capture(out / f"run{args.run:02d}", *runs[args.run - 1], decode=args.decode)
        return
    out.mkdir(parents=True)
    mode = ["--decode"] if args.decode else []
    for i in range(1, len(runs) + 1):
        subprocess.run([*SCOPE, sys.executable, str(Path(__file__).resolve()), "--out", str(out),
                        "--pairs", str(args.pairs), "--run", str(i), *mode], check=True)


if __name__ == "__main__":
    main()
