"""把独占运行目录中的三种服务记录与 GPU 采样按请求核对，生成可公开的数值表。"""

import argparse
import csv
import json
from pathlib import Path
import re

if __package__:
    from .capture import schedule
else:
    from capture import schedule


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def one(pattern, text):
    values = re.findall(pattern, text)
    require(len(values) == 1, f"应当恰好匹配一次 {pattern}")
    return values[0]


def fields(lines, name):
    for line in lines.splitlines():
        if line.startswith(f"[ssd_cpu_prefill_{name}] layer="):
            yield {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)\b", line)}


def layer_stats(events, log, flag, first_n):
    """这一批次和事件顺序仅适用于固定模型、小票、二进制与命令。"""
    layers = [e for e in events if e["ev"] == "ssd.prefill.layer"]
    look = list(fields(log, "lookahead"))
    src = list(fields(log, "sources"))
    expected = [(n, i) for n in (first_n, 512, 97, 4, 4) for i in range(39)] + [(1, 39)]
    require([(e["n_tokens"], e["layer"]) for e in layers] == expected, "预填充事件缺失或批次变化")
    for event, a, b in zip(layers, look, src, strict=True):
        require(event["layer"] == a["layer"] == b["layer"], "层号不一致")
        require(a["enabled"] == flag and a["failed"] == 0, "预读开关或读取失败")
        require(a["issued"] == a["read"], "发出与送达不一致")
        # 跨批回到第 0 层时，前一批为别层发出的预读可能不会进入当前层的使用分类。
        gap = a["read"] - a["used"] - a["unused"]
        require(not gap or (gap > 0 and a["layer"] == a["planned"] == 0), "意外的预读分类差额")
        require(b["vram_routes"] + b["ram_routes"] + b["ssd_routes"] == event["n_tokens"] * 8,
                "来源路由不守恒")
        require(b["vram_routes"] + b["ram_gpu_routes"] + b["ssd_gpu_routes"] == event["gpu_routes"],
                "GPU 路由不匹配")
        require(event["read_bytes"] == b["ssd_bytes"], "逐层按需字节不匹配")
    return dict(layers=len(layers), routes=sum(r["n_tokens"] * 8 for r in layers),
                gpu_routes=sum(r["gpu_routes"] for r in layers),
                demand_bytes=sum(r["read_bytes"] for r in layers),
                arrived=sum(r["read"] for r in look), used=sum(r["used"] for r in look),
                unused=sum(r["unused"] for r in look), used_bytes=sum(r["bytes"] for r in look))


def extract_run(folder, pair, order, flag, sequence, decode=False):
    look, depth = (1, flag * 64) if decode else (flag, 64)
    prompt_n = 696 if decode else 641
    require((folder / "complete").exists(), f"{folder.name} 尚未完成")
    client = json.loads((folder / "client.json").read_text(encoding="utf-8"))
    require((client["pair"], client["order"], client["lookahead"], client["sequence"])
            == (pair, order, look, sequence), "计划与执行顺序不一致")
    with (folder / "gpu.csv").open(encoding="utf-8") as file:
        samples = list(csv.reader(file))
    log = (folder / "server.log").read_text(encoding="utf-8", errors="replace")
    require("offloaded 41/41 layers to GPU" in log and "CLIP using CUDA0 backend" in log, "检查 CUDA 卸载")
    chunks = log.split("processing task, is_child = 0")[1:]
    with (folder / "events.jsonl").open(encoding="utf-8") as file:
        events = [json.loads(line) for line in file]
    require(all(e["seq"] == i and e["v"] == 1 for i, e in enumerate(events)), "事件版本或序号错误")
    require(events and events[0]["ev"] == "ssd.settings", "缺少生效配置")
    settings = events[0]["values"]
    fixed = {"prefill.lookahead": look, "prefetch.depth": depth, "vram.max_slots": 5120,
             "host.headroom_mib": 1536, "vram.reserve_mib": 1536, "vram.budget": "auto"}
    require(len(settings["expert.source"]) == 2 and all(settings[k] == v for k, v in fixed.items()),
            "分片或生效设置不符")
    require(client.get("depth", 64) == depth, "客户端记录与实际解码深度不符")
    rows = client["requests"]
    offsets = [r["seq_start"] for r in rows] + [len(events)]
    for i, (case, r, chunk) in enumerate(zip(sequence, rows, chunks, strict=True)):
        require(case == r["case"], "任务次序不符")
        group = events[offsets[i]:offsets[i+1]]
        require([e["requested_tokens"] for e in group if e["ev"] == "ssd.prefill.graph"] == [prompt_n],
                "新增图事件不符")
        require("truncated = 0" in chunk and "n_tokens_batch = 609" in chunk, "图像未完整执行")
        stats = layer_stats(group, chunk, look, prompt_n - (609 + 4 + 4))
        require(stats["demand_bytes"] == r["prefill_read_bytes"] and stats["layers"] == r["prefill_layer_events"],
                "客户端读到的增量不完整")
        prompt, tokens = one(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", chunk)
        generation, steps = one(r"\n\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens", chunk)
        require(int(tokens) == r["requested_tokens"] == prompt_n, "提示长度或重算范围有变")
        decoded = [e for e in group if e["ev"] == "ssd.place.layer" and e["decode"]]
        require([r["layer"] for r in decoded] == list(range(40)) * (int(steps)-1), "解码层记录缺失")
        extra = {}
        if decode:
            # 解码程序一进程一请求，所以销毁时的进程统计能归到这张图。
            summary = one(r"\[ssd_cpu_sink_prefetch\] reason=destroy (.*)", log)
            counts = {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)\b", summary)}
            require(counts["topk"] == depth and counts["failed"] == 0, "解码预读参数或读取失败")
            extra = {"decode_" + k: counts[k] for k in ("issued", "ready", "cancelled", "hits", "reader_bytes")}
        slots = [int(v) for v in re.findall(r"event=prefill_disarmed .*?slots_after=(\d+)", chunk)]
        ram = [int(v) for v in re.findall(r"ssd_cpu_sink_cache\] reason=\w+.*? capacity_bytes=(\d+)", chunk)]
        require(slots and ram, "未观测到缓存配置")
        start, end = r["before"], r["after"]
        gpu = samples[start["samples"]:end["samples"]]
        require(gpu and end["samples"] <= len(samples), "GPU 采样缺失")
        yield dict(pair=pair, order=order, lookahead=look, depth=depth, pos=i+1, case=case,
                   answer=r["answer"], finish=r["finish_reason"], ready_s=client["ready_s"],
                   first_s=r["first_text_s"], elapsed_s=r["elapsed_s"],
                   encode_ms=one(r"image slice encoded in (\d+) ms", chunk),
                   visual_ms=one(r"image decoded \(batch 1/1\) in (\d+) ms", chunk),
                   prompt_ms=prompt, prompt_n=tokens, decode_ms=generation, decode_n=steps,
                   **stats, **extra, process_read_bytes=end["io"] - start["io"], min_slots=min(slots),
                   max_slots=max(slots), min_ram_bytes=min(ram), max_ram_bytes=max(ram),
                   samples=len(gpu), peak_mib=max(int(s[0]) for s in gpu),
                   peak_util_pct=max(int(s[1]) for s in gpu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    rows = []
    for i, plan in enumerate(schedule(args.pairs, args.decode), 1):
        folder = args.directory / f"run{i:02d}"
        rows.extend(extract_run(folder, *plan, decode=args.decode))
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
