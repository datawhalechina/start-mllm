"""InferSSD 261225.846 六次固定请求的复算练习，仅使用 Python 3.10+ 标准库。"""
import argparse
import csv
import hashlib
import io
from math import isfinite
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CASES = ("slipA", "slipB", "slipC", "typedA", "typedB", "typedC")
# 每段从预填充开始标记到进入解码。中间两项为图像编码结束、图像处理结束。
RANGES = ((1788, 2007, 2234, 2665), (2745, 2958, 3165, 3579),
          (3656, 3865, 4072, 4486), (5059, 5268, 5475, 5889),
          (5939, 6148, 6355, 6769), (6822, 7031, 7238, 7652))
SIZES = (17, 255, 71, 4)
NAMES = ("图前", "图像", "图后第一批", "图后末批")
RAW_SHA256 = "450f01fc9f695b33174c1615804fea8ed9cd115ad3711233a84bf3879614b7a2"
# 只导出数字列。保留四类事件的原始行号以便复核。
COLUMNS = {
    "schedule": "ram_selected_routes ssd_selected_routes",
    "cost": "tokens predicted_us measured_us",
    "sources": ("layer vram_routes ram_experts ram_routes ssd_experts ssd_routes ssd_bytes "
                "ssd_gpu_routes ram_gpu_routes"),
    "lookahead": "planned issued read failed used unused bytes next_planned",
}
FIELDS = ["case", "batch"] + [key for event, fields in COLUMNS.items()
                              for key in (event + "_line", *fields.split())]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(rows):
    """以下强约束只适用于本次归档和当时的核显路径。"""
    require(len(rows) == 6 * 4 * 40, "需要 6 次请求，每次 4 批，每批 40 层")
    last_line = 0
    for i, row in enumerate(rows):
        request, local = divmod(i, 160)
        batch, layer = divmod(local, 40)
        case = CASES[request]
        current = f"{case} 批次 {batch} 层 {layer}"
        require(set(row) == set(FIELDS), current + " 字段有误")
        require(all(isfinite(row[k]) and row[k] >= 0 for k in FIELDS[1:]), current + " 非法数值")
        require((row["case"], row["batch"], row["layer"], row["tokens"]) ==
                (case, batch, layer, SIZES[batch]), current + " 请求、批次、层或位置数有误")
        left, visual_start, visual_end, right = RANGES[request]
        seq = [row[e + "_line"] for e in COLUMNS]
        require(max(last_line, left) < seq[0] < seq[1] < seq[2] < seq[3] < right, current + " 行号乱序")
        require((seq[3] < visual_start if batch == 0 else
                 visual_start < seq[0] and seq[3] < visual_end if batch == 1 else
                 seq[0] > visual_end), current + " 图像事件边界不符")
        last_line = seq[-1]
        require(row["vram_routes"] == row["ram_gpu_routes"] == 0, current + " 计算路径发生变化")
        require(row["ram_routes"] + row["ssd_routes"] == row["tokens"] * 8, current + " 路由未守恒")
        require(8 <= row["ram_experts"] + row["ssd_experts"] <= 256, current + " 专家数越界")
        for src in ("ram", "ssd"):
            n, r = row[src + "_experts"], row[src + "_routes"]
            require(n <= r <= n * row["tokens"], current + " 专家复用次数有误")
            require(row[src + "_selected_routes"] <= r, current + " 调度次数越界")
        require(row["ssd_gpu_routes"] == row["ram_selected_routes"] + row["ssd_selected_routes"],
                current + " 该核显路径的调度与执行统计不一致")
        unit = 1847296 if layer < 8 else 1912832 if layer < 32 else 2314240
        require(row["ssd_bytes"] == row["ssd_experts"] * unit, current + " 按需字节异常")
        require(row["planned"] == (rows[i-1]["next_planned"] if layer else 0), current + " 跨层计划断裂")
        require(layer != 39 or row["next_planned"] == 0, current + " 末层越界")
        require(row["issued"] <= row["planned"] and row["issued"] == row["read"] + row["failed"],
                current + " 预取发出与完成数不符")
        require(row["read"] == row["used"] + row["unused"] and row["used"] <= row["ram_experts"],
                current + " 预取命中计数不符")
        require(row["bytes"] == row["used"] * unit, current + " 被使用的预取字节异常")
        require(row["measured_us"] > 0, current + " 测量时间必须为正")
    return rows


def extract(log):
    """从匹配的本地原日志核对摘录。绝不输出请求内容、机器名或整行日志。"""
    raw = log.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RAW_SHA256, "原始日志哈希不符，不能套用归档行号")
    lines = [""] + raw.decode("utf-8", errors="replace").splitlines()
    rows = []
    for case, (start, a, b, end) in zip(CASES, RANGES):
        require("decode_active=0" in lines[start] and "decode_active=1" in lines[end]
                and "image slice encoded" in lines[a] and "image processed" in lines[b], "边界变化")
        pending = {}
        batch = -1
        for i in range(start, end):
            if "[ssd_cpu_prefill] event=workspace tokens=" in lines[i]:
                batch += 1
            tag = re.search(r"\[ssd_cpu_prefill_(schedule|cost|sources|lookahead)\]", lines[i])
            if not tag:
                continue
            kind = tag[1]
            require(kind not in pending, "多条事件交错")
            pending[kind] = i
            if kind != "lookahead":
                continue
            require(list(pending) == list(COLUMNS), "事件顺序异常")
            row = dict(case=case, batch=batch)
            for event, index in pending.items():
                values = dict(re.findall(r"\b(\w+)=(-?\d+(?:\.\d+)?)", lines[index]))
                row[event + "_line"] = index
                for k in COLUMNS[event].split():
                    row[k] = float(values[k]) if k.endswith("_us") else int(values[k])
                if event == "lookahead":
                    require(row["layer"] == int(values["layer"]), "记录串层")
            rows.append(row)
            pending = {}
        require(not pending and batch == 3, "批次不完整")
    return validate(rows)


def to_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def load():
    with (HERE / "prefill.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, "归档表头变化")
        rows = [{k: v if k == "case" else float(v) if k.endswith("_us") else int(v)
                 for k, v in row.items()} for row in reader]
    return validate(rows)


def stats(rows):
    require(bool(rows), "空样本")
    def total(key):
        return sum(row[key] for row in rows)

    absolute = sum(abs(row["measured_us"] - row["predicted_us"]) for row in rows)
    return dict(route_count=total("ram_routes") + total("ssd_routes"),
                ssd_routes=total("ssd_routes"), ssd_bytes=total("ssd_bytes"),
                ssd_experts=total("ssd_experts"), planned=total("planned"),
                issued=total("issued"), read=total("read"), used=total("used"),
                unused=total("unused"), used_bytes=total("bytes"),
                zero_but_prefetched=sum(r["ssd_bytes"] == 0 and r["used"] > 0 for r in rows),
                gpu_gt_ssd=sum(r["ssd_gpu_routes"] > r["ssd_routes"] for r in rows),
                wape=absolute / total("measured_us"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="默认合计六次请求")
    parser.add_argument("--batch", type=int, choices=range(4), help="按原顺序编号 0 到 3")
    parser.add_argument("--layer", type=int, choices=range(40), metavar="0..39")
    parser.add_argument("--verify-log", type=Path, help="可选，用同一份本地原日志逐项核验")
    args = parser.parse_args()
    rows = load()
    if args.verify_log:
        require(rows == extract(args.verify_log), "与原日志不一致")
        print("960 条记录与原始日志逐项一致")
    chosen = [r for r in rows if (not args.case or r["case"] == args.case)
              and (args.layer is None or args.layer == r["layer"])
              and (args.batch is None or args.batch == r["batch"])]
    for i, name in enumerate((*NAMES, "合计")):
        part = [r for r in chosen if i == 4 or r["batch"] == i]
        if not part:
            continue
        s = stats(part)
        ratio = f'{s["used"]/s["read"]:.2%}' if s["read"] else "无送达"
        print(f'{name} | SSD 来源路由 {s["ssd_routes"]:,}/{s["route_count"]:,} | '
              f'ssd_bytes {s["ssd_bytes"]/2**20:,.2f} MiB | '
              f'用到/送达 {s["used"]:,}/{s["read"]:,}（{ratio}） | '
              f'层耗时预测 WAPE {s["wape"]:.2%} | 零按需且用到预取 {s["zero_but_prefetched"]}')
    if len(chosen) == 1:
        r = chosen[0]
        print(f'GPU 调度核对 {r["ram_selected_routes"]} + {r["ssd_selected_routes"]} '
              f'= {r["ssd_gpu_routes"]}，来源记录在原日志第 {r["sources_line"]} 行。')


if __name__ == "__main__":
    main()
