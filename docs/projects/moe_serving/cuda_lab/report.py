"""复算配对差值和速度，不下载模型也不启动服务。"""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

if __package__:
    from .capture import reference
else:
    from capture import reference

HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    def convert(key, value):
        if key in {"case", "answer", "finish"}:
            return value
        n = float(value) if key.endswith(("_s", "_ms")) else int(value)
        require(isfinite(n) and n >= 0, f"{key} 数值异常")
        return n

    with path.open(encoding="utf-8", newline="") as file:
        return [{k: convert(k, v) for k, v in row.items()} for row in csv.DictReader(file)]


def match(rows, decode=False):
    """按计划配对，不筛掉慢请求或回答错误的请求。"""
    width = 1 if decode else 3
    require(rows and len(rows) % (2 * width) == 0, "缺少运行记录")
    table = {}
    for r in rows:
        pair, order, pos = r["pair"], r["order"], r["pos"]
        key = pair, order, pos
        require(key not in table, "重复的实验记录")
        table[key] = r
        require(1 <= pair <= len(rows) // (2 * width) and order in (1, 2) and 1 <= pos <= width,
                "配对编号越界")
        seq = "ABA" if (pair - 1) % 4 < 2 else "BAB"
        require(r["case"] == seq[pos-1], "换图次序异常")
        flag = int((pair + order) % 2 == 1)
        require((r["lookahead"], r["depth"]) == ((1, 64 * flag) if decode else (flag, 64)),
                "实际开关与顺序不符")
        require(r["min_slots"] == r["max_slots"] == 5120 and 0 < r["min_ram_bytes"] <= r["max_ram_bytes"],
                "检查实际缓存")
        require(r["samples"] > 0 and r["peak_mib"] > 0 and 0 < r["gpu_routes"] <= r["routes"],
                "未验证 GPU 参与")
        require(r["layers"] > 0 and r["prompt_n"] > 0 and r["decode_n"] > 0 and
                r["decode_ms"] > 0 and r["prompt_ms"] > 0 and 0 < r["first_s"] <= r["elapsed_s"],
                "计时或输入记录异常")
        require(r["used"] + r["unused"] <= r["arrived"], "预读分类异常")
        if not r["lookahead"]:
            require(r["arrived"] == r["used_bytes"] == 0, "预填充未关闭")
        if decode:
            require(r["decode_issued"] == r["decode_ready"] + r["decode_cancelled"],
                    "解码预读发出数异常")
        if decode and not r["depth"]:
            require(r["decode_issued"] == r["decode_hits"] == 0, "解码预读未关闭")
    pairs = []
    for pair in range(1, len(rows) // (2 * width) + 1):
        for pos in range(1, width + 1):
            order = 1 if pair % 2 else 2
            a, b = table[pair, order, pos], table[pair, 3-order, pos]
            require(all(a[k] == b[k] for k in ("prompt_n", "layers", "routes")), "配对输入或执行范围不一致")
            pairs.append((a, b))
    return pairs


def compare(pairs, measure):
    """正数代表时间缩短。每对各算一次，不用两列中位数相除。"""
    times = [(measure(a), measure(b)) for a, b in pairs]
    if not times or any(off == 0 for off, _ in times):
        raise ValueError("无配对或关闭组的量为零，无法计算配对百分比")
    changes = [100 * (1 - on / off) for off, on in times]
    return dict(off=median(a for a, _ in times), on=median(b for _, b in times),
                delta=median(changes), low=min(changes), high=max(changes),
                faster=sum(v > 0 for v in changes), n=len(changes))


def metrics(pairs, name, measure):
    if any(measure(off) == 0 for off, _ in pairs):
        print(name, "关闭组存在零值，整组不计算百分比")
        return
    v = compare(pairs, measure)
    print((name + "  关闭 {off:.3f}  开启 {on:.3f}  配对降幅中位数 {delta:+.2f}%"
           "  范围 [{low:+.2f}%, {high:+.2f}%]  变小 {faster}/{n}").format(**v))


def correct(row, decode):
    if row["finish"] != "stop":
        return False
    if not decode:
        return row["answer"] == {"A": "58.60", "B": "87.90"}[row["case"]]
    try:
        return json.loads(row["answer"]) == reference(row["case"])
    except ValueError:
        return False


def show(path, decode):
    rows = load(path)
    pairs = match(rows, decode)
    print(f"{path.name}  答对并正常结束 {sum(correct(r, decode) for r in rows)}/{len(rows)}"
          f"  请求期间整卡采样峰值 {max(r['peak_mib'] for r in rows)} MiB")
    print(f"  就绪时间中位数 {median(r['ready_s'] for r in rows):.3f} s"
          f"  专家主机缓存范围 {min(r['min_ram_bytes'] for r in rows)/2**30:.3f}～"
          f"{max(r['max_ram_bytes'] for r in rows)/2**30:.3f} GiB")
    if decode:
        metrics(pairs, "解码 ms/token", lambda r: r["decode_ms"] / r["decode_n"])
        metrics(pairs, "进程读取 GiB", lambda r: r["process_read_bytes"] / 2**30)
        metrics(pairs, "首段正文 s", lambda r: r["first_s"])
        metrics(pairs, "端到端 s", lambda r: r["elapsed_s"])
        for depth in (0, 64):
            part = [r for r in rows if r["depth"] == depth]
            speed = median(1000 * r["decode_n"] / r["decode_ms"] for r in part)
            print(f"  depth={depth}  生成 {speed:.2f} token/s  发出 {sum(r['decode_issued'] for r in part)}"
                  f"  hits {sum(r['decode_hits'] for r in part)}")
        print(f"  配对回答完全一致 {sum(a['answer'] == b['answer'] for a, b in pairs)}/{len(pairs)}")
    else:
        for pos, label in enumerate(("首图", "换图", "换回"), 1):
            part = [(a, b) for a, b in pairs if a["pos"] == pos]
            metrics(part, label + " 提示 ms", lambda r: r["prompt_ms"])
            metrics(part, label + " 端到端 s", lambda r: r["elapsed_s"])
            metrics(part, label + " 按需 GiB", lambda r: r["demand_bytes"] / 2**30)
            metrics(part, label + " 进程读取 GiB", lambda r: r["process_read_bytes"] / 2**30)
        for flag in (0, 1):
            part = [r for r in rows if r["lookahead"] == flag]
            rate = sum(r["gpu_routes"] for r in part) / sum(r["routes"] for r in part)
            speeds = [median(r["prompt_n"] * 1000 / r["prompt_ms"] for r in part if r["pos"] == i)
                      for i in (1, 2, 3)]
            print(f"  lookahead={flag}  GPU 路由 {rate:.2%}  三次提示速度 token/s",
                  *(f"{v:.2f}" for v in speeds))
        read, used, unused = (sum(r[k] for r in rows) for k in ("arrived", "used", "unused"))
        print(f"  送达 {read}  当层使用 {used}  当层未用 {unused}  跨批差额 {read-used-unused}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", type=Path)
    parser.add_argument("--decode", type=Path)
    args = parser.parse_args()
    if not args.prefill and not args.decode:
        args.prefill, args.decode = HERE / "prefill.csv", HERE / "decode.csv"
    if args.prefill:
        show(args.prefill, False)
    if args.decode:
        show(args.decode, True)


if __name__ == "__main__":
    main()
