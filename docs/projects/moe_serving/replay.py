"""用标准库复算一张合成小票的视觉预填充记录，不启动推理服务。"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_trace():
    request = json.loads((ROOT / "receipt.json").read_text(encoding="utf-8"))
    with (ROOT / "layers.csv").open(encoding="utf-8", newline="") as f:
        rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(f)]
    return request, rows


def summarize(request, rows):
    """仅适用于本批次的两个非零来源。共享专家不参与路由计数。"""
    if [row["layer"] for row in rows] != list(range(request["layers"])):
        raise ValueError("请检查是否缺层、重复或层号乱序")
    per_layer = request["visual_positions"] * request["top_k"]
    for row in rows:
        layer = row["layer"]
        if row["vram_routes"] != 0:
            raise ValueError(f"第 {layer} 层还包含显存来源，不能只统计 RAM 与 SSD")
        if row["ram_routes"] + row["ssd_routes"] != per_layer:
            raise ValueError(f"第 {layer} 层路由总数与视觉位置数、每位置选择数不符")
        experts = row["ram_experts"] + row["ssd_experts"]
        if not request["top_k"] <= experts <= request["experts_per_layer"]:
            raise ValueError(f"第 {layer} 层涉及的专家数超出范围")
        for source in ("ram", "ssd"):
            count, routes = row[source + "_experts"], row[source + "_routes"]
            if not 0 <= count <= routes or (count == 0 and routes):
                raise ValueError(f"第 {layer} 层的 {source} 专家数与路由次数矛盾")
    return {
        "routes_per_layer": per_layer,
        "routes": per_layer * len(rows),
        "ssd_routes": sum(row["ssd_routes"] for row in rows),
        "files_bytes": sum(request["files_bytes"].values()),
    }


def main():
    request, rows = load_trace()
    summary = summarize(request, rows)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, choices=range(len(rows)), default=0, metavar="0..39")
    layer = parser.parse_args().layer
    row = rows[layer]
    per_layer = summary["routes_per_layer"]
    print(f'模型和视觉文件 {summary["files_bytes"] / 2**30:.2f} GiB，'
          f'物理内存 {request["physical_ram_bytes"] / 2**30:g} GiB，'
          f'启动时专家缓存容量 {request["expert_cache_startup_bytes"] / 2**30:.2f} GiB')
    print(f'第 {layer} 层 | {request["visual_positions"]} 个视觉位置 × '
          f'{request["top_k"]} 个路由专家 = {per_layer:,} 次选择')
    for source in ("ram", "ssd"):
        experts = row[source + "_experts"]
        routes = row[source + "_routes"]
        print(f"{source.upper()} 来源 | {experts} 个专家 | {routes:,} 次选择 | {routes / per_layer:.2%}")
    print(f'本层引擎记录的 ssd_bytes = {row["ssd_bytes"]:,} B')
    print(f'视觉批次共 {len(rows)} 层 | SSD 来源占 '
          f'{summary["ssd_routes"]:,}/{summary["routes"]:,} = {summary["ssd_routes"] / summary["routes"]:.2%}')


if __name__ == "__main__":
    main()
