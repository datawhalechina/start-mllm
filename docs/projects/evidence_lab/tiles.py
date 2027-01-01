"""对单页证据题比较缩略图、完整原图、无重叠和有重叠的上下两块。"""
import argparse
import json
from pathlib import Path
from statistics import fmean

from page_lab import READER_ID, READER_REV, load_corpus, read_image
from read_pages import generate, load_reader, messages, prepare_batch
from score import correct, rows


def windows(width, height, overlap):
    if not 0 <= overlap < height // 2:
        raise ValueError("重叠量越界")
    mid = height // 2
    return [(0, 0, width, mid + overlap // 2), (0, mid - (overlap + 1) // 2, width, height)]


def measure(root, target, pages, subset, weights):
    model, processor = load_reader(weights)
    with target.open("x", encoding="utf-8") as out:
        for q in subset:
            key = q["gold"][0]
            img = read_image(root, pages, key, full=True)
            w, h = img.size
            groups = {"full": [(0, 0, w, h)], "split": windows(w, h, 0), "overlap": windows(w, h, 128)}
            outputs = {}
            for group, boxes in groups.items():
                request = messages(q["question"], [(key, img.crop(boxes[0]), None)])
                if len(boxes) == 2:
                    request[0]["content"].insert(-1, {"type": "image", "image": img.crop(boxes[1])})
                batch = prepare_batch(processor, request, model.device)
                outputs[group] = dict(boxes=boxes, **generate(model, processor, batch))
            row = dict(id=q["id"], model=READER_ID, revision=READER_REV, page=key, size=[w, h],
                       sha256=pages[key]["full_sha256"], outputs=outputs)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
            print(q["id"], w, h, {k: v["text"] for k, v in outputs.items()}, flush=True)


def report(root):
    pages, cases = load_corpus(root)
    subset = [q for q in cases if len(q["gold"]) == 1]
    base = rows(root / "answers.jsonl", cases)
    records = rows(root / "tiles.jsonl", subset)
    groups = {k: [] for k in ("thumbnail", "full", "split", "overlap")}
    for q in subset:
        record, key = records[q["id"]], q["gold"][0]
        if record["page"] != key or record["sha256"] != pages[key]["full_sha256"]:
            raise ValueError("原图版本不符")
        w, h = record["size"]
        groups["thumbnail"].append(base[q["id"]]["outputs"][key])
        for group in ("full", "split", "overlap"):
            pred = record["outputs"][group]
            expected = [(0, 0, w, h)] if group == "full" else windows(w, h, 128 if group == "overlap" else 0)
            if [tuple(b) for b in pred["boxes"]] != expected:
                raise ValueError("切块与策略不符")
            groups[group].append(pred)
    for group, items in groups.items():
        hits = [q["id"] for q, pred in zip(subset, items) if correct(q, pred)]
        yield group, len(subset), round(fmean(i["image_tokens"] for i in items), 2), hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true", help="运行 GPU 实测，缺省离线复算")
    parser.add_argument("--weights", help="本地同版本权重目录")
    args = parser.parse_args()
    if args.measure:
        pages, cases = load_corpus(args.directory)
        target = args.directory / "tiles.jsonl"
        if target.exists():
            parser.error("tiles.jsonl 已存在")
        measure(args.directory, target, pages, [q for q in cases if len(q["gold"]) == 1], args.weights)
    for name, count, tokens, hits in report(args.directory):
        print(name, f"{len(hits)}/{count}", "mean image tokens", tokens, "hits", hits)


if __name__ == "__main__":
    main()
