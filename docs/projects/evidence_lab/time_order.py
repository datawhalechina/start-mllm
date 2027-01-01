"""相同帧集合、相同首尾，仅交换中间事件。用原生视频输入检验时间顺序。"""
import argparse
from itertools import combinations
import json
from pathlib import Path

from page_lab import READER_ID, READER_REV
from read_pages import load_reader

COLORS = {"红": (240, 25, 25), "蓝": (10, 45, 235), "绿": (0, 185, 0), "黄": (255, 220, 0)}
FPS = 4
QUESTION = "灰色背景上先后出现了两个不同颜色的方块。最先出现的是哪种颜色？只回答红、蓝、绿、黄中的一个字。"


def sequence(a, b):
    return ["", "", a, a, b, b, "", ""]


def frame_pixels(name):
    import numpy as np

    image = np.full((224, 224, 3), 128, dtype="uint8")
    if name:
        image[48:176, 48:176] = COLORS[name]
    return image


def predict(model, processor, frames):
    import numpy as np
    import torch

    video = np.stack([frame_pixels(f) for f in frames])
    message = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": QUESTION}]}]
    prompt = processor.apply_chat_template(message, add_generation_prompt=True,
                                           enable_thinking=False, tokenize=False)
    metadata = dict(total_num_frames=len(video), fps=FPS, frames_indices=list(range(len(video))))
    batch = processor(text=[prompt], videos=[video], video_metadata=[metadata],
                      do_sample_frames=False, return_tensors="pt").to(model.device)
    batch.pop("token_type_ids", None)
    grid = batch.video_grid_thw[0].tolist()
    if grid[0] != 4 or "pixel_values_videos" not in batch:
        raise ValueError("预处理未保留 4 组时序块")
    with torch.inference_mode():
        ids = model.generate(**batch, do_sample=False, max_new_tokens=8)[0, batch.input_ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    return dict(frames=frames, grid=grid, video_tokens=int((batch.input_ids == model.config.video_token_id).sum()),
                text=processor.decode(ids, skip_special_tokens=True),
                finished=bool(ids and ids[-1] in (eos if isinstance(eos, list) else [eos])))


def report(data):
    if (data["question"], data["colors"], data["fps"], data["model"], data["revision"]) != (
        QUESTION, {k: list(v) for k, v in COLORS.items()}, FPS, READER_ID, READER_REV
    ):
        raise ValueError("实验条件不符")
    hits = paired = changed = 0
    expected = [sequence(a, b) for a, b in combinations(COLORS, 2)]
    if len(data["runs"]) != 2 * len(expected):
        raise ValueError("缺少正放或倒放")
    for idx, frames in enumerate(expected):
        ab, ba = data["runs"][2*idx:2*idx+2]
        if (ab["frames"] != frames or ba["frames"] != frames[::-1] or ab["grid"] != ba["grid"]
                or ab["grid"][0] != 4 or ab["video_tokens"] != ba["video_tokens"] or ab["video_tokens"] < 1):
            raise ValueError("帧序列或预算不匹配")
        left, right = [r["text"].strip() if r["finished"] else "" for r in (ab, ba)]
        first, second = frames[2], frames[4]
        hits += (left == first) + (right == second)
        paired += left == first and right == second
        changed += left in COLORS and right in COLORS and left != right
    return dict(clips=len(expected)*2, correct=hits, pairs=len(expected), paired=paired, changed=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true", help="运行 GPU 实测，缺省离线复算")
    parser.add_argument("--weights", help="本地同版本权重目录")
    args = parser.parse_args()
    path = args.directory / "order.json"
    if args.measure:
        if path.exists():
            parser.error("order.json 已存在")
        model, processor = load_reader(args.weights)
        runs = []
        for a, b in combinations(COLORS, 2):
            for frames in [sequence(a, b), sequence(b, a)]:
                result = predict(model, processor, frames)
                print(result, flush=True)
                runs.append(result)
        data = dict(question=QUESTION, colors=COLORS, fps=FPS, model=READER_ID, revision=READER_REV, runs=runs)
        with path.open("x", encoding="utf-8") as out:
            print(json.dumps(data, ensure_ascii=False, indent=2), file=out)
    print(report(json.loads(path.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
