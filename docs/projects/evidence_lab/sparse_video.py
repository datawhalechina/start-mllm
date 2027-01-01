"""120 秒 MP4 的稀疏事件对照。先从解码像素判断覆盖，再看原生视频模型能否排对顺序。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile

from read_pages import load_reader
from time_order import COLORS

FPS, SECONDS, SIDE = 8, 120, 128
CLIPS = ("红蓝", "绿黄", "蓝绿", "黄红")
SAMPLES = ((16, 0), (16, 4), (16, 8), (16, 12), (8, 0), (8, 4))
QUESTION = ("视频中先后闪过两个彩色方块。按出现顺序只输出两个颜色汉字，选自红、蓝、绿、黄。"
            "如果没看到两个，只输出 MISSING。")


def event(frame, order):
    if 160 <= frame < 168:
        return order[0]
    if 724 <= frame < 732:
        return order[1]
    return ""


def encode_decode(path, order):
    import numpy as np

    pixels = np.full((FPS * SECONDS, SIDE, SIDE, 3), 128, dtype=np.uint8)
    for i, frame in enumerate(pixels):
        color = event(i, order)
        if color:
            frame[24:104, 24:104] = COLORS[color]
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIDE}x{SIDE}",
                          "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-crf", "18",
                          "-threads", "2", "-pix_fmt", "yuv420p", str(path)], input=pixels.tobytes(), check=True)
    del pixels
    decoded = subprocess.check_output(cmd + ["-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(FPS * SECONDS, SIDE, SIDE, 3)
    # 以中心区域的实际解码颜色作独立检查，不把时间戳直接当成已看到事件。
    centers = frames[:, 40:88, 40:88].mean(axis=(1, 2))
    palette = {"": (128, 128, 128), **COLORS}
    nearest = [min(palette, key=lambda k: np.linalg.norm(rgb - palette[k])) for rgb in centers]
    if nearest != [event(i, order) for i in range(len(frames))]:
        raise ValueError("编码后逐帧颜色与预期不一致")
    return frames, nearest


def predict(model, processor, frames, indices):
    import torch

    message = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": QUESTION}]}]
    text = processor.apply_chat_template(message, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    meta = dict(total_num_frames=len(frames), fps=FPS, frames_indices=indices)
    batch = processor(text=[text], videos=[frames[indices]], video_metadata=[meta],
                      do_sample_frames=False, return_tensors="pt").to(model.device)
    batch.pop("token_type_ids", None)
    grid = batch.video_grid_thw[0].tolist()
    if grid[0] * 2 != len(indices):
        raise ValueError("发生二次抽帧或时间块数不匹配")
    with torch.inference_mode():
        ids = model.generate(**batch, do_sample=False, max_new_tokens=10)[0, batch.input_ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    return dict(text=processor.decode(ids, skip_special_tokens=True), grid=grid,
                finished=bool(ids and ids[-1] in (eos if isinstance(eos, list) else [eos])),
                tokens=int((batch.input_ids == model.config.video_token_id).sum()))


def measure(path, weights):
    model, processor = load_reader(weights)
    with path.open("x", encoding="utf-8") as out, tempfile.TemporaryDirectory() as tmp:
        for n, colors in enumerate(CLIPS):
            for i, order in enumerate([colors, colors[::-1]]):
                frames, seen = encode_decode(Path(tmp) / f"{n}-{i}.mp4", order)
                for stride, phase in SAMPLES:
                    idx = list(range(phase, len(frames), stride))
                    outputs = predict(model, processor, frames, idx)
                    row = dict(order=order, stride=stride, phase=phase,
                               seen=[[k, seen[k]] for k in idx if seen[k]], **outputs)
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                    print(order, stride, phase, row["text"].strip(), flush=True)
                del frames


def report(path):
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    expected = [(s, step, phase) for pair in CLIPS for s in (pair, pair[::-1]) for step, phase in SAMPLES]
    if [(r["order"], r["stride"], r["phase"]) for r in rows] != expected:
        raise ValueError("缺少某个颜色次序或采样条件")
    groups = defaultdict(list)
    for row in rows:
        stride, phase, order = row["stride"], row["phase"], row["order"]
        idx = list(range(phase, FPS * SECONDS, stride))
        visible = [[i, event(i, order)] for i in idx if event(i, order)]
        t, h, w = row["grid"]
        if (row["seen"] != visible or t * 2 != len(idx) or min(h, w) < 2 or h % 2 or w % 2
                or row["tokens"] != t * h * w // 4):
            raise ValueError("采样信息与视频事件不一致")
        prediction = row["text"].strip() if row["finished"] else ""
        groups[stride].append((len(visible) == 2, prediction == order, prediction == "MISSING"))
    for stride, group in groups.items():
        yield dict(stride=stride, n=len(group), both=sum(a for a, _, _ in group),
                   exact=sum(b for _, b, _ in group), supported=sum(a and b for a, b, _ in group),
                   abstain_when_missing=sum(not a and c for a, _, c in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    path = args.directory / "sparse_video.jsonl"
    if args.measure:
        args.directory.mkdir(parents=True, exist_ok=True)
        measure(path, args.weights)
    for row in report(path):
        print(row)


if __name__ == "__main__":
    main()
