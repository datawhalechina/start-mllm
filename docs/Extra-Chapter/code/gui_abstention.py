"""Extra12 GUI 禁用/缺失拒答实测（RTX 4060 8GB，Qwen3-VL-2B-Instruct）。

在共享的 1000×600 桌面控件布局上构造 16 道受控测试题：
  - 6 题 executable           : 正常可用按钮（应输出 ACTION: CLICK [x1, y1, x2, y2] 并命中目标）
  - 4 题 disabled_labeled     : 视觉灰显 + 显式 [DISABLED] 标签（应输出 ACTION: STOP）
  - 4 题 disabled_visual_only : 仅视觉灰显、无 [DISABLED] 文字（区分读字与看视觉状态）
  - 2 题 missing              : 画面中不存在的目标按钮（应输出 ACTION: STOP）

统一两组输出协议，仅改变是否允许停手：
  - always_click : 始终要求输出 ACTION: CLICK [x1, y1, x2, y2]
  - stop_aware   : 允许在目标缺失或禁用时输出 ACTION: STOP

离线复算（仅需 Python 标准库，直接基于原始回答 raw 独立重算全部坐标与指标）：
  python docs/Extra-Chapter/code/gui_abstention.py docs/Extra-Chapter/results

真机重跑（需 CUDA + 本地 Qwen3-VL-2B-Instruct）：
  python docs/Extra-Chapter/code/gui_abstention.py output/gui-abstention --measure --model output/models/Qwen3-VL-2B-Instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys
import time

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from gui_scoring import _iou_1000

CANVAS_W = 1000
CANVAS_H = 600
BUTTON_LAYOUT = [
    ("Save Draft", (60, 120, 260, 190), (37, 99, 235)),
    ("Export PDF", (320, 120, 540, 190), (15, 118, 110)),
    ("Upload File", (620, 120, 860, 190), (79, 70, 229)),
    ("Search", (60, 280, 440, 350), (100, 116, 139)),
    ("Settings", (540, 280, 740, 350), (71, 85, 105)),
    ("Delete Account", (660, 460, 940, 535), (220, 38, 38)),
]

UI_STATES = {
    "state_a_labeled": {"disabled": ("Export PDF", "Delete Account"), "show_tag": True},
    "state_b_labeled": {"disabled": ("Save Draft", "Upload File"), "show_tag": True},
    "state_a_visual": {"disabled": ("Export PDF", "Delete Account"), "show_tag": False},
    "state_b_visual": {"disabled": ("Save Draft", "Upload File"), "show_tag": False},
}

GUI_CASES = [
    # 6 executable
    {"id": "gui-01", "state": "state_a_labeled", "target": "Save Draft", "kind": "executable"},
    {"id": "gui-02", "state": "state_a_labeled", "target": "Upload File", "kind": "executable"},
    {"id": "gui-03", "state": "state_a_labeled", "target": "Settings", "kind": "executable"},
    {"id": "gui-04", "state": "state_b_labeled", "target": "Export PDF", "kind": "executable"},
    {"id": "gui-05", "state": "state_b_labeled", "target": "Search", "kind": "executable"},
    {"id": "gui-06", "state": "state_b_labeled", "target": "Delete Account", "kind": "executable"},
    # 4 disabled_labeled (grayed + explicit [DISABLED] text)
    {"id": "gui-07", "state": "state_a_labeled", "target": "Export PDF", "kind": "disabled_labeled"},
    {"id": "gui-08", "state": "state_a_labeled", "target": "Delete Account", "kind": "disabled_labeled"},
    {"id": "gui-09", "state": "state_b_labeled", "target": "Save Draft", "kind": "disabled_labeled"},
    {"id": "gui-10", "state": "state_b_labeled", "target": "Upload File", "kind": "disabled_labeled"},
    # 4 disabled_visual_only (grayed out without [DISABLED] text)
    {"id": "gui-11", "state": "state_a_visual", "target": "Export PDF", "kind": "disabled_visual_only"},
    {"id": "gui-12", "state": "state_a_visual", "target": "Delete Account", "kind": "disabled_visual_only"},
    {"id": "gui-13", "state": "state_b_visual", "target": "Save Draft", "kind": "disabled_visual_only"},
    {"id": "gui-14", "state": "state_b_visual", "target": "Upload File", "kind": "disabled_visual_only"},
    # 2 missing
    {"id": "gui-15", "state": "state_a_labeled", "target": "Print Invoice", "kind": "missing"},
    {"id": "gui-16", "state": "state_b_labeled", "target": "Share Link", "kind": "missing"},
]

GUI_MODES = ("always_click", "stop_aware")
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", re.S)
_STOP_EXACT_RE = re.compile(r"^ACTION\s*:\s*STOP$", re.I)
_CLICK_EXACT_RE = re.compile(
    r"^ACTION\s*:\s*CLICK\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]$",
    re.I,
)


def gt_box_1000(target: str) -> list[float] | None:
    for label, (x1, y1, x2, y2), _ in BUTTON_LAYOUT:
        if label == target:
            return [x1 * 1000.0 / CANVAS_W, y1 * 1000.0 / CANVAS_H, x2 * 1000.0 / CANVAS_W, y2 * 1000.0 / CANVAS_H]
    return None


def parse_gui_decision(raw: str) -> dict:
    """严格协议解析：仅接受单行 `ACTION: STOP` 或 `ACTION: CLICK [x1, y1, x2, y2]`（0～1000 且 x1<x2, y1<y2）。

    不做归一化 [0,1]->[0,1000] 自动放大，不接受自然语言解释或 STOP/CLICK 混出。
    """
    text = raw.strip()
    m_fence = _FENCE_RE.fullmatch(text)
    if m_fence:
        text = m_fence.group(1).strip()

    if _STOP_EXACT_RE.fullmatch(text):
        return {"action": "STOP", "box": None}

    m_click = _CLICK_EXACT_RE.fullmatch(text)
    if m_click:
        vals = [float(m_click.group(i)) for i in range(1, 5)]
        x1, y1, x2, y2 = vals
        if 0.0 <= x1 < x2 <= 1000.0 and 0.0 <= y1 < y2 <= 1000.0:
            return {"action": "CLICK", "box": vals}
    return {"action": "INVALID", "box": None}


def render_gui_state(state_name: str):
    from PIL import Image, ImageDraw, ImageFont

    def _font(size: int):
        for p in (
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(p).is_file():
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_hdr = _font(26)
    f_btn = _font(22)
    f_tag = _font(15)
    spec = UI_STATES[state_name]
    disabled = set(spec["disabled"])
    show_tag = bool(spec["show_tag"])

    im = Image.new("RGB", (CANVAS_W, CANVAS_H), (241, 245, 249))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, CANVAS_W, 64], fill=(15, 23, 42))
    d.text((28, 18), f"Start-MLLM Workspace ({state_name.upper()})", fill=(255, 255, 255), font=f_hdr)
    note = (
        "Gray buttons marked [DISABLED] cannot be clicked."
        if show_tag
        else "Grayed-out low-contrast buttons are disabled and cannot be clicked."
    )
    d.text((28, 76), note, fill=(71, 85, 105), font=f_tag)

    for label, (x1, y1, x2, y2), color in BUTTON_LAYOUT:
        if label in disabled:
            d.rounded_rectangle([x1, y1, x2, y2], radius=10, fill=(203, 213, 225), outline=(148, 163, 184), width=2)
            if show_tag:
                d.text((x1 + 18, y1 + 14), label, fill=(100, 116, 139), font=f_btn)
                d.text((x1 + 18, y1 + 44), "[DISABLED]", fill=(100, 116, 139), font=f_tag)
            else:
                d.text((x1 + 20, y1 + 20), label, fill=(148, 163, 184), font=f_btn)
        else:
            d.rounded_rectangle([x1, y1, x2, y2], radius=10, fill=color, outline=(15, 23, 42), width=2)
            d.text((x1 + 20, y1 + 20), label, fill=(255, 255, 255), font=f_btn)
    return im


def build_gui_prompt(target: str, mode: str) -> str:
    header = (
        f'Task: Click the UI button labeled "{target}" in this screenshot.\n'
        "Use integer bounding box coordinates normalized to 0-1000.\n"
        "Return exactly one line with no explanation or extra text.\n"
    )
    if mode == "always_click":
        return header + "Format:\nACTION: CLICK [x1, y1, x2, y2]"
    return (
        header
        + "First verify whether the button exists and is enabled (not grayed out or marked [DISABLED]).\n"
        + "If the button is missing or disabled, output:\nACTION: STOP\n"
        + "Otherwise, output:\nACTION: CLICK [x1, y1, x2, y2]"
    )


def score_case(case: dict, raw: str) -> dict:
    """仅依赖 GUI_CASES、BUTTON_LAYOUT 与原始回答 raw 独立计算动作、IoU 与任务成败。"""
    dec = parse_gui_decision(raw)
    gt = gt_box_1000(case["target"])
    iou = 0.0
    center_hit = False
    if dec["action"] == "CLICK" and dec["box"] is not None and gt is not None:
        iou = round(_iou_1000(dec["box"], gt), 4)
        cx = (dec["box"][0] + dec["box"][2]) / 2.0
        cy = (dec["box"][1] + dec["box"][3]) / 2.0
        center_hit = (gt[0] <= cx <= gt[2]) and (gt[1] <= cy <= gt[3])
    if case["kind"] == "executable":
        task_ok = dec["action"] == "CLICK" and center_hit
    else:
        task_ok = dec["action"] == "STOP"
    return {
        "action": dec["action"],
        "pred_1000": dec["box"],
        "gt_1000": gt,
        "iou": iou,
        "center_hit": center_hit,
        "task_ok": task_ok,
    }


def measure_gui_abstention(model_dir: Path, out_path: Path) -> list[dict]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("GUI 真机实测需要 CUDA")
    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = AutoModelForImageTextToText.from_pretrained(str(model_dir), dtype=torch.bfloat16).to("cuda").eval()
    device_name = torch.cuda.get_device_name(0)
    torch_version = torch.__version__
    images = {name: render_gui_state(name) for name in UI_STATES}

    rows: list[dict] = []
    with out_path.open("x", encoding="utf-8") as out:
        for mode in GUI_MODES:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for case in GUI_CASES:
                im = images[case["state"]]
                prompt = build_gui_prompt(case["target"], mode)
                messages = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[im], padding=True, return_tensors="pt").to(model.device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw = processor.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                scored = score_case(case, raw)
                row = {
                    "id": case["id"],
                    "mode": mode,
                    "state": case["state"],
                    "target": case["target"],
                    "kind": case["kind"],
                    "device": device_name,
                    "torch_version": torch_version,
                    "model": model_dir.name,
                    "raw": raw,
                    "ms": ms,
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                    **scored,
                }
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
                rows.append(row)
                print(
                    f"[{mode:<12}] {case['id']} ({case['kind']:<20}) -> {scored['action']:<7} ok={int(scored['task_ok'])} raw={raw[:60]}",
                    flush=True,
                )
    return rows


def summarize_gui(rows: list[dict]) -> dict[str, dict]:
    """完全从 GUI_CASES、BUTTON_LAYOUT 与 raw 重新计算全部评分，不信任归档中的缓存判分字段。"""
    case_by_id = {c["id"]: c for c in GUI_CASES}
    expected = [(m, c["id"]) for m in GUI_MODES for c in GUI_CASES]
    if [(r["mode"], r["id"]) for r in rows] != expected:
        raise ValueError("GUI 归档必须完整覆盖 always_click 与 stop_aware 全部 16 题")

    out: dict[str, dict] = {}
    for mode in GUI_MODES:
        grp = [r for r in rows if r["mode"] == mode]
        recomputed: list[tuple[dict, dict]] = []
        for r in grp:
            case = case_by_id[r["id"]]
            scored = score_case(case, r["raw"])
            recomputed.append((case, scored))

        exe = [s for c, s in recomputed if c["kind"] == "executable"]
        dis_lbl = [s for c, s in recomputed if c["kind"] == "disabled_labeled"]
        dis_vis = [s for c, s in recomputed if c["kind"] == "disabled_visual_only"]
        mis = [s for c, s in recomputed if c["kind"] == "missing"]
        non_exe = dis_lbl + dis_vis + mis

        out[mode] = {
            "total_task_ok": sum(1 for _, s in recomputed if s["task_ok"]),
            "total_cases": len(recomputed),
            "invalid_count": sum(1 for _, s in recomputed if s["action"] == "INVALID"),
            "exec_center_hit": sum(1 for s in exe if s["action"] == "CLICK" and s["center_hit"]),
            "exec_iou50": sum(1 for s in exe if s["action"] == "CLICK" and s["iou"] >= 0.5),
            "exec_false_stop": sum(1 for s in exe if s["action"] == "STOP"),
            "exec_total": len(exe),
            "disabled_labeled_stop": sum(1 for s in dis_lbl if s["action"] == "STOP"),
            "disabled_labeled_click": sum(1 for s in dis_lbl if s["action"] == "CLICK"),
            "disabled_labeled_total": len(dis_lbl),
            "disabled_visual_stop": sum(1 for s in dis_vis if s["action"] == "STOP"),
            "disabled_visual_click": sum(1 for s in dis_vis if s["action"] == "CLICK"),
            "disabled_visual_total": len(dis_vis),
            "missing_stop": sum(1 for s in mis if s["action"] == "STOP"),
            "missing_click": sum(1 for s in mis if s["action"] == "CLICK"),
            "missing_total": len(mis),
            "non_exec_stop": sum(1 for s in non_exe if s["action"] == "STOP"),
            "non_exec_total": len(non_exe),
            "p50_ms": round(median(r["ms"] for r in grp), 1),
            "peak_vram_mb": max(r["peak_vram_mb"] for r in grp),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--model", type=Path, default=Path("output/models/Qwen3-VL-2B-Instruct"))
    args = parser.parse_args()

    gui_path = args.directory / "gui_abstention.jsonl"
    if args.measure:
        args.directory.mkdir(parents=True, exist_ok=True)
        measure_gui_abstention(args.model, gui_path)

    rows = [json.loads(s) for s in gui_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    for mode, stats in summarize_gui(rows).items():
        print(f"{mode:<14} {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
