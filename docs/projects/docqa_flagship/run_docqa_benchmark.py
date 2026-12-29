"""P0 旗舰文档问答三路线评测器：对比整页（full_page）、OCR 辅助（ocr_assist）与按需裁剪（crop_zoom）。

支持：
  - 连接任意 OpenAI 兼容接口（云端 API 或本地 vLLM 启动的 Qwen3-VL-4B-Instruct）
  - --dry-run 离线冒烟校验（不发网络请求，验证数据读取、三路线消息构造与评分汇总）
  - --compare 汇总多条路线的 JSONL 结果并输出按题型分类准确率 + P50/P95 延迟对比表

运行示例：
  python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page --dry-run
  python docs/projects/docqa_flagship/run_docqa_benchmark.py --route ocr_assist --output results_ocr.jsonl
  python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare results_full.jsonl results_ocr.jsonl results_crop.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))

from learner_io import to_data_url, validate_output_paths

ROUTES = ("full_page", "ocr_assist", "real_ocr", "crop_zoom", "auto_crop")


def _unfilter_png_row(kind: int, data: bytes, previous: bytes, channels: int) -> bytes:
    """按 PNG 规范第 9 节还原 8 位 RGB/RGBA 扫描行。"""
    if kind == 0:
        return data
    if kind not in (1, 2, 3, 4):
        raise ValueError(f"未知 PNG 滤波类型：{kind}")
    row = bytearray(data)
    for i, delta in enumerate(data):
        left = row[i - channels] if i >= channels else 0
        above = previous[i]
        if kind == 1:  # Sub
            predictor = left
        elif kind == 2:  # Up
            predictor = above
        elif kind == 3:  # Average
            predictor = (left + above) // 2
        else:  # Paeth，距离相同则按左、上、左上的顺序选择
            corner = previous[i - channels] if i >= channels else 0
            p = left + above - corner
            dl, da, dc = abs(p - left), abs(p - above), abs(p - corner)
            if dl <= da and dl <= dc:
                predictor = left
            else:
                predictor = above if da <= dc else corner
        row[i] = (delta + predictor) % 256
    return bytes(row)


def crop_png_normalized(image_path: Path, bbox: list[float]) -> str:
    """按归一化框 [x1, y1, x2, y2] 裁剪图像并返回 PNG data URL（优先 Pillow，无 Pillow 时纯标准库 PNG 回退）。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]

    def pixel_box(width: int, height: int) -> tuple[int, int, int, int]:
        # 小图的起点可能四舍五入到右边界或下边界，至少保留一个图内像素。
        left = max(0, min(width - 1, round(x1 * width)))
        top = max(0, min(height - 1, round(y1 * height)))
        right = max(left + 1, min(width, round(x2 * width)))
        bottom = max(top + 1, min(height, round(y2 * height)))
        return left, top, right, bottom

    try:
        import io
        from PIL import Image

        with Image.open(image_path) as img:
            cropped = img.crop(pixel_box(*img.size)).convert("RGB")
            buf = io.BytesIO()
            cropped.save(buf, format="PNG")
            png_bytes = buf.getvalue()
    except ImportError:
        raw = image_path.read_bytes()
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("非 PNG 图像请安装 Pillow 后裁剪")
        pos = 8
        width = height = color_type = 0
        idat: list[bytes] = []
        while pos + 8 <= len(raw):
            length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
            data = raw[pos + 8:pos + 8 + length]
            pos += 12 + length
            if ctype == b"IHDR":
                width, height, depth, color_type, compression, method, interlace = struct.unpack(">IIBBBBB", data)
                if depth != 8 or color_type not in (2, 6) or compression or method or interlace:
                    raise ValueError("无 Pillow 时仅支持非交错的 8 位 RGB/RGBA PNG，请安装 Pillow 后重试")
            elif ctype == b"IDAT":
                idat.append(data)
            elif ctype == b"IEND":
                break
        if not width or not height:
            raise ValueError("PNG 图像尺寸无效")
        channels = 3 if color_type == 2 else 4
        decoded = zlib.decompress(b"".join(idat))
        stride = 1 + width * channels
        if len(decoded) != stride * height:
            raise ValueError("PNG 扫描行长度与图像尺寸不符")
        left, top, right, bottom = pixel_box(width, height)
        cw, ch = right - left, bottom - top
        rows = bytearray()
        # 先还原整行再裁剪。框外的上方行和左侧像素也可能参与预测。
        previous = bytes(stride - 1)
        for r in range(bottom):
            rs = r * stride
            previous = _unfilter_png_row(decoded[rs], decoded[rs + 1:rs + stride], previous, channels)
            if r >= top:
                rows.append(0)
                rows.extend(previous[left * channels:right * channels])

        def chunk(tag: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", cw, ch, 8, color_type, 0, 0, 0)
        png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")

    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def build_auto_crop_locate_messages(record: dict, dataset_dir: Path) -> list[dict]:
    """auto_crop 第 1 阶段：请模型自主定位回答问题所需的页码与归一化裁剪框 [x1, y1, x2, y2]。"""
    content: list[dict] = []
    for idx, rel_page in enumerate(record["pages"], start=1):
        img_path = dataset_dir / rel_page
        content.append({"type": "text", "text": f"第 {idx} 页图像："})
        content.append({"type": "image_url", "image_url": {"url": to_data_url(img_path)}})
    content.append({
        "type": "text",
        "text": (
            f"为了精确回答问题「{record['question']}」，请定位最关键的证据区域，"
            "仅输出 JSON：{\"page\": 页码整数(从1开始), \"bbox\": [x1, y1, x2, y2]}，"
            "其中坐标为 0 到 1 之间的归一化比例。"
        ),
    })
    return [
        {"role": "system", "content": "你是一个文档版面定位助手。请仅输出合法 JSON，不要输出多余解释。"},
        {"role": "user", "content": content},
    ]


def parse_predicted_crop(raw_text: str, num_pages: int) -> tuple[int, list[float], bool]:
    """解析模型输出的页码与归一化裁剪框；解析失败时回退到整页并标记 parsed=False。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip())
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            page = int(obj.get("page", 1))
            page = max(1, min(num_pages, page))
            bbox = obj.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                coords = [float(v) for v in bbox]
                if not all(math.isfinite(v) for v in coords):
                    raise ValueError("invalid crop")
                # 兼容模型输出 0~1000 归一化坐标（如 Qwen-VL 常用 0..1000 坐标网格）
                if max(coords) > 1.5:
                    coords = [v / 1000.0 for v in coords]
                if not (0 <= coords[0] < coords[2] <= 1 and 0 <= coords[1] < coords[3] <= 1):
                    raise ValueError("invalid crop")
                x1 = max(0.0, min(0.95, coords[0]))
                y1 = max(0.0, min(0.95, coords[1]))
                x2 = max(x1 + 0.05, min(1.0, coords[2]))
                y2 = max(y1 + 0.05, min(1.0, coords[3]))
                return page, [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)], True
        except (ValueError, TypeError, OverflowError):
            pass
    return 1, [0.0, 0.0, 1.0, 1.0], False


_REAL_OCR_ENGINE = None


def extract_real_ocr_blocks(img_path: Path) -> list[dict]:
    """调用本地开源 RapidOCR (ONNX) 真实识别整页文本与边界框（非预填模拟 OCR）。"""
    global _REAL_OCR_ENGINE
    if _REAL_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError("real_ocr 路线需要安装本地 OCR 引擎：pip install rapidocr-onnxruntime") from exc
        _REAL_OCR_ENGINE = RapidOCR()
    result, _ = _REAL_OCR_ENGINE(str(img_path))
    blocks: list[dict] = []
    for item in result or []:
        box, text, score = item[0], str(item[1]), float(item[2])
        xs = [int(pt[0]) for pt in box]
        ys = [int(pt[1]) for pt in box]
        blocks.append({"bbox": [min(xs), min(ys), max(xs), max(ys)], "text": text, "score": round(score, 3)})
    return blocks


def _ocr_line(block: dict) -> str:
    return f"- {block.get('bbox', [])} {block.get('text', '')}"


def _ocr_row_priorities(blocks: list[dict], question: str) -> dict[int, int]:
    """用问题里的完整编号定位表格行，再找被 OCR 拆开的同排单元格。"""
    token = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
    identifiers = {
        word for word in re.findall(token, question.lower())
        if re.search(r"[a-z]", word) and re.search(r"[0-9]", word)
        and re.search(r"[-_]|\d{3}", word)  # SKU-026、AS042，排除 P95、A4 等短词
    }
    if not identifiers:
        return {}

    spans = {}
    anchors = {}
    for i, block in enumerate(blocks):
        box = block.get("bbox")
        if not box or len(box) != 4 or box[1] >= box[3]:
            continue
        spans[i] = (box[1], box[3])
        if identifiers.intersection(re.findall(token, str(block.get("text", "")).lower())):
            anchors[i] = spans[i]

    priorities = {i: 2 for i in anchors}
    for i, (top, bottom) in spans.items():
        # 垂直交集至少覆盖较高框的一半，避免把轻微重叠的邻行算进来。
        for y1, y2 in anchors.values():
            overlap = min(bottom, y2) - max(top, y1)
            if 2 * overlap >= max(bottom - top, y2 - y1):
                priorities.setdefault(i, 1)
                break
    return priorities


def filter_ocr_blocks_for_question(
    blocks: list[dict],
    question: str,
    *,
    max_chars: int = 900,
    reference: str | None = None,
) -> tuple[list[dict], dict]:
    """按问题关键词相关性与逐页字符预算筛选 OCR 块，并输出可审计的块 ID 与文本证据追踪。"""
    raw_count = len(blocks)
    raw_texts = [str(b.get("text", "")) for b in blocks]
    if max_chars <= 0 or not blocks:
        total_chars = sum(len(t) for t in raw_texts)
        stats = {
            "raw_blocks": raw_count,
            "kept_blocks": raw_count,
            "kept_chars": total_chars,
            "kept_block_ids": list(range(raw_count)),
            "kept_texts": raw_texts,
        }
        if reference:
            ref_low = reference.strip().lower()
            in_raw = any(ref_low in t.lower() for t in raw_texts)
            stats["reference_in_raw_ocr"] = in_raw
            stats["reference_in_kept_ocr"] = in_raw
        return blocks, stats

    # 提取问题中的英文/数字 token 与中文词元作为相关性线索
    tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*", question) if len(t) >= 2}
    for tok in list(tokens):
        for part in re.split(r"[-_./]", tok):
            if len(part) >= 2:
                tokens.add(part)

    scored: list[tuple[float, int, dict]] = []
    for idx, b in enumerate(blocks):
        txt = str(b.get("text", ""))
        low = txt.lower()
        hits = sum(2.0 if t in low else 0.0 for t in tokens)
        pos_bonus = 0.5 if (idx < 2 or idx >= raw_count - 2) else 0.0
        scored.append((hits + pos_bonus, idx, b))

    # 编号优先，其次是同排字段，组内仍按关键词和原顺序选择。
    row_priority = _ocr_row_priorities(blocks, question)
    scored.sort(key=lambda x: (-row_priority.get(x[1], 0), -x[0], x[1]))
    chosen_indices: list[int] = []
    used_chars = rendered_chars = 0
    for _score, idx, b in scored:
        # 保留原来的每块预留量，同时计入长坐标和块之间的换行。
        line_len = len(raw_texts[idx]) + 24
        rendered_len = len(_ocr_line(b)) + int(bool(chosen_indices))
        if used_chars + line_len > max_chars or rendered_chars + rendered_len > max_chars:
            continue
        chosen_indices.append(idx)
        used_chars += line_len
        rendered_chars += rendered_len
        if used_chars >= max_chars:
            break

    chosen_indices.sort()
    kept = [blocks[i] for i in chosen_indices]
    kept_texts = [str(b.get("text", "")) for b in kept]
    kept_chars = sum(len(t) for t in kept_texts)
    stats = {
        "raw_blocks": raw_count,
        "kept_blocks": len(kept),
        "kept_chars": kept_chars,
        "kept_block_ids": chosen_indices,
        "kept_texts": kept_texts,
    }
    if reference:
        ref_low = reference.strip().lower()
        stats["reference_in_raw_ocr"] = any(ref_low in t.lower() for t in raw_texts)
        stats["reference_in_kept_ocr"] = any(ref_low in t.lower() for t in kept_texts)
    return kept, stats


def attribute_ocr_failure(correct: bool, ocr_stats: dict | None, *, computed_answer: bool = False) -> str:
    """基于筛选前后证据自动归因：ok / computed_reasoning_error / ocr_engine_error / filter_dropped_evidence / model_reasoning_error。"""
    if correct:
        return "ok"
    if computed_answer:
        return "computed_reasoning_error"
    if not ocr_stats or "reference_in_raw_ocr" not in ocr_stats:
        return "unknown"
    if not ocr_stats.get("reference_in_raw_ocr"):
        return "ocr_engine_error"
    if not ocr_stats.get("reference_in_kept_ocr"):
        return "filter_dropped_evidence"
    return "model_reasoning_error"


def build_messages_for_route(
    record: dict,
    dataset_dir: Path,
    route: str,
    *,
    override_crop: tuple[int, list[float]] | None = None,
    ocr_extractor=None,
    max_ocr_chars: int = 900,
    ocr_stats_out: dict | None = None,
) -> list[dict]:
    """根据所选路线构造统一 OpenAI 兼容多模态 messages。"""
    if route not in ROUTES:
        raise ValueError(f"Unsupported route: {route}")

    content: list[dict] = []
    for idx, rel_page in enumerate(record["pages"], start=1):
        img_path = dataset_dir / rel_page
        content.append({"type": "text", "text": f"第 {idx} 页图像："})
        content.append({"type": "image_url", "image_url": {"url": to_data_url(img_path)}})
        if route == "ocr_assist":
            blocks = record.get("ocr_blocks", {}).get(rel_page, [])
            ocr_lines = [f"- {b['bbox']} {b['text']}" for b in blocks]
            content.append({
                "type": "text",
                "text": f"第 {idx} 页 OCR 参考（模拟 OCR 上界，请以原图为准）：\n" + "\n".join(ocr_lines),
            })
        elif route == "real_ocr":
            extractor = ocr_extractor or extract_real_ocr_blocks
            raw_blocks = extractor(img_path)
            blocks, st = filter_ocr_blocks_for_question(
                raw_blocks,
                record["question"],
                max_chars=max_ocr_chars,
                reference=record.get("reference"),
            )
            if ocr_stats_out is not None:
                ocr_stats_out["raw_blocks"] = ocr_stats_out.get("raw_blocks", 0) + st["raw_blocks"]
                ocr_stats_out["kept_blocks"] = ocr_stats_out.get("kept_blocks", 0) + st["kept_blocks"]
                ocr_stats_out["kept_chars"] = ocr_stats_out.get("kept_chars", 0) + st["kept_chars"]
                ocr_stats_out.setdefault("pages", []).append({
                    "page": idx,
                    "kept_block_ids": st["kept_block_ids"],
                    "kept_texts": st["kept_texts"],
                })
                if "reference_in_raw_ocr" in st:
                    ocr_stats_out["reference_in_raw_ocr"] = bool(
                        ocr_stats_out.get("reference_in_raw_ocr") or st["reference_in_raw_ocr"]
                    )
                    ocr_stats_out["reference_in_kept_ocr"] = bool(
                        ocr_stats_out.get("reference_in_kept_ocr") or st["reference_in_kept_ocr"]
                    )
            ocr_lines = [_ocr_line(b) for b in blocks] if blocks else ["（OCR 未检出有效文本）"]
            content.append({
                "type": "text",
                "text": f"第 {idx} 页本地 RapidOCR 筛选后识别结果（可能含漏识或误识，请结合原图核对）：\n" + "\n".join(ocr_lines),
            })

    if route in ("crop_zoom", "auto_crop"):
        if override_crop is not None:
            ev_idx, crop_bbox = override_crop
        else:
            ev_idx = max(1, min(len(record["pages"]), int(record.get("evidence_page", 1))))
            crop_bbox = record["crop_bbox"]
        ev_idx = max(1, min(len(record["pages"]), int(ev_idx)))
        ev_path = dataset_dir / record["pages"][ev_idx - 1]
        crop_url = crop_png_normalized(ev_path, crop_bbox)
        content.append({"type": "text", "text": f"第 {ev_idx} 页关键证据区域局部放大图："})
        content.append({"type": "image_url", "image_url": {"url": crop_url}})

    content.append({"type": "text", "text": f"问题：{record['question']}"})
    return [
        {"role": "system", "content": "你是一个严谨的文档问答助手。请严格依据图像与证据回答，不要编造不存在的数字或编号。"},
        {"role": "user", "content": content},
    ]


def _extract_final_segment(text: str) -> str:
    """提取回答的最终结论片段，降低前文铺垫或否定项造成的误判。"""
    markers = ("最终答案：", "最终答案:", "答案是：", "答案是:", "答案为：", "答案为:", "答案：", "答案:", "因此，", "因此", "所以，", "所以", "结论：", "结论:")
    best_pos = -1
    best_len = 0
    for m in markers:
        pos = text.rfind(m)
        if pos > best_pos:
            best_pos = pos
            best_len = len(m)
    if best_pos != -1:
        tail = text[best_pos + best_len :].strip()
        if tail:
            return tail
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()


# 否定词与答案之间可能隔着 Markdown 标记、引号或括号，如“不是 **388.80**”。
# 保留“编号非 …”这类写法，避免把“南非”等地区名的末字当成否定词。
_NEGATION_PREFIX = (
    r"(?:不是|不为|不等于|(?<![东南西北中])非|(?<![a-z])not|!=)"
    r"""[\s"'`*（(“‘「『]*"""
)
_NUMBER = re.compile(
    rf"(?P<negated>{_NEGATION_PREFIX}(?:[$¥￥]\s*)?)?"
    r"(?P<value>[+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def score_prediction(prediction: str, reference: str, match_mode: str) -> bool:
    """按题型匹配规则判分（substring / numeric / json_fields），防否定句误判。"""
    pred = (prediction or "").strip()
    ref = (reference or "").strip()
    if not pred or not ref:
        return False
    if match_mode == "substring":
        final_seg = _extract_final_segment(pred)
        escaped = re.escape(ref)
        neg_pattern = re.compile(_NEGATION_PREFIX + escaped, flags=re.IGNORECASE)
        cleaned = neg_pattern.sub(" ", final_seg)
        return re.search(rf"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])", cleaned, re.I) is not None
    if match_mode == "numeric":
        try:
            ref_val = float(ref)
        except ValueError:
            return False
        if not math.isfinite(ref_val):
            return False
        from decimal import Decimal
        target = Decimal(ref)
        # 从结论往前找最后一个肯定数值。可跳过解释性尾注和被排除的其他数值，
        # 但若已明确否定参考值，就不能再用前文的同一候选值判对。
        for segment in [_extract_final_segment(pred), *reversed(pred.splitlines())]:
            for match in reversed(list(_NUMBER.finditer(segment))):
                value = Decimal(match["value"].replace(",", ""))
                if match["negated"]:
                    if value == target:
                        return False
                    continue
                return abs(value - target) <= Decimal("0.01")
        return False
    if match_mode == "json_fields":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", pred)
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return False
        try:
            pred_obj = json.loads(m.group(0))
            ref_obj = json.loads(ref)
        except json.JSONDecodeError:
            return False
        if not isinstance(pred_obj, dict) or not isinstance(ref_obj, dict):
            return False
        return all(str(pred_obj.get(k, "")).strip().lower() == str(v).strip().lower() for k, v in ref_obj.items())
    raise ValueError(f"Unknown match_mode: {match_mode}")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = max(0, min(len(xs) - 1, math.ceil(p * len(xs)) - 1))
    return xs[k]


def _is_dry_run(items: list[dict]) -> bool:
    """区分参考答案回放和模型评测，兼容未标记的历史评测日志。"""
    flags = [item.get("dry_run", False) for item in items]
    if not all(isinstance(flag, bool) for flag in flags):
        raise ValueError("dry_run 必须为布尔值")
    if any(flags) and not all(flags):
        raise ValueError("不能混合汇总 dry-run 自检与模型评测结果，请分开比较")
    return any(flags)


def summarize_results(rows: list[dict]) -> dict:
    dry_run = _is_dry_run(rows)
    total = len(rows)
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    correct = sum(1 for r in ok_rows if r.get("correct"))
    latencies = [float(r["elapsed_ms"]) for r in ok_rows if "elapsed_ms" in r]
    by_cat: dict[str, dict[str, int]] = {}
    for r in rows:
        cat = r.get("category", "unknown")
        bucket = by_cat.setdefault(cat, {"total": 0, "correct": 0})
        bucket["total"] += 1
        if r.get("status") == "ok" and r.get("correct"):
            bucket["correct"] += 1
    return {
        "route": rows[0].get("route", "unknown") if rows else "unknown",
        "dry_run": dry_run,
        "total": total,
        "ok": len(ok_rows),
        "errors": total - len(ok_rows),
        "accuracy": (correct / total) if total else 0.0,
        "p50_ms": round(percentile(latencies, 0.50), 1),
        "p95_ms": round(percentile(latencies, 0.95), 1),
        "by_category": by_cat,
    }


def format_compare_markdown(summaries: list[dict]) -> str:
    dry_run = _is_dry_run(summaries)
    cats = sorted({c for s in summaries for c in s["by_category"]})
    if dry_run:
        header = ["路线 (dry-run)", "样本数", "错误数"] + cats
    else:
        header = ["路线", "总准确率", "错误数", "P50 (ms)", "P95 (ms)"] + cats
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    if dry_run:
        lines[:0] = ["离线自检使用参考答案，未调用模型。各题型显示判分自检通过数 / 样本数。", ""]
    for s in summaries:
        if dry_run:
            row = [s["route"], str(s["total"]), str(s["errors"])]
        else:
            row = [
                s["route"],
                f"{s['accuracy'] * 100:.1f}%",
                str(s["errors"]),
                f"{s['p50_ms']:.1f}",
                f"{s['p95_ms']:.1f}",
            ]
        for c in cats:
            b = s["by_category"].get(c, {"total": 0, "correct": 0})
            row.append(f"{b['correct']}/{b['total']}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _build_transformers_caller(model_id: str, *, max_image_side: int = 0):
    """构建本地 Transformers 单卡推理回调（不依赖 vLLM 或 accelerate；支持 8GB 显存图像尺寸预算）。"""
    import io
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)

    def _resize_if_needed(img: Image.Image) -> Image.Image:
        if max_image_side > 0 and max(img.size) > max_image_side:
            w, h = img.size
            scale = max_image_side / float(max(w, h))
            return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
        return img

    def _call(messages: list[dict], _rec: dict) -> str:
        hf_messages = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, str):
                hf_messages.append({"role": msg["role"], "content": [{"type": "text", "text": content}]})
                continue
            parts = []
            for item in content:
                if item.get("type") == "image_url":
                    url = item["image_url"]["url"]
                    if url.startswith("data:image/"):
                        b64_data = url.split(",", 1)[1]
                        img = _resize_if_needed(Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB"))
                        parts.append({"type": "image", "image": img})
                    else:
                        parts.append({"type": "image", "image": url})
                else:
                    parts.append({"type": "text", "text": item.get("text", "")})
            hf_messages.append({"role": msg["role"], "content": parts})

        inputs = processor.apply_chat_template(
            hf_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(device)
        try:
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=_rec.get("max_new_tokens", 256),
                )
            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
            text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            return text.strip()
        finally:
            del inputs
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def _peak_vram_mb() -> float | None:
        if device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        return None

    return _call, _peak_vram_mb


def run_benchmark(
    dataset_path: Path,
    route: str,
    output_path: Path,
    *,
    dry_run: bool = False,
    backend: str = "openai",
    base_url: str | None = None,
    api_key: str | None = None,
    model_id: str | None = None,
    max_ocr_chars: int = 900,
    max_image_side: int = 0,
    call_fn=None,
) -> dict:
    dataset_dir = dataset_path.parent
    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if not records:
        raise ValueError("empty dataset")
    inputs: set[Path] = {dataset_path}
    for rec in records:
        pages = rec.get("pages")
        if isinstance(pages, list):
            inputs.update(dataset_dir / p for p in pages if isinstance(p, str))
    validate_output_paths(inputs, output_path, overwrite=True, flag_name="--output")

    client = None
    peak_vram_fn = None
    if not dry_run and call_fn is None:
        model_id = model_id or os.getenv("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")
        if backend == "transformers":
            call_fn, peak_vram_fn = _build_transformers_caller(model_id, max_image_side=max_image_side)
        else:
            from openai import OpenAI
            client = OpenAI(
                base_url=base_url or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
                api_key=api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
            )

    def _invoke(msgs: list[dict], rec: dict) -> str:
        if call_fn is not None:
            return call_fn(msgs, rec)
        resp = client.chat.completions.create(
            model=model_id,
            messages=msgs,
            temperature=0.0,
            max_tokens=256,
        )
        return (resp.choices[0].message.content or "").strip()

    rows: list[dict] = []
    for rec in records:
        t0 = time.perf_counter()
        try:
            predicted_crop = None
            crop_parsed = None
            ocr_stats: dict = {}
            if route == "auto_crop" and not dry_run:
                loc_msgs = build_auto_crop_locate_messages(rec, dataset_dir)
                loc_raw = _invoke(loc_msgs, rec)
                pred_page, pred_bbox, crop_parsed = parse_predicted_crop(loc_raw, len(rec["pages"]))
                predicted_crop = (pred_page, pred_bbox)
            messages = build_messages_for_route(
                rec,
                dataset_dir,
                route,
                override_crop=predicted_crop,
                max_ocr_chars=max_ocr_chars,
                ocr_stats_out=ocr_stats if route == "real_ocr" else None,
                ocr_extractor=(lambda _p: [{"bbox": [0, 0, 10, 10], "text": "DRY_RUN_OCR"}]) if (dry_run and route == "real_ocr") else None,
            )
            if dry_run:
                pred = rec["reference"]
            else:
                pred = _invoke(messages, rec)
                if not pred or not pred.strip():
                    raise ValueError("empty model reply")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            row = {
                "id": rec["id"],
                "route": route,
                "dry_run": dry_run,
                "category": rec["category"],
                "evidence_page": rec["evidence_page"],
                "reference": rec["reference"],
                "prediction": pred,
                "correct": score_prediction(pred, rec["reference"], rec["match_mode"]),
                "status": "ok",
                "elapsed_ms": elapsed_ms,
                "error": None,
            }
            if predicted_crop is not None:
                row["predicted_page"] = predicted_crop[0]
                row["predicted_bbox"] = predicted_crop[1]
                row["crop_parsed"] = crop_parsed
            if ocr_stats:
                row["ocr_stats"] = ocr_stats
                row["ocr_attribution"] = attribute_ocr_failure(row["correct"], ocr_stats, computed_answer=bool(rec.get("computed_answer")))
            if peak_vram_fn:
                row["peak_vram_mb"] = peak_vram_fn()
            rows.append(row)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rows.append({
                "id": rec["id"],
                "route": route,
                "dry_run": dry_run,
                "category": rec["category"],
                "evidence_page": rec["evidence_page"],
                "reference": rec["reference"],
                "prediction": "",
                "correct": False,
                "status": "error",
                "elapsed_ms": elapsed_ms,
                "error": str(exc),
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    summary = summarize_results(rows)
    if peak_vram_fn is not None:
        summary["peak_vram_mb"] = peak_vram_fn()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "dataset_v1.jsonl")
    parser.add_argument("--route", choices=ROUTES, default="full_page")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="离线冒烟校验，不调用真实接口（任一样本报错则返回非零退出码）")
    parser.add_argument("--fail-on-error", action="store_true", help="任一样本出现 error 时返回退出码 1")
    parser.add_argument("--compare", nargs="+", type=Path, default=None, help="对比多个结果 JSONL 并输出 Markdown 表")
    parser.add_argument("--backend", choices=("openai", "transformers"), default="openai", help="推理后端：openai（API/vLLM）或 transformers（本地单卡）")
    parser.add_argument("--max-ocr-chars", type=int, default=900, help="real_ocr 筛选后逐页最大字符预算（0 表示不限）")
    parser.add_argument("--max-image-side", type=int, default=0, help="transformers 后端图像最长边像素上限（0 表示不缩放，8GB 单卡建议 1280）")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if args.compare:
        summaries = []
        try:
            for p in args.compare:
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                if not rows:
                    parser.error(f"empty results: {p}")
                summaries.append(summarize_results(rows))
            print(format_compare_markdown(summaries))
        except ValueError as exc:
            parser.error(str(exc))
        return int(args.fail_on_error and any(s["errors"] for s in summaries))

    prefix = "results_dry_run" if args.dry_run else "results"
    out = args.output or (args.dataset.parent / f"{prefix}_{args.route}.jsonl")
    summary = run_benchmark(
        args.dataset,
        args.route,
        out,
        dry_run=args.dry_run,
        backend=args.backend,
        base_url=args.base_url,
        api_key=args.api_key,
        model_id=args.model,
        max_ocr_chars=args.max_ocr_chars,
        max_image_side=args.max_image_side,
    )
    print(format_compare_markdown([summary]))
    if summary.get("peak_vram_mb") is not None:
        print(f"Peak CUDA allocated VRAM: {summary['peak_vram_mb']} MiB")
    if (args.dry_run or args.fail_on_error) and summary.get("errors", 0) > 0:
        print(f"ERROR: {summary['errors']} sample(s) failed during benchmark.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
