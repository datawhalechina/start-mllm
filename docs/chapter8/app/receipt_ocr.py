"""教学小票的字段抽取。只读取当前图片，不让模型指定文件或提供字段值。"""

from datetime import date
from pathlib import Path
import re

from learner_ocr import extract_real_ocr_blocks


def _rows(blocks):
    """按框中心的纵坐标合并同一行，保留坐标供人工回看。"""
    rows = []
    for block in sorted(blocks, key=lambda b: b["bbox"][1]):
        left, top, right, bottom = block["bbox"]
        if not 0.8 <= block["score"] <= 1 or right <= left or bottom <= top:
            continue
        center = (top + bottom) / 2
        if not rows or abs(center - rows[-1][0]) > min(bottom - top, rows[-1][1]) / 2:
            rows.append((center, bottom - top, []))
        rows[-1][2].append(block)
    for _, _, parts in rows:
        parts.sort(key=lambda b: b["bbox"][0])
        text = " ".join(b["text"].strip() for b in parts)
        yield " ".join(text.split()), [b["bbox"] for b in parts]


def parse_receipt(fields, blocks):
    """只接受模板中明确标注的行。缺失、歧义和不支持的字段一律返回 null。"""
    aliases = {
        "amount": ("amount", "total", "total_amount", "金额", "总额", "总金额", "合计"),
        "merchant": ("merchant", "merchant_name", "商户", "商户名", "商户名称", "店名"),
        "date": ("date", "日期", "交易日期"),
    }
    candidates = {key: [] for key in aliases}
    for text, boxes in _rows(blocks):
        total = re.fullmatch(r"TOTAL\s+CNY\s+(\d+\.\d{2})", text, re.I)
        if total:
            key, value = "amount", total[1]
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            try:
                date.fromisoformat(text)
            except ValueError:
                continue
            key, value = "date", text
        elif re.fullmatch(r"[A-Z][A-Z0-9 &'.,-]{0,60} STORE", text, re.I):
            key, value = "merchant", text
        else:
            continue
        candidates[key].append((value, {"line": text, "boxes": boxes}))

    values, evidence = {}, {}
    for field in fields:
        key = next((k for k, names in aliases.items() if field.strip().lower() in names), None)
        matches = candidates.get(key, [])
        values[field], evidence[field] = matches[0] if len(matches) == 1 else (None, None)
    status = "ok" if all(values.values()) else "partial" if any(values.values()) else "not_found"
    return {"status": status, "values": values, "evidence": evidence, "source": "RapidOCR"}


def read_receipt(image_path, fields):
    return parse_receipt(fields, extract_real_ocr_blocks(Path(image_path)))
