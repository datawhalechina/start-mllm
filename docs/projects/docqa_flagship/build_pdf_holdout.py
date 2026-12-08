"""冻结的全新 PDF 留出评测集生成器（DocQA-PDF-Holdout v1.0.0，纯标准库 + Pillow，CC-BY-NC-SA 4.0）。

保留原 16 题 PNG（v1.1.0）与 12 题 PDF 扩展集做回归；本脚本生成 3 份全新未见过的留出 PDF（4 页 / 8 题），
覆盖小字表格、低清扫描和跨页算术/定位三类高区分度场景，并在运行模型前冻结每题的参考答案、证据页与评分规则。

运行：
    python docs/projects/docqa_flagship/build_pdf_holdout.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))

from sample_images import Canvas

HOLDOUT_VERSION = "1.0.0"


def _add_speckles(canvas: Canvas, step: int = 27) -> None:
    for y in range(12, canvas.height - 12, 15):
        for x in range(12, canvas.width - 12, step):
            if (x * 11 + y * 7) % 6 == 0:
                canvas.rect(x, y, 2, 2, (190, 188, 182))


def _save_pngs_as_pdf(png_bytes_list: list[bytes], out_pdf: Path) -> None:
    from PIL import Image

    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_bytes_list]
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if len(imgs) == 1:
        imgs[0].save(out_pdf, "PDF", resolution=150.0)
    else:
        imgs[0].save(out_pdf, "PDF", resolution=150.0, save_all=True, append_images=imgs[1:])


def build_pdf_holdout(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Holdout PDF 1: 单页高分密集服务器资产清单（1600x2200）
    c1 = Canvas(1600, 2200, (247, 246, 243))
    _add_speckles(c1, step=43)
    c1.rect(40, 40, 1520, 82, (26, 46, 78))
    c1.text(64, 62, "DATACENTER ASSET INVENTORY - HOLDOUT 2026", scale=3, color=(255, 255, 255))
    c1.rect(40, 150, 1520, 40, (226, 232, 242))
    c1.text(64, 162, "ASSET-ID     RACK    GPUS    MONTHLY-USD    SERIAL-TAG", scale=2, color=(25, 35, 50))
    for i in range(28):
        y = 212 + i * 56
        if i % 2 == 1:
            c1.rect(40, y - 6, 1520, 46, (238, 240, 244))
        if i == 17:
            c1.text(64, y + 6, "AST-018      RK-14    8       1840.50       TAG-6319-B4", scale=1, color=(102, 104, 110))
        else:
            fee = 620.0 + i * 25.0
            c1.text(64, y + 4, f"AST-{i+1:03d}      RK-{(i%12)+1:02d}    4        {fee:7.2f}       TAG-{1000+i*19:04d}-A1", scale=2, color=(45, 50, 58))
    c1.rect(40, 1820, 1520, 3, (145, 150, 160))
    c1.text(64, 1880, "TOTAL ACTIVE RACKS: 12", scale=2, color=(30, 75, 45))
    c1.text(64, 1980, "INVENTORY CHECKSUM: INV-8472-C6", scale=1, color=(112, 112, 112))
    _save_pngs_as_pdf([c1.png()], out_dir / "holdout_inventory_1p.pdf")

    # Holdout PDF 2: 单页灰底噪点低清扫描校准单（1400x1900）
    s1 = Canvas(1400, 1900, (228, 226, 220))
    _add_speckles(s1, step=23)
    s1.rect(44, 44, 1312, 1812, (236, 234, 228))
    s1.text(72, 76, "LAB SENSOR CALIBRATION CERTIFICATE", scale=3, color=(55, 55, 55))
    s1.text(72, 168, "LAB SITE: SHANGHAI-NORTH-03", scale=2, color=(68, 68, 68))
    for i in range(13):
        y = 260 + i * 82
        s1.text(72, y, f"CHANNEL {i+1:02d}  OFFSET 0.0{1 + (i % 8)} MV  STATUS PASS", scale=2, color=(74, 74, 72))
    s1.text(72, 1390, "MAX DRIFT TOLERANCE: 0.45 PERCENT", scale=2, color=(58, 58, 58))
    s1.text(72, 1510, "CALIBRATION CERT ID: CAL-3958-N7", scale=1, color=(116, 114, 110))
    s1.text(72, 1600, "SEAL VERIFY TOKEN: SVT-7241-K5", scale=1, color=(116, 114, 110))
    _save_pngs_as_pdf([s1.png()], out_dir / "holdout_calibration_scan_1p.pdf")

    # Holdout PDF 3: 两页跨页能耗审计报告（每页 1400x2000）
    e1 = Canvas(1400, 2000, (238, 236, 230))
    _add_speckles(e1, step=31)
    e1.rect(40, 40, 1320, 76, (38, 68, 92))
    e1.text(64, 62, "QUARTERLY ENERGY AUDIT - PAGE 1 OF 2", scale=3, color=(255, 255, 255))
    for i in range(16):
        y = 176 + i * 78
        e1.text(64, y, f"HALL A UNIT {i+1:02d} LOAD: {18 + i} KW", scale=2, color=(60, 64, 68))
    e1.text(64, 1520, "HALL A TOTAL ENERGY: 312.5 MWH", scale=2, color=(35, 55, 45))
    e1.text(64, 1660, "HALL A METER ID: MTR-4102-A8", scale=1, color=(114, 114, 110))

    e2 = Canvas(1400, 2000, (238, 236, 230))
    _add_speckles(e2, step=31)
    e2.rect(40, 40, 1320, 76, (38, 68, 92))
    e2.text(64, 62, "QUARTERLY ENERGY AUDIT - PAGE 2 OF 2", scale=3, color=(255, 255, 255))
    for i in range(16):
        y = 176 + i * 78
        e2.text(64, y, f"HALL B UNIT {i+1:02d} LOAD: {14 + i} KW", scale=2, color=(60, 64, 68))
    e2.text(64, 1520, "HALL B TOTAL ENERGY: 237.5 MWH", scale=2, color=(35, 55, 45))
    e2.text(64, 1660, "AUDIT SIGN-OFF CODE: ENR-6590-D3", scale=1, color=(114, 114, 110))
    _save_pngs_as_pdf([e1.png(), e2.png()], out_dir / "holdout_energy_audit_2p.pdf")

    # 冻结评分规则与参考答案（先定规则再跑模型）
    records = [
        # holdout_tiny_table (2)
        {
            "id": "holdout-001",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_inventory_1p.pdf",
            "category": "holdout_tiny_table",
            "evidence_page": 1,
            "question": "在资产清单 PDF 中，AST-018 这一行的月费（MONTHLY-USD）是多少美元？只回答数字。",
            "reference": "1840.50",
            "match_mode": "numeric",
            "scoring_rule": "提取最终结论数值，与 1840.50 误差 <= 0.01",
        },
        {
            "id": "holdout-002",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_inventory_1p.pdf",
            "category": "holdout_tiny_table",
            "evidence_page": 1,
            "question": "在资产清单 PDF 中，AST-018 这一行的序列标签（SERIAL-TAG）是什么？请直接给出精确编号。",
            "reference": "TAG-6319-B4",
            "match_mode": "substring",
            "scoring_rule": "最终结论须精确包含 TAG-6319-B4（屏蔽否定句）",
        },
        # holdout_low_contrast_scan (3)
        {
            "id": "holdout-003",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_calibration_scan_1p.pdf",
            "category": "holdout_low_contrast_scan",
            "evidence_page": 1,
            "question": "扫描校准单 PDF 规定的最大漂移容差（MAX DRIFT TOLERANCE）是多少个百分点？只回答数字。",
            "reference": "0.45",
            "match_mode": "numeric",
            "scoring_rule": "提取最终结论数值，与 0.45 误差 <= 0.01",
        },
        {
            "id": "holdout-004",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_calibration_scan_1p.pdf",
            "category": "holdout_low_contrast_scan",
            "evidence_page": 1,
            "question": "扫描校准单 PDF 底部的校准证书编号（CALIBRATION CERT ID）是什么？请直接给出精确编号。",
            "reference": "CAL-3958-N7",
            "match_mode": "substring",
            "scoring_rule": "最终结论须精确包含 CAL-3958-N7",
        },
        {
            "id": "holdout-005",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_calibration_scan_1p.pdf",
            "category": "holdout_low_contrast_scan",
            "evidence_page": 1,
            "question": "扫描校准单 PDF 底部的印章校验令牌（SEAL VERIFY TOKEN）是什么？请直接给出精确编号。",
            "reference": "SVT-7241-K5",
            "match_mode": "substring",
            "scoring_rule": "最终结论须精确包含 SVT-7241-K5",
        },
        # holdout_cross_page (3)
        {
            "id": "holdout-006",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_energy_audit_2p.pdf",
            "category": "holdout_cross_page",
            "evidence_page": 2,
            "question": "跨页求和：第 1 页 HALL A TOTAL ENERGY 与第 2 页 HALL B TOTAL ENERGY 合计是多少 MWH？只回答数字。",
            "reference": "550.0",
            "match_mode": "numeric",
            "scoring_rule": "312.5 + 237.5 = 550.0，允许 0.01 误差（计算题，不要求单页 OCR 直接包含 550.0）",
            "computed_answer": True,
        },
        {
            "id": "holdout-007",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_energy_audit_2p.pdf",
            "category": "holdout_cross_page",
            "evidence_page": 2,
            "question": "跨页差值：第 1 页 HALL A TOTAL ENERGY 比第 2 页 HALL B TOTAL ENERGY 多多少 MWH？只回答数字。",
            "reference": "75.0",
            "match_mode": "numeric",
            "scoring_rule": "312.5 - 237.5 = 75.0，允许 0.01 误差（计算题）",
            "computed_answer": True,
        },
        {
            "id": "holdout-008",
            "dataset_version": HOLDOUT_VERSION,
            "pdf": "holdout/holdout_energy_audit_2p.pdf",
            "category": "holdout_cross_page",
            "evidence_page": 2,
            "question": "两页能耗审计 PDF 第 2 页底部的签批编号（AUDIT SIGN-OFF CODE）是什么？请直接给出精确编号。",
            "reference": "ENR-6590-D3",
            "match_mode": "substring",
            "scoring_rule": "最终结论须精确包含 ENR-6590-D3",
        },
    ]
    jsonl_path = out_dir / "dataset_pdf_holdout_v1.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return jsonl_path


if __name__ == "__main__":
    out = build_pdf_holdout(Path(__file__).resolve().parent / "holdout")
    print(f"Generated frozen PDF holdout v{HOLDOUT_VERSION}: {out} (3 PDFs, 4 pages, 8 items)")
