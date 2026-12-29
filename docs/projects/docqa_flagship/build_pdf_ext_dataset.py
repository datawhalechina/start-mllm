"""生成可再分发的单页与多页样例 PDF 扩展评测集（4 份 PDF / 6 页 / 12 道题，4 类 × 3 题）。

保留原 16 题 PNG 回归集不变，新增 4 类高区分度 PDF 场景：
  1. pdf_tiny_table        （3 题）：高分密集表格中的微缩目标行数值与单价
  2. pdf_fine_footer       （3 题）：页面底部 7px 低对比度审计回执码与归档令牌
  3. pdf_low_contrast_scan （3 题）：灰底噪点扫描件中的小字编号、税额与质检章
  4. pdf_cross_page        （3 题）：2 页 PDF 跨页汇总计算、跨页差值与第 2 页微缩审计员编号

运行：
    python docs/projects/docqa_flagship/build_pdf_ext_dataset.py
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


def _add_speckles(canvas: Canvas, step: int = 31) -> None:
    for y in range(10, canvas.height - 10, 17):
        for x in range(10, canvas.width - 10, step):
            if (x * 5 + y * 11) % 7 == 0:
                canvas.rect(x, y, 2, 2, (192, 190, 185))


def _save_pngs_as_pdf(png_bytes_list: list[bytes], out_pdf: Path) -> None:
    from PIL import Image

    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_bytes_list]
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if len(imgs) == 1:
        imgs[0].save(out_pdf, "PDF", resolution=150.0)
    else:
        imgs[0].save(out_pdf, "PDF", resolution=150.0, save_all=True, append_images=imgs[1:])


def build_pdf_samples(samples_dir: Path) -> Path:
    samples_dir.mkdir(parents=True, exist_ok=True)

    # PDF 1: 单页高分小字账单 PDF（1600x2200）
    c1 = Canvas(1600, 2200, (246, 245, 242))
    _add_speckles(c1, step=41)
    c1.rect(40, 40, 1520, 82, (28, 52, 84))
    c1.text(64, 62, "CLOUD CLUSTER BILLING STATEMENT - 2026Q4", scale=3, color=(255, 255, 255))
    c1.rect(40, 150, 1520, 40, (226, 232, 242))
    c1.text(64, 162, "SKU-ID       CLUSTER    HOURS    RATE-USD    SUBTOTAL", scale=2, color=(25, 35, 50))
    for i in range(30):
        y = 212 + i * 54
        if i % 2 == 1:
            c1.rect(40, y - 6, 1520, 44, (238, 240, 244))
        if i == 19:
            c1.text(64, y + 6, "SKU-020      CL-WEST     142      3.25       461.50", scale=1, color=(102, 105, 112))
        elif i == 25:
            c1.text(64, y + 6, "SKU-026      CL-NORTH    215      4.10       881.50", scale=1, color=(104, 106, 114))
        else:
            hrs = 80 + i * 5
            sub = hrs * 2.5
            c1.text(64, y + 4, f"SKU-{i+1:03d}      CL-EAST     {hrs:03d}      2.50       {sub:6.2f}", scale=2, color=(45, 50, 58))
    c1.rect(40, 1880, 1520, 3, (145, 150, 160))
    c1.text(64, 1930, "NET SETTLEMENT USD: 8420.50", scale=2, color=(25, 85, 45))
    c1.text(64, 2020, "AUDIT RECEIPT KEY: BIL-4829-M3", scale=1, color=(112, 112, 112))
    c1.text(64, 2080, "TAX REGISTRY CODE: TXR-9051-V8", scale=1, color=(115, 115, 115))
    _save_pngs_as_pdf([c1.png()], samples_dir / "sample_single_table.pdf")

    # PDF 2: 两页跨页低清扫描审计 PDF（每页 1400x2000）
    p1 = Canvas(1400, 2000, (234, 232, 226))
    _add_speckles(p1, step=29)
    p1.rect(40, 40, 1320, 76, (44, 66, 94))
    p1.text(64, 62, "MULTI-PAGE CAPACITY AUDIT - PAGE 1 OF 2", scale=3, color=(255, 255, 255))
    for i in range(18):
        y = 170 + i * 74
        p1.text(64, y, f"ZONE A-{i+1:02d} RESERVED GPU QUOTA: {12 + i * 2} CARDS", scale=2, color=(65, 68, 72))
    p1.text(64, 1620, "ZONE A VERIFIED TOTAL: 214.5 KWH", scale=2, color=(45, 50, 55))
    p1.text(64, 1760, "PAGE 1 SEAL CODE: ZNA-3910-P1", scale=1, color=(116, 116, 112))

    p2 = Canvas(1400, 2000, (234, 232, 226))
    _add_speckles(p2, step=29)
    p2.rect(40, 40, 1320, 76, (44, 66, 94))
    p2.text(64, 62, "MULTI-PAGE CAPACITY AUDIT - PAGE 2 OF 2", scale=3, color=(255, 255, 255))
    for i in range(18):
        y = 170 + i * 74
        p2.text(64, y, f"ZONE B-{i+1:02d} RESERVED GPU QUOTA: {10 + i * 2} CARDS", scale=2, color=(65, 68, 72))
    p2.text(64, 1620, "ZONE B VERIFIED TOTAL: 185.5 KWH", scale=2, color=(45, 50, 55))
    p2.text(64, 1760, "FINAL AUDITOR CODE: AUD-7104-Q9", scale=1, color=(116, 116, 112))
    _save_pngs_as_pdf([p1.png(), p2.png()], samples_dir / "sample_multipage_audit.pdf")

    # PDF 3: 单页灰底噪点低清扫描入库单 PDF（1400x1900）
    s1 = Canvas(1400, 1900, (226, 224, 218))
    _add_speckles(s1, step=21)
    s1.rect(44, 44, 1312, 1812, (235, 233, 227))
    s1.text(72, 76, "SCANNED WAREHOUSE RECEIVING SLIP", scale=3, color=(58, 58, 58))
    s1.text(72, 168, "MANIFEST NO: MNF-6408", scale=2, color=(70, 70, 70))
    s1.text(72, 232, "SUPPLIER: NOVA-OPTICS-LTD", scale=2, color=(70, 70, 70))
    for i in range(14):
        y = 320 + i * 78
        s1.text(72, y, f"PALLET {i+1:02d}  QTY {20 + i * 3:02d}  WEIGHT {45.0 + i * 2.5:5.1f} KG", scale=2, color=(76, 76, 74))
    s1.text(72, 1470, "CUSTOMS DUTY FEE: 138.40 USD", scale=2, color=(62, 62, 62))
    s1.text(72, 1580, "QC INSPECTOR BADGE: QCB-5271-R4", scale=1, color=(118, 116, 112))
    s1.text(72, 1660, "GATE RELEASE TOKEN: GRT-8392-W6", scale=1, color=(118, 116, 112))
    _save_pngs_as_pdf([s1.png()], samples_dir / "sample_low_contrast_scan.pdf")

    # PDF 4: 两页密集硬件报价与尾注条款 PDF（每页 1600x2100）
    q1 = Canvas(1600, 2100, (248, 248, 246))
    _add_speckles(q1, step=43)
    q1.rect(40, 40, 1520, 80, (36, 62, 82))
    q1.text(64, 62, "HARDWARE PROCUREMENT SCHEDULE - PAGE 1", scale=3, color=(255, 255, 255))
    for i in range(24):
        y = 168 + i * 68
        if i == 14:
            q1.text(64, y + 6, "PART-015   NVLINK-BRIDGE   QTY 8   UNIT 175.25   LINE 1402.00", scale=1, color=(102, 105, 110))
        else:
            q1.text(64, y, f"PART-{i+1:03d}   CABLE-KIT-{i+1:02d}    QTY 4   UNIT  42.00   LINE  168.00", scale=2, color=(50, 54, 60))
    q1.text(64, 1880, "PAGE 1 HARDWARE SUBTOTAL: 5266.00 USD", scale=2, color=(35, 65, 45))

    q2 = Canvas(1600, 2100, (248, 248, 246))
    _add_speckles(q2, step=43)
    q2.rect(40, 40, 1520, 80, (36, 62, 82))
    q2.text(64, 62, "HARDWARE PROCUREMENT SCHEDULE - PAGE 2", scale=3, color=(255, 255, 255))
    for i in range(18):
        y = 168 + i * 74
        q2.text(64, y, f"WARRANTY CLAUSE {i+1:02d}: REPLACEMENT SLA {24 + i} HOURS", scale=2, color=(55, 58, 64))
    q2.text(64, 1620, "PAGE 2 SERVICE FEE: 734.00 USD", scale=2, color=(35, 65, 45))
    q2.text(64, 1780, "CONTRACT ARCHIVE REF: PRC-2947-Z5", scale=1, color=(114, 114, 114))
    _save_pngs_as_pdf([q1.png(), q2.png()], samples_dir / "sample_procurement_2p.pdf")

    records = [
        # 1. pdf_tiny_table (3)
        {
            "id": "pdf-ext-001",
            "pdf": "samples/sample_single_table.pdf",
            "category": "pdf_tiny_table",
            "evidence_page": 1,
            "question": "在单页账单 PDF 中，SKU-020 这一行的小计（SUBTOTAL）是多少美元？只回答数字。",
            "reference": "461.50",
            "match_mode": "numeric",
        },
        {
            "id": "pdf-ext-002",
            "pdf": "samples/sample_single_table.pdf",
            "category": "pdf_tiny_table",
            "evidence_page": 1,
            "question": "在单页账单 PDF 中，SKU-026 这一行的单价（RATE-USD）是多少美元？只回答数字。",
            "reference": "4.10",
            "match_mode": "numeric",
        },
        {
            "id": "pdf-ext-003",
            "pdf": "samples/sample_procurement_2p.pdf",
            "category": "pdf_tiny_table",
            "evidence_page": 1,
            "question": "在两页硬件采购 PDF 第 1 页中，PART-015（NVLINK-BRIDGE）这一行的行金额（LINE）是多少美元？只回答数字。",
            "reference": "1402.00",
            "match_mode": "numeric",
        },
        # 2. pdf_fine_footer (3)
        {
            "id": "pdf-ext-004",
            "pdf": "samples/sample_single_table.pdf",
            "category": "pdf_fine_footer",
            "evidence_page": 1,
            "question": "单页账单 PDF 底部的极小字审计回执码（AUDIT RECEIPT KEY）是什么？请直接给出精确编号。",
            "reference": "BIL-4829-M3",
            "match_mode": "substring",
        },
        {
            "id": "pdf-ext-005",
            "pdf": "samples/sample_single_table.pdf",
            "category": "pdf_fine_footer",
            "evidence_page": 1,
            "question": "单页账单 PDF 底部的税务登记码（TAX REGISTRY CODE）是什么？请直接给出精确编号。",
            "reference": "TXR-9051-V8",
            "match_mode": "substring",
        },
        {
            "id": "pdf-ext-006",
            "pdf": "samples/sample_procurement_2p.pdf",
            "category": "pdf_fine_footer",
            "evidence_page": 2,
            "question": "两页硬件采购 PDF 第 2 页底部的合同归档编号（CONTRACT ARCHIVE REF）是什么？请直接给出精确编号。",
            "reference": "PRC-2947-Z5",
            "match_mode": "substring",
        },
        # 3. pdf_low_contrast_scan (3)
        {
            "id": "pdf-ext-007",
            "pdf": "samples/sample_low_contrast_scan.pdf",
            "category": "pdf_low_contrast_scan",
            "evidence_page": 1,
            "question": "低清扫描入库单 PDF 上的关税金额（CUSTOMS DUTY FEE）是多少美元？只回答数字。",
            "reference": "138.40",
            "match_mode": "numeric",
        },
        {
            "id": "pdf-ext-008",
            "pdf": "samples/sample_low_contrast_scan.pdf",
            "category": "pdf_low_contrast_scan",
            "evidence_page": 1,
            "question": "低清扫描入库单 PDF 底部的质检员徽章号（QC INSPECTOR BADGE）是什么？请直接给出精确编号。",
            "reference": "QCB-5271-R4",
            "match_mode": "substring",
        },
        {
            "id": "pdf-ext-009",
            "pdf": "samples/sample_low_contrast_scan.pdf",
            "category": "pdf_low_contrast_scan",
            "evidence_page": 1,
            "question": "低清扫描入库单 PDF 底部的放行令牌（GATE RELEASE TOKEN）是什么？请直接给出精确编号。",
            "reference": "GRT-8392-W6",
            "match_mode": "substring",
        },
        # 4. pdf_cross_page (3)
        {
            "id": "pdf-ext-010",
            "computed_answer": True,
            "pdf": "samples/sample_multipage_audit.pdf",
            "category": "pdf_cross_page",
            "evidence_page": 2,
            "question": "跨页计算：第 1 页 ZONE A VERIFIED TOTAL 与第 2 页 ZONE B VERIFIED TOTAL 合计是多少 KWH？只回答数字。",
            "reference": "400.0",
            "match_mode": "numeric",
        },
        {
            "id": "pdf-ext-011",
            "pdf": "samples/sample_multipage_audit.pdf",
            "category": "pdf_cross_page",
            "evidence_page": 2,
            "question": "两页审计扫描 PDF 中，第 2 页底部的最终审计员编号（FINAL AUDITOR CODE）是什么？请直接给出精确编号。",
            "reference": "AUD-7104-Q9",
            "match_mode": "substring",
        },
        {
            "id": "pdf-ext-012",
            "computed_answer": True,
            "pdf": "samples/sample_procurement_2p.pdf",
            "category": "pdf_cross_page",
            "evidence_page": 2,
            "question": "跨页汇总：两页硬件采购 PDF 中，第 1 页 PAGE 1 HARDWARE SUBTOTAL 与第 2 页 PAGE 2 SERVICE FEE 合计是多少美元？只回答数字。",
            "reference": "6000.00",
            "match_mode": "numeric",
        },
    ]
    jsonl_path = samples_dir / "dataset_pdf_ext.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return jsonl_path


if __name__ == "__main__":
    out = build_pdf_samples(Path(__file__).resolve().parent / "samples")
    print(f"Generated redistributable PDF extension dataset: {out} (4 PDFs, 6 pages, 12 items)")
