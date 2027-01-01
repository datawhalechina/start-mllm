"""旗舰文档问答评测集生成器（v1.1.0，纯标准库，CC-BY-NC-SA 4.0 可再分发）。

生成 10 张确定性文档图像与 16 道标注题，覆盖 5 类典型文档难度：
  1. plain_text  （普通文本通知/条款）
  2. dense_table （密集表格与多列数字）
  3. scanned_doc （模拟扫描件：灰底与噪点）
  4. cross_page  （跨页多图汇总与对比）
  5. fine_print_hard（高分辨率文档中的微缩文字）

每道题均附带 reference、evidence_page、crop_bbox、match_mode、scoring_rule 与 OCR 参考块（ocr_blocks），
可供 run_docqa_benchmark.py 对比整页、模拟与真实 OCR、标注框与自主裁剪五条路线。

运行：
    python docs/projects/docqa_flagship/build_docqa_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))

from sample_images import Canvas

DATASET_VERSION = "1.1.0"


def _add_scan_speckles(canvas: Canvas, seed_step: int = 29) -> None:
    """在灰底上叠加确定性微弱噪点，模拟扫描件底纹。"""
    for y in range(6, canvas.height - 6, 11):
        for x in range(6, canvas.width - 6, seed_step):
            if (x * 7 + y * 13) % 5 == 0:
                canvas.rect(x, y, 2, 2, (195, 195, 190))


def _make_pages(img_dir: Path) -> dict[str, list[dict]]:
    """生成 8 张文档页 PNG，并返回每页对应的模拟 OCR 文本块（文本 + 像素框）。"""
    img_dir.mkdir(parents=True, exist_ok=True)
    ocr_map: dict[str, list[dict]] = {}

    # 1. plain_text: notice_p1.png
    c = Canvas(640, 420, (252, 253, 255))
    c.rect(0, 0, 640, 56, (30, 58, 95))
    c.text(24, 18, "SYSTEM RELEASE NOTICE", scale=3, color=(255, 255, 255))
    c.text(28, 90, "RELEASE ID: REL-2026-04", scale=2, color=(25, 35, 50))
    c.text(28, 130, "WINDOW: 2026-04-18 02:00 UTC", scale=2, color=(25, 35, 50))
    c.text(28, 170, "OWNER: OPS-TEAM-B", scale=2, color=(25, 35, 50))
    c.text(28, 210, "ROLLBACK LIMIT: 15 MIN", scale=2, color=(25, 35, 50))
    (img_dir / "notice_p1.png").write_bytes(c.png())
    ocr_map["notice_p1.png"] = [
        {"text": "SYSTEM RELEASE NOTICE", "bbox": [24, 18, 420, 44]},
        {"text": "RELEASE ID: REL-2026-04", "bbox": [28, 90, 360, 110]},
        {"text": "WINDOW: 2026-04-18 02:00 UTC", "bbox": [28, 130, 430, 150]},
        {"text": "OWNER: OPS-TEAM-B", "bbox": [28, 170, 290, 190]},
        {"text": "ROLLBACK LIMIT: 15 MIN", "bbox": [28, 210, 340, 230]},
    ]

    # 2. plain_text: policy_p1.png
    c = Canvas(640, 420, (255, 255, 255))
    c.rect(0, 0, 640, 52, (42, 82, 65))
    c.text(24, 16, "API QUOTA POLICY", scale=3, color=(255, 255, 255))
    c.text(28, 86, "TIER: PRO-STANDARD", scale=2, color=(25, 35, 45))
    c.text(28, 126, "MAX RPM: 120", scale=2, color=(25, 35, 45))
    c.text(28, 166, "MAX IMAGE SIZE: 10 MB", scale=2, color=(25, 35, 45))
    c.text(28, 206, "RETRY AFTER: 30 SEC", scale=2, color=(25, 35, 45))
    (img_dir / "policy_p1.png").write_bytes(c.png())
    ocr_map["policy_p1.png"] = [
        {"text": "API QUOTA POLICY", "bbox": [24, 16, 360, 42]},
        {"text": "TIER: PRO-STANDARD", "bbox": [28, 86, 310, 106]},
        {"text": "MAX RPM: 120", "bbox": [28, 126, 220, 146]},
        {"text": "MAX IMAGE SIZE: 10 MB", "bbox": [28, 166, 340, 186]},
        {"text": "RETRY AFTER: 30 SEC", "bbox": [28, 206, 310, 226]},
    ]

    # 3. dense_table: invoice_table_p1.png
    c = Canvas(720, 460, (255, 255, 255))
    c.rect(20, 20, 680, 42, (35, 48, 68))
    c.text(32, 32, "INVOICE INV-8841  DATE: 2026-05-09", scale=2, color=(255, 255, 255))
    c.rect(20, 80, 680, 32, (230, 236, 245))
    c.text(32, 90, "ITEM          QTY    UNIT     AMOUNT", scale=2, color=(25, 35, 50))
    rows = [
        ("GPU-NODE-A     2    120.50    241.00", 132),
        ("SSD-STORE      4     18.25     73.00", 168),
        ("NET-EGRESS    10      4.60     46.00", 204),
    ]
    for txt, y in rows:
        c.text(32, y, txt, scale=2, color=(30, 30, 35))
    c.rect(20, 248, 680, 4, (140, 150, 165))
    c.text(32, 272, "SUBTOTAL: 360.00", scale=2, color=(30, 30, 35))
    c.text(32, 308, "TAX 8%: 28.80", scale=2, color=(30, 30, 35))
    c.rect(20, 346, 680, 50, (238, 246, 238))
    c.text(32, 362, "TOTAL DUE USD: 388.80", scale=2, color=(20, 95, 45))
    (img_dir / "invoice_table_p1.png").write_bytes(c.png())
    ocr_map["invoice_table_p1.png"] = [
        {"text": "INVOICE INV-8841 DATE: 2026-05-09", "bbox": [32, 32, 560, 52]},
        {"text": "GPU-NODE-A 2 120.50 241.00", "bbox": [32, 132, 620, 152]},
        {"text": "SSD-STORE 4 18.25 73.00", "bbox": [32, 168, 620, 188]},
        {"text": "NET-EGRESS 10 4.60 46.00", "bbox": [32, 204, 620, 224]},
        {"text": "SUBTOTAL: 360.00", "bbox": [32, 272, 280, 292]},
        {"text": "TAX 8%: 28.80", "bbox": [32, 308, 240, 328]},
        {"text": "TOTAL DUE USD: 388.80", "bbox": [32, 362, 360, 382]},
    ]

    # 4. dense_table: metrics_table_p1.png
    c = Canvas(720, 460, (255, 255, 255))
    c.rect(20, 20, 680, 42, (48, 62, 88))
    c.text(32, 32, "SERVING BENCHMARK TABLE RTX 4090", scale=2, color=(255, 255, 255))
    c.rect(20, 80, 680, 32, (235, 240, 248))
    c.text(32, 90, "ENGINE     CONC    P95-MS     QPS", scale=2, color=(25, 35, 50))
    m_rows = [
        ("VLLM-FP16    8      840      9.5", 136),
        ("VLLM-BF16   16     1120     14.2", 176),
        ("SGLANG-BF16 16      980     15.8", 216),
    ]
    for txt, y in m_rows:
        c.text(32, y, txt, scale=2, color=(30, 30, 35))
    c.text(32, 284, "NOTE: MAX-MODEL-LEN 8192", scale=2, color=(90, 95, 105))
    (img_dir / "metrics_table_p1.png").write_bytes(c.png())
    ocr_map["metrics_table_p1.png"] = [
        {"text": "SERVING BENCHMARK TABLE RTX 4090", "bbox": [32, 32, 580, 52]},
        {"text": "VLLM-FP16 8 840 9.5", "bbox": [32, 136, 540, 156]},
        {"text": "VLLM-BF16 16 1120 14.2", "bbox": [32, 176, 540, 196]},
        {"text": "SGLANG-BF16 16 980 15.8", "bbox": [32, 216, 540, 236]},
    ]

    # 5. scanned_doc: scan_receipt_p1.png
    c = Canvas(640, 440, (232, 230, 224))
    _add_scan_speckles(c, seed_step=23)
    c.rect(36, 28, 568, 384, (240, 238, 233))
    c.text(56, 48, "CAFE NORTHGATE RECEIPT", scale=2, color=(55, 55, 55))
    c.text(56, 92, "DATE: 2026-03-21", scale=2, color=(65, 65, 65))
    c.text(56, 136, "LATTE X2          48.00", scale=2, color=(65, 65, 65))
    c.text(56, 172, "SANDWICH X1       26.50", scale=2, color=(65, 65, 65))
    c.text(56, 220, "SUBTOTAL          74.50", scale=2, color=(65, 65, 65))
    c.text(56, 256, "DISCOUNT          -4.50", scale=2, color=(65, 65, 65))
    c.text(56, 304, "NET PAID CNY      70.00", scale=2, color=(40, 40, 40))
    c.text(56, 356, "AUTH CODE: NG-7749", scale=1, color=(80, 80, 80))
    (img_dir / "scan_receipt_p1.png").write_bytes(c.png())
    ocr_map["scan_receipt_p1.png"] = [
        {"text": "CAFE NORTHGATE RECEIPT", "bbox": [56, 48, 390, 68]},
        {"text": "DATE: 2026-03-21", "bbox": [56, 92, 290, 112]},
        {"text": "SUBTOTAL 74.50", "bbox": [56, 220, 380, 240]},
        {"text": "DISCOUNT -4.50", "bbox": [56, 256, 380, 276]},
        {"text": "NET PAID CNY 70.00", "bbox": [56, 304, 390, 324]},
        {"text": "AUTH CODE: NG-7749", "bbox": [56, 356, 220, 370]},
    ]

    # 6. scanned_doc: scan_order_p1.png
    c = Canvas(640, 440, (228, 228, 222))
    _add_scan_speckles(c, seed_step=19)
    c.rect(32, 28, 576, 384, (238, 237, 232))
    c.text(52, 48, "WAREHOUSE DISPATCH SLIP", scale=2, color=(50, 50, 50))
    c.text(52, 96, "ORDER NO: WH-5092", scale=2, color=(60, 60, 60))
    c.text(52, 140, "BOX COUNT: 14", scale=2, color=(60, 60, 60))
    c.text(52, 184, "GROSS WEIGHT: 82.4 KG", scale=2, color=(60, 60, 60))
    c.text(52, 240, "DEST GATE: D-07", scale=2, color=(60, 60, 60))
    c.text(52, 344, "INSPECTOR STAMP: OK-318", scale=1, color=(75, 75, 75))
    (img_dir / "scan_order_p1.png").write_bytes(c.png())
    ocr_map["scan_order_p1.png"] = [
        {"text": "WAREHOUSE DISPATCH SLIP", "bbox": [52, 48, 400, 68]},
        {"text": "ORDER NO: WH-5092", "bbox": [52, 96, 310, 116]},
        {"text": "BOX COUNT: 14", "bbox": [52, 140, 260, 160]},
        {"text": "GROSS WEIGHT: 82.4 KG", "bbox": [52, 184, 360, 204]},
        {"text": "DEST GATE: D-07", "bbox": [52, 240, 280, 260]},
        {"text": "INSPECTOR STAMP: OK-318", "bbox": [52, 344, 240, 358]},
    ]

    # 7 & 8. cross_page: report_p1.png & report_p2.png
    c1 = Canvas(680, 420, (255, 255, 255))
    c1.rect(0, 0, 680, 54, (36, 70, 110))
    c1.text(24, 18, "QUARTERLY BUDGET REPORT - PAGE 1", scale=2, color=(255, 255, 255))
    c1.text(28, 92, "REGION EAST COMPUTE: 120.0 K USD", scale=2, color=(25, 35, 50))
    c1.text(28, 138, "REGION EAST STORAGE:  35.5 K USD", scale=2, color=(25, 35, 50))
    c1.text(28, 188, "EAST SUBTOTAL:       155.5 K USD", scale=2, color=(20, 75, 45))
    (img_dir / "report_p1.png").write_bytes(c1.png())
    ocr_map["report_p1.png"] = [
        {"text": "QUARTERLY BUDGET REPORT - PAGE 1", "bbox": [24, 18, 540, 40]},
        {"text": "REGION EAST COMPUTE: 120.0 K USD", "bbox": [28, 92, 500, 112]},
        {"text": "REGION EAST STORAGE: 35.5 K USD", "bbox": [28, 138, 500, 158]},
        {"text": "EAST SUBTOTAL: 155.5 K USD", "bbox": [28, 188, 480, 208]},
    ]

    c2 = Canvas(680, 420, (255, 255, 255))
    c2.rect(0, 0, 680, 54, (36, 70, 110))
    c2.text(24, 18, "QUARTERLY BUDGET REPORT - PAGE 2", scale=2, color=(255, 255, 255))
    c2.text(28, 92, "REGION WEST COMPUTE:  90.0 K USD", scale=2, color=(25, 35, 50))
    c2.text(28, 138, "REGION WEST STORAGE:  24.5 K USD", scale=2, color=(25, 35, 50))
    c2.text(28, 188, "WEST SUBTOTAL:       114.5 K USD", scale=2, color=(20, 75, 45))
    c2.text(28, 248, "APPROVER: FIN-DIR-09", scale=2, color=(40, 45, 55))
    (img_dir / "report_p2.png").write_bytes(c2.png())
    ocr_map["report_p2.png"] = [
        {"text": "QUARTERLY BUDGET REPORT - PAGE 2", "bbox": [24, 18, 540, 40]},
        {"text": "REGION WEST COMPUTE: 90.0 K USD", "bbox": [28, 92, 500, 112]},
        {"text": "REGION WEST STORAGE: 24.5 K USD", "bbox": [28, 138, 500, 158]},
        {"text": "WEST SUBTOTAL: 114.5 K USD", "bbox": [28, 188, 480, 208]},
        {"text": "APPROVER: FIN-DIR-09", "bbox": [28, 248, 340, 268]},
    ]

    # 9. fine_print_hard: dense_ledger_hr_p1.png (1800x2400 高分密集账表 + 极小尾注)
    c9 = Canvas(1800, 2400, (245, 244, 240))
    _add_scan_speckles(c9, seed_step=47)
    c9.rect(40, 40, 1720, 88, (32, 48, 72))
    c9.text(64, 64, "ANNUAL CLUSTER AUDIT LEDGER - FY2026", scale=4, color=(255, 255, 255))
    c9.rect(40, 156, 1720, 44, (226, 232, 242))
    c9.text(64, 168, "NODE-ID      RACK    UTIL%    POWER-W    COST-USD    CHECK-CODE", scale=2, color=(25, 35, 50))
    ledger_ocr = [{"text": "ANNUAL CLUSTER AUDIT LEDGER - FY2026", "bbox": [64, 64, 1400, 108]}]
    for i in range(36):
        y = 224 + i * 52
        if i % 2 == 1:
            c9.rect(40, y - 6, 1720, 44, (238, 240, 244))
        util = 61 + (i * 7) % 35
        power = 310 + i * 11
        cost = 420.0 + i * 13.5
        code = f"CHK-{2000 + i * 17:04d}"
        if i == 23:
            # 目标行：微缩字号 + 偏低对比度，整页下采样后极易糊掉
            row_txt = "NODE-024     R-09     87.4      642      934.75      CHK-7391"
            c9.text(64, y + 6, row_txt, scale=1, color=(105, 108, 115))
            ledger_ocr.append({"text": row_txt, "bbox": [64, y + 6, 980, y + 20]})
        else:
            row_txt = f"NODE-{i + 1:03d}     R-{(i % 12) + 1:02d}     {util:02d}.0      {power:03d}      {cost:6.2f}      {code}"
            c9.text(64, y + 4, row_txt, scale=2, color=(45, 50, 58))
            if i in (0, 10, 22, 24, 35):
                ledger_ocr.append({"text": row_txt, "bbox": [64, y + 4, 1420, y + 26]})
    c9.rect(40, 2140, 1720, 3, (150, 155, 165))
    # 极小淡灰页脚审计码（在 1800x2400 整页上仅 7px 高）
    c9.text(68, 2210, "INTERNAL ARCHIVE HASH: AUD-9482-X7", scale=1, color=(118, 118, 118))
    c9.text(68, 2260, "VERIFIED BY: SEC-OPS-14  PAGE 1 OF 1", scale=1, color=(122, 122, 122))
    ledger_ocr.append({"text": "INTERNAL ARCHIVE HASH: AUD-9482-X7", "bbox": [68, 2210, 420, 2224]})
    ledger_ocr.append({"text": "VERIFIED BY: SEC-OPS-14 PAGE 1 OF 1", "bbox": [68, 2260, 440, 2274]})
    (img_dir / "dense_ledger_hr_p1.png").write_bytes(c9.png())
    ocr_map["dense_ledger_hr_p1.png"] = ledger_ocr

    # 10. fine_print_hard: micro_contract_hr_p1.png (1800x2400 合同细则 + 低对比度脚注)
    c10 = Canvas(1800, 2400, (236, 234, 228))
    _add_scan_speckles(c10, seed_step=37)
    c10.rect(48, 48, 1704, 2304, (242, 240, 235))
    c10.text(80, 84, "SERVICE LEVEL AGREEMENT - APPENDIX C", scale=4, color=(40, 45, 55))
    contract_ocr = [{"text": "SERVICE LEVEL AGREEMENT - APPENDIX C", "bbox": [80, 84, 1460, 124]}]
    for i in range(28):
        y = 180 + i * 64
        txt = f"CLAUSE {i + 1:02d}: UPTIME TARGET 99.{5 + (i % 4)} PERCENT WINDOW {10 + i} DAYS"
        c10.text(80, y, txt, scale=2, color=(65, 68, 74))
        if i in (0, 14, 27):
            contract_ocr.append({"text": txt, "bbox": [80, y, 1380, y + 24]})
    # 底部低对比度极小字补充条款（scale=1，像素高度 7px）
    c10.text(84, 2060, "FOOTNOTE A1: LATE PENALTY RATE 1.75 PERCENT PER DAY MAX 15 PERCENT", scale=1, color=(124, 122, 118))
    c10.text(84, 2140, "FOOTNOTE A2: ESCALATION TOKEN SLA-6193-K2 EFFECTIVE 2026-06-01", scale=1, color=(124, 122, 118))
    contract_ocr.append({"text": "FOOTNOTE A1: LATE PENALTY RATE 1.75 PERCENT PER DAY MAX 15 PERCENT", "bbox": [84, 2060, 880, 2074]})
    contract_ocr.append({"text": "FOOTNOTE A2: ESCALATION TOKEN SLA-6193-K2 EFFECTIVE 2026-06-01", "bbox": [84, 2140, 860, 2154]})
    (img_dir / "micro_contract_hr_p1.png").write_bytes(c10.png())
    ocr_map["micro_contract_hr_p1.png"] = contract_ocr

    return ocr_map


def question_records() -> list[dict]:
    """返回 16 道题的元数据，离线复算无须预先生成 PNG 或 JSONL。"""
    specs = [
        # plain_text (3)
        ("docqa-001", "plain_text", ["images/notice_p1.png"], 1, [0.02, 0.18, 0.65, 0.30],
         "通知中的发布编号（RELEASE ID）是什么？", "REL-2026-04", "substring", "答案须包含精确编号 REL-2026-04"),
        ("docqa-002", "plain_text", ["images/notice_p1.png"], 1, [0.02, 0.45, 0.65, 0.62],
         "回滚时限（ROLLBACK LIMIT）是多少分钟？只回答数字。", "15", "numeric", "提取数值并与 15 精确匹配"),
        ("docqa-003", "plain_text", ["images/policy_p1.png"], 1, [0.02, 0.25, 0.60, 0.40],
         "PRO-STANDARD 档位的每分钟最大请求数（MAX RPM）是多少？", "120", "numeric", "提取数值并与 120 精确匹配"),
        # dense_table (3)
        ("docqa-004", "dense_table", ["images/invoice_table_p1.png"], 1, [0.02, 0.72, 0.60, 0.90],
         "这张发票的应付总金额（TOTAL DUE USD）是多少？不要把小计或税额当作总额。", "388.80", "numeric", "提取数值并与 388.80 匹配（误差 <= 0.01）"),
        ("docqa-005", "dense_table", ["images/invoice_table_p1.png"], 1, [0.02, 0.32, 0.95, 0.45],
         "SSD-STORE 这一行的单价（UNIT）与小计（AMOUNT）分别是多少？请输出 JSON：{\"unit\": ..., \"amount\": ...}。",
         '{"unit": "18.25", "amount": "73.00"}', "json_fields", "解析 JSON 并逐字段精确匹配 unit 与 amount"),
        ("docqa-006", "dense_table", ["images/metrics_table_p1.png"], 1, [0.02, 0.42, 0.92, 0.56],
         "压测表中 SGLANG-BF16 在并发 16 时的 P95 延迟是多少毫秒？", "980", "numeric", "提取数值并与 980 精确匹配"),
        # scanned_doc (3)
        ("docqa-007", "scanned_doc", ["images/scan_receipt_p1.png"], 1, [0.05, 0.65, 0.70, 0.78],
         "扫描小票上扣除折扣后的实付金额（NET PAID CNY）是多少？", "70.00", "numeric", "提取数值并与 70.00 匹配"),
        ("docqa-008", "scanned_doc", ["images/scan_receipt_p1.png"], 1, [0.05, 0.76, 0.50, 0.90],
         "扫描小票底部的小字授权码（AUTH CODE）是什么？", "NG-7749", "substring", "小字区域须精确识别 NG-7749"),
        ("docqa-009", "scanned_doc", ["images/scan_order_p1.png"], 1, [0.05, 0.72, 0.50, 0.88],
         "出库单底部小字质检章编号（INSPECTOR STAMP）是什么？", "OK-318", "substring", "小字区域须精确识别 OK-318"),
        # cross_page (3)
        ("docqa-010", "cross_page", ["images/report_p1.png", "images/report_p2.png"], 2, [0.02, 0.40, 0.80, 0.55],
         "跨页汇总：第 1 页 EAST SUBTOTAL 与第 2 页 WEST SUBTOTAL 合计是多少 K USD？", "270.0", "numeric", "155.5 + 114.5 = 270.0，允许 0.01 误差"),
        ("docqa-011", "cross_page", ["images/report_p1.png", "images/report_p2.png"], 1, [0.02, 0.18, 0.80, 0.32],
         "比较第 1 页与第 2 页，REGION EAST COMPUTE 比 REGION WEST COMPUTE 多多少 K USD？", "30.0", "numeric", "120.0 - 90.0 = 30.0"),
        ("docqa-012", "cross_page", ["images/report_p1.png", "images/report_p2.png"], 2, [0.02, 0.54, 0.60, 0.68],
         "这份两页预算报告的审批人编号（APPROVER）位于哪一页，编号是什么？请输出 JSON：{\"page\": 2, \"approver\": \"...\"}。",
         '{"page": 2, "approver": "FIN-DIR-09"}', "json_fields", "解析 JSON 并精确核对 page=2 与 approver=FIN-DIR-09"),
        # fine_print_hard (4): 高分整页上的极小低对比度字，用于拉开 full_page vs crop_zoom / ocr_assist 差异
        ("docqa-013", "fine_print_hard", ["images/dense_ledger_hr_p1.png"], 1, [0.02, 0.58, 0.42, 0.62],
         "在 1800x2400 审计账表中，NODE-024 这一行的校验码（CHECK-CODE）是什么？请直接给出精确编号。",
         "CHK-7391", "substring", "微缩行须精确识别 CHK-7391"),
        ("docqa-014", "fine_print_hard", ["images/dense_ledger_hr_p1.png"], 1, [0.02, 0.90, 0.30, 0.95],
         "审计账表页脚的内部归档哈希（INTERNAL ARCHIVE HASH）是什么？请直接给出精确编号。",
         "AUD-9482-X7", "substring", "7px 极小页脚须精确识别 AUD-9482-X7"),
        ("docqa-015", "fine_print_hard", ["images/micro_contract_hr_p1.png"], 1, [0.03, 0.84, 0.45, 0.88],
         "合同附录 C 底部 FOOTNOTE A1 规定的每日滞纳金费率（LATE PENALTY RATE）是多少个百分点？只回答数字。",
         "1.75", "numeric", "低对比度 7px 脚注须精确提取 1.75"),
        ("docqa-016", "fine_print_hard", ["images/micro_contract_hr_p1.png"], 1, [0.03, 0.88, 0.45, 0.92],
         "合同附录 C 底部 FOOTNOTE A2 的升级令牌（ESCALATION TOKEN）是什么？请直接给出精确编号。",
         "SLA-6193-K2", "substring", "低对比度 7px 脚注须精确识别 SLA-6193-K2"),
    ]
    records = []
    for qid, cat, pages, ev_page, bbox, question, ref, mode, rule in specs:
        records.append({
            "id": qid,
            "computed_answer": qid in {"docqa-010", "docqa-011"},
            "dataset_version": DATASET_VERSION,
            "category": cat,
            "pages": pages,
            "evidence_page": ev_page,
            "crop_bbox": bbox,
            "question": question,
            "reference": ref,
            "match_mode": mode,
            "scoring_rule": rule,
        })
    return records


def build_records(ocr_map: dict[str, list[dict]]) -> list[dict]:
    """生成正式评测样本时附上所有原页的人工 OCR 标注。"""
    records = question_records()
    for record in records:
        record["ocr_blocks"] = {p: ocr_map[Path(p).name] for p in record["pages"]}
    return records


def build_dataset(output_dir: Path) -> Path:
    img_dir = output_dir / "images"
    ocr_map = _make_pages(img_dir)
    records = build_records(ocr_map)
    jsonl_path = output_dir / "dataset_v1.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    return jsonl_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = build_dataset(args.output_dir)
    print(f"Generated DocQA flagship dataset v{DATASET_VERSION}: {out} (16 items, 10 PNG pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
