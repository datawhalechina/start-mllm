"""第八章视觉 Agent 参考项目：同一批固定样例对比三条决策路径并归档完整工具轨迹。

三条路径：
  1. direct_answer        : 直接整页回答（不调工具）
  2. locate_and_crop      : 模型先定位证据框 -> 调 crop_png_normalized 裁剪放大 -> 二次作答
  3. locate_fail_fallback : 模拟/真实定位解析失败（或越界）后安全降级回退到整页或预算 OCR 兜底

支持 --mock 离线运行（PDF 拆页依赖 PyMuPDF）与 Transformers 本地 RTX 4060 实跑。

运行：
    python docs/chapter8/app/visual_agent_reference.py --mock
    python docs/chapter8/app/visual_agent_reference.py --model output/models/Qwen3-VL-2B-Instruct --output docs/chapter8/app/results/rtx4060_visual_agent_traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
_DOCQA = _DOCS / "projects" / "docqa_flagship"
for p in (_DOCS, _DOCQA):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from learner_io import validate_output_paths
import app_docqa_demo as demo_mod
import run_docqa_benchmark as bench_mod


def run_agent_case(
    pages: list[Path],
    record: dict,
    mode: str,
    invoke_fn,
    *,
    force_bad_locate: bool = False,
    fallback_route: str = "real_ocr",
    ocr_extractor=None,
) -> dict:
    """执行单题视觉 Agent 轨迹并记录每一步工具调用、状态与耗时。"""
    t0 = time.perf_counter()
    trace: list[dict] = []
    dataset_dir = pages[0].parent
    rel_pages = [p.name if p.parent == dataset_dir else str(p) for p in pages]
    work_rec = {
        "id": record["id"],
        "pages": rel_pages,
        "evidence_page": record.get("evidence_page", 1),
        "crop_bbox": [0.0, 0.0, 1.0, 1.0],
        "question": record["question"],
        "reference": record.get("reference"),
        "ocr_blocks": {},
    }

    if mode == "direct_answer":
        msgs = bench_mod.build_messages_for_route(work_rec, dataset_dir, "full_page")
        ans = invoke_fn(msgs, work_rec)
        trace.append({"step": 1, "action": "direct_vlm_answer", "status": "ok"})
    elif mode in ("locate_and_crop", "locate_fail_fallback"):
        loc_msgs = bench_mod.build_auto_crop_locate_messages(work_rec, dataset_dir)
        loc_raw = "INVALID_BBOX_OUTPUT" if force_bad_locate else invoke_fn(loc_msgs, work_rec)
        pred_page, pred_bbox, parsed = bench_mod.parse_predicted_crop(loc_raw, len(rel_pages))
        trace.append({
            "step": 1,
            "action": "locate_evidence_bbox",
            "raw_output": loc_raw[:120],
            "parsed": parsed,
            "page": pred_page,
            "bbox": pred_bbox,
        })
        if parsed:
            msgs = bench_mod.build_messages_for_route(
                work_rec,
                dataset_dir,
                "auto_crop",
                override_crop=(pred_page, pred_bbox),
            )
            ans = invoke_fn(msgs, work_rec)
            trace.append({"step": 2, "action": "crop_and_answer", "status": "ok"})
        else:
            # 定位失败：安全降级到预设兜底路线（real_ocr 或 full_page），绝不死循环
            trace.append({"step": 2, "action": f"fallback_to_{fallback_route}", "status": "degraded"})
            msgs = bench_mod.build_messages_for_route(
                work_rec,
                dataset_dir,
                fallback_route,
                max_ocr_chars=900,
                ocr_extractor=ocr_extractor,
            )
            ans = invoke_fn(msgs, work_rec)
            trace.append({"step": 3, "action": "fallback_answer", "status": "ok"})
    else:
        raise ValueError(f"Unsupported agent mode: {mode}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ok = bench_mod.score_prediction(ans, record["reference"], record["match_mode"])
    return {
        "id": record["id"],
        "category": record["category"],
        "mode": mode,
        "reference": record["reference"],
        "prediction": ans,
        "correct": ok,
        "elapsed_ms": elapsed_ms,
        "trace": trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=_DOCQA / "holdout" / "dataset_pdf_holdout_v1.jsonl")
    parser.add_argument("--model", default="output/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--max-image-side", type=int, default=1280)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的输出轨迹文件")
    args = parser.parse_args()

    out_path = args.output if args.output is not None else (None if args.mock else Path("output/visual_agent_traces.jsonl"))

    # 选取最具对照价值的 4 题（含小字表格回归难例 + 扫描证号 + 两道跨页题）
    target_ids = {"holdout-001", "holdout-004", "holdout-007", "holdout-008"}
    records = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [r for r in records if r["id"] in target_ids]
    if out_path is not None:
        protected = {args.dataset, *(_DOCQA / r["pdf"] for r in records if isinstance(r.get("pdf"), str))}
        try:
            validate_output_paths(protected, out_path, overwrite=args.overwrite, flag_name="--output")
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))

    if len(selected) != 4 or {r["id"] for r in selected} != target_ids:
        parser.error("expected four distinct holdout cases")
    if args.mock:
        print("MOCK: reference answers for control-flow testing only")
        def invoke_fn(msgs, rec):
            if any("仅输出 JSON" in str(m.get("content", "")) for m in msgs):
                return '{"page": 1, "bbox": [0.05, 0.70, 0.60, 0.90]}'
            return rec["reference"]
        ocr_ext = lambda _p: [{"bbox": [0, 0, 10, 10], "text": "MOCK_OCR"}]
    else:
        invoke_fn, _ = bench_mod._build_transformers_caller(args.model, max_image_side=args.max_image_side)
        ocr_ext = None

    results: list[dict] = []
    for rec in selected:
        with tempfile.TemporaryDirectory() as tmp:
            pages = demo_mod.prepare_document_pages(_DOCQA / rec["pdf"], Path(tmp), max_pages=4)
            for mode in ("direct_answer", "locate_and_crop", "locate_fail_fallback"):
                row = run_agent_case(
                    pages,
                    rec,
                    mode,
                    invoke_fn,
                    force_bad_locate=(mode == "locate_fail_fallback"),
                    fallback_route="real_ocr",
                    ocr_extractor=ocr_ext,
                )
                row["mock"] = args.mock
                row["model"] = "mock" if args.mock else Path(args.model).name
                results.append(row)
                print(
                    f"[{mode:20s}] {row['id']} ok={row['correct']} ms={row['elapsed_ms']:7.1f} "
                    f"steps={len(row['trace'])} pred={row['prediction'][:60]!r}"
                )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
        print(f"Saved agent traces to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
