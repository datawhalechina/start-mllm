"""Replay both PDF datasets with the local Transformers model."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_io import validate_output_paths

from app_docqa_demo import answer_document_question, prepare_document_pages
from run_docqa_benchmark import (
    _build_transformers_caller, attribute_ocr_failure, format_compare_markdown, score_prediction, summarize_results,
)

ROOT = Path(__file__).resolve().parent
DATASETS = {"ext": "samples/dataset_pdf_ext.jsonl", "holdout": "holdout/dataset_pdf_holdout_v1.jsonl"}


def _build_dry_run_caller(route: str, reference: str):
    # auto_crop 会先请求定位，再对含裁剪图的消息提问。每个样本单独回放。
    replies = [reference]
    if route == "auto_crop":
        replies.insert(0, '{"page": 1, "bbox": [0.25, 0.25, 0.75, 0.75]}')
    return lambda _msgs, _rec: replies.pop(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="output/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="离线冒烟校验：拆页、构造消息并回放参考答案，不加载 GPU 模型")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有结果文件")
    parser.add_argument("--fail-on-error", action="store_true", help="任一样本报错时返回非零退出码")
    args = parser.parse_args()

    out_dir = args.output_dir or Path("output/pdf_replay_dry_run" if args.dry_run else "output/pdf_replay")
    prefix = "results_dry_run" if args.dry_run else "results"
    input_paths: set[Path] = set()
    output_paths: list[Path] = []
    for name, source in DATASETS.items():
        ds_path = ROOT / source
        input_paths.add(ds_path)
        for line in ds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if isinstance(rec.get("pdf"), str):
                    input_paths.add(ROOT / rec["pdf"])
        for route in ("full_page", "auto_crop", "real_ocr"):
            output_paths.append(out_dir / name / f"{prefix}_{route}.jsonl")
    try:
        validate_output_paths(input_paths, *output_paths, overwrite=args.overwrite, flag_name="--output-dir")
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))

    torch = None
    if args.dry_run:
        ocr_extractor = lambda _path: [{"bbox": [0, 0, 10, 10], "text": "DRY_RUN_OCR"}]
        peak = lambda: 0.0
        model_label = "dry_run"
    else:
        import torch as _torch
        torch = _torch
        invoke, peak = _build_transformers_caller(args.model, max_image_side=1280)
        ocr_extractor = None
        model_label = Path(args.model).name

    failed = False
    for name, source in DATASETS.items():
        records = [json.loads(line) for line in (ROOT / source).read_text(encoding="utf-8").splitlines() if line]
        if not records:
            raise ValueError(source)
        dry_summaries = []
        for route in ("full_page", "auto_crop", "real_ocr"):
            if torch is not None and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            rows = []
            for rec in records:
                row = {**rec, "route": route, "dry_run": args.dry_run, "model": model_label, "correct": False, "status": "error"}
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        pages = prepare_document_pages(ROOT / rec["pdf"], Path(tmp))
                        if args.dry_run:
                            invoke = _build_dry_run_caller(route, rec["reference"])
                        result = answer_document_question(
                            pages, rec["question"], route, invoke, ocr_extractor=ocr_extractor,
                            reference=rec["reference"], max_ocr_chars=900,
                        )
                        pred = result.pop("answer").strip()
                        if args.dry_run:
                            # 沿用自检输出格式，不把模拟定位、OCR 或耗时记为实测。
                            result = {"pages_used": len(pages)}
                    if not pred:
                        raise ValueError("empty reply")
                    correct = score_prediction(pred, rec["reference"], rec["match_mode"])
                    row.update(result, prediction=pred, correct=correct, status="ok")
                    if route == "real_ocr" and not args.dry_run:
                        row["ocr_attribution"] = attribute_ocr_failure(
                            correct, result["ocr_stats"], computed_answer=rec.get("computed_answer", False))
                except Exception as exc:
                    failed = True
                    row["error"] = str(exc)
                row["peak_vram_mb"] = peak()
                rows.append(row)
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            dest = out_dir / name / f"{prefix}_{route}.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            summary = summarize_results(rows)
            if args.dry_run:
                dry_summaries.append(summary)
            else:
                print(name, summary, peak(), flush=True)
        if dry_summaries:
            print(name, format_compare_markdown(dry_summaries), sep="\n", flush=True)
    return int(failed and (args.fail_on_error or args.dry_run or True))


if __name__ == "__main__":
    raise SystemExit(main())
