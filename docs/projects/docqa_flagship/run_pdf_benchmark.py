"""Replay both PDF datasets with the local Transformers model."""
import argparse
import json
import tempfile
from pathlib import Path

from app_docqa_demo import answer_document_question, prepare_document_pages
from run_docqa_benchmark import (
    _build_transformers_caller, attribute_ocr_failure, score_prediction, summarize_results,
)

ROOT = Path(__file__).resolve().parent
DATASETS = {"ext": "samples/dataset_pdf_ext.jsonl", "holdout": "holdout/dataset_pdf_holdout_v1.jsonl"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="output/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("output/pdf_replay"))
    args = parser.parse_args()
    import torch
    invoke, peak = _build_transformers_caller(args.model, max_image_side=1280)
    failed = False
    for name, source in DATASETS.items():
        records = [json.loads(line) for line in (ROOT / source).read_text(encoding="utf-8").splitlines() if line]
        if not records:
            raise ValueError(source)
        for route in ("full_page", "auto_crop", "real_ocr"):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            rows = []
            for rec in records:
                row = {**rec, "route": route, "correct": False, "status": "error"}
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        pages = prepare_document_pages(ROOT / rec["pdf"], Path(tmp))
                        result = answer_document_question(pages, rec["question"], route, invoke,
                                                          reference=rec["reference"], max_ocr_chars=900)
                    pred = result.pop("answer").strip()
                    if not pred:
                        raise ValueError("empty reply")
                    correct = score_prediction(pred, rec["reference"], rec["match_mode"])
                    row.update(result, prediction=pred, correct=correct, status="ok")
                    if route == "real_ocr":
                        row["ocr_attribution"] = attribute_ocr_failure(
                            correct, result["ocr_stats"], computed_answer=rec.get("computed_answer", False))
                except Exception as exc:
                    failed = True
                    row["error"] = str(exc)
                row["peak_vram_mb"] = peak()
                rows.append(row)
                torch.cuda.empty_cache()
            dest = args.output_dir / name / f"results_{route}.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            print(name, summarize_results(rows), peak(), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
