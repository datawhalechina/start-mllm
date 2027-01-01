"""把旗舰项目的两套 PDF 渲染成共享页库，保存 OCR、原图与缩略图。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

DOCS = Path(__file__).resolve().parents[2]
FLAGSHIP = DOCS / "projects" / "docqa_flagship"
sys.path.insert(0, str(DOCS))
from learner_ocr import extract_real_ocr_blocks


def questions():
    """这两套冻结题库中，四道 computed_answer 都需要第 1 和第 2 页。"""
    splits = {"ext": "samples/dataset_pdf_ext.jsonl", "holdout": "holdout/dataset_pdf_holdout_v1.jsonl"}
    for split, path in splits.items():
        for line in (FLAGSHIP / path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield split, json.loads(line)


def build(directory):
    import fitz
    from PIL import Image

    records = list(questions())
    files = sorted({row["pdf"] for _, row in records})
    pages, cases = {}, []
    index = {}
    for doc, name in enumerate(files, 1):
        with fitz.open(FLAGSHIP / name) as pdf:
            for n, page in enumerate(pdf, 1):
                key = f"D{doc}P{n}"
                index[name, n] = key
                path = directory / f"{key}.png"
                detail = directory / f"{key}.full.png"
                page.get_pixmap(dpi=150).save(str(detail))
                blocks = extract_real_ocr_blocks(detail)
                with Image.open(detail) as img:
                    resized = img.convert("RGB")
                    resized.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    resized.save(path)
                pages[key] = dict(pdf=name, page=n, ocr="\n".join(b["text"] for b in blocks),
                                  full_sha256=hashlib.sha256(detail.read_bytes()).hexdigest(),
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                print(key, len(blocks), flush=True)
    for split, row in records:
        required = [1, 2] if row.get("computed_answer") else [row["evidence_page"]]
        cases.append(dict(id=row["id"], split=split, question=row["question"], reference=row["reference"],
                          match_mode=row["match_mode"], gold=[index[row["pdf"], n] for n in required]))
    return dict(pages=pages, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("请选择新目录，避免混入不同版本的图片或 OCR")
    args.output_dir.mkdir(parents=True)
    result = build(args.output_dir)
    (args.output_dir / "corpus.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
