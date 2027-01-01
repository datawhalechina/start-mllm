"""公开空白表单的字段读取。仅在准备阶段访问固定来源，推理阶段只传像素和问题。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

from read_pages import generate, load_reader, prepare_batch

SOURCE = "https://www.irs.gov/pub/irs-prior/{}--2025.pdf"
FIELDS = {"catalog": "Cat. No.", "sequence": "Sequence No."}
VIEWS = ("thumbnail", "page", "region")


def manifest():
    return json.loads(Path(__file__).with_name("forms_2025.json").read_text("utf-8"))


def tasks():
    for form, row in manifest().items():
        if not re.fullmatch(r"f[0-9]+(?:s[0-9])?", form):
            raise ValueError("表单 ID 无效")
        for field in FIELDS:
            if row[field] is not None:
                yield form, field, row[field]


def question_for(field):
    return f"请只输出页面上 {FIELDS[field]} 后的完整编号，保留前导零和字母，不要解释。"


def prepare(root, local):
    import fitz
    from PIL import Image

    target = root / "forms"
    target.mkdir(parents=True, exist_ok=False)
    index = {}
    for form, spec in manifest().items():
        if local:
            pdf = (local / (form + ".pdf")).read_bytes()
        else:
            with urlopen(SOURCE.format(form), timeout=45) as resp:
                pdf = resp.read(2**20)
        if sha256(pdf).hexdigest() != spec["sha256"]:
            raise ValueError(f"{form} 文件哈希变化，请核对来源与年份")
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            # 部分表单的无障碍标签树损坏。仅对内存副本忽略此树，保留页面、文字和批注。
            doc.xref_set_key(doc.pdf_catalog(), "StructTreeRoot", "null")
            page = doc[0]
            path = target / f"{form}-page.png"
            page.get_pixmap(dpi=150).save(str(path))
            with Image.open(path) as im:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                im.save(target / f"{form}-thumbnail.png")
            for field, phrase in FIELDS.items():
                if spec[field] is None:
                    continue
                anchors = page.search_for(phrase)
                if len(anchors) != 1:
                    raise ValueError(f"{form} 标签不唯一")
                x, y, xx, yy = anchors[0]
                # 用标签及固定边距定位。坐标单位为 PDF 点，定位不查询目标编号。
                area = fitz.Rect(x - 30, y - 24, xx + 100, yy + 24) & page.rect
                name = f"{form}-{field}"
                page.get_pixmap(dpi=150, clip=area).save(str(target / f"{name}.png"))
                index[name] = list(area)
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(target.glob("*.png"))}
    (target / "regions.json").write_text(json.dumps(dict(boxes=index, hashes=hashes), indent=2), "utf-8")


def measure(root, weights):
    from PIL import Image

    model, processor = load_reader(weights)
    source = root / "forms"
    regions = json.loads((source / "regions.json").read_text("utf-8"))
    with (root / "public_forms.jsonl").open("x", encoding="utf-8") as out:
        for form, field, _ in tasks():
            key = f"{form}-{field}"
            question = question_for(field)
            results = {}
            for view in VIEWS:
                path = source / f"{form}-{field if view == 'region' else view}.png"
                digest = sha256(path.read_bytes()).hexdigest()
                if digest != regions["hashes"][path.name]:
                    raise ValueError("输入图片已改变")
                with Image.open(path) as im:
                    msg = [{"role": "user", "content": [
                        {"type": "image", "image": im.convert("RGB")}, {"type": "text", "text": question}
                    ]}]
                    batch = prepare_batch(processor, msg, model.device)
                results[view] = dict(sha256=digest, **generate(model, processor, batch))
            row = dict(form=form, field=field, box=regions["boxes"][key], outputs=results)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(key, [v["text"].strip() for v in results.values()], flush=True)


def report(root):
    rows = [json.loads(s) for s in (root / "public_forms.jsonl").read_text("utf-8").splitlines()]
    if [(r["form"], r["field"]) for r in rows] != [(f, k) for f, k, _ in tasks()]:
        raise ValueError("字段记录不完整")
    images = {}
    for row in rows:
        x, y, xx, yy = row["box"]
        if not (0 <= x < xx <= 612 and 0 <= y < yy <= 792) or set(row["outputs"]) != set(VIEWS):
            raise ValueError("裁剪框或图像条件有误")
        for view, output in row["outputs"].items():
            key = (row["form"], row["field"] if view == "region" else view)
            digest = output["sha256"]
            if not re.fullmatch("[a-f0-9]{64}", digest) or images.setdefault(key, digest) != digest:
                raise ValueError("同一页面的图像哈希不一致")
    summary = {}
    for view in VIEWS:
        hits = {k: [] for k in FIELDS}
        for row, (form, field, gold) in zip(rows, tasks()):
            out = row["outputs"][view]
            if out["finished"] and out["text"].strip() == gold:
                hits[field].append(form)
        summary[view] = hits
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--measure", action="store_true")
    parser.add_argument("--pdf-dir", type=Path, help="可选，预下载的 f1040.pdf 等文件")
    parser.add_argument("--weights")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.directory, args.pdf_dir)
        return
    if args.measure:
        measure(args.directory, args.weights)
    for name, groups in report(args.directory).items():
        print(name, sum(map(len, groups.values())), groups)


if __name__ == "__main__":
    main()
