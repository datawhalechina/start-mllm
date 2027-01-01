"""共享页库、检索和干预条件。排序函数只接收问题与候选页的特征。"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path

RETRIEVERS = ("bm25", "visual", "fusion")
OCR_GROUPS = ("ocr", "both")
EMBED_ID = "Qwen/Qwen3-VL-Embedding-2B"
EMBED_REV = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
READER_ID = "Qwen/Qwen3.5-2B"
READER_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WEIGHT_FILES = {
    "87c7102498dcde7456f24cfd30239ca606ed9063": ("model.safetensors",
                 "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad"),
    EMBED_REV: ("model.safetensors",
                "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1"),
    READER_REV: ("model.safetensors-00001-of-00001.safetensors",
                 "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"),
}


def model_options(weights, revision):
    if not weights:
        return {"revision": revision}
    filename, expected = WEIGHT_FILES[revision]
    digest = hashlib.sha256()
    with (Path(weights) / filename).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{filename} 与固定模型版本不符")
    return {"local_files_only": True}


def read_image(directory: Path, pages: dict, key: str, *, full=False):
    from PIL import Image

    if not re.fullmatch(r"D[1-9]\d*P[1-9]\d*", key):
        raise ValueError(f"非法页号 {key}")
    path = directory / (f"{key}.full.png" if full else f"{key}.png")
    if hashlib.sha256(path.read_bytes()).hexdigest() != pages[key]["full_sha256" if full else "sha256"]:
        raise ValueError(f"{key} 与页库哈希不一致，请重新渲染")
    with Image.open(path) as im:
        return im.convert("RGB")


def load_corpus(directory: Path):
    data = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    pages, cases = data["pages"], data["cases"]
    if len(pages) != 10 or len(cases) != 20 or len({q["id"] for q in cases}) != 20:
        raise ValueError("冻结页库应有 10 页、20 道互异的题")
    for q in cases:
        gold = q["gold"]
        if not 1 <= len(gold) <= 2 or len(set(gold)) != len(gold) or not set(gold) <= pages.keys():
            raise ValueError(f"{q['id']} 缺少有效的证据页标注")
    return pages, cases


def words(text):
    # 只保留当前合成页常见的英文单词和数字串，不做中文分词或翻译。
    return re.findall(r"[a-z]+|\d+", text.lower())


def bm25(question, texts, k1=1.2, b=0.75):
    """返回分数。完全不命中时让词法检索返回空结果，避免靠文件顺序猜中。"""
    docs = {key: Counter(words(text)) for key, text in texts.items()}
    avg = sum(sum(d.values()) for d in docs.values()) / len(docs)
    scores = dict.fromkeys(docs, 0.0)
    for word in sorted(set(words(question))):
        df = sum(word in d for d in docs.values())
        if not df:
            continue
        idf = math.log1p((len(docs) - df + 0.5) / (df + 0.5))
        for key, counts in docs.items():
            tf = counts[word]
            norm = 1 - b + b * sum(counts.values()) / avg
            scores[key] += idf * tf * (k1 + 1) / (tf + k1 * norm)
    return scores


def rank(scores):
    return sorted(scores, key=lambda k: (-scores[k], k))


def rankings(question, texts, visual):
    """等权 RRF，排名从 1 开始。两条检索链各自打分，避免直接加不同尺度的分数。"""
    if set(texts) != set(visual) or not all(math.isfinite(v) and abs(v) <= 1.00001 for v in visual.values()):
        raise ValueError("视觉余弦分数与页库不匹配")
    sparse = bm25(question, texts)
    lexical = [k for k in rank(sparse) if sparse[k] > 0]
    dense = rank(visual)
    combined = Counter()
    for order in (lexical, dense):
        for pos, key in enumerate(order, 1):
            combined[key] += 1 / (60 + pos)
    return dict(bm25=lexical, visual=dense, fusion=rank(combined))


def interventions(orders, gold):
    """只有对照组能读到 gold。逆序组只交换展示顺序，保留同一组页号。"""
    actual = {method: orders[method][:2] for method in RETRIEVERS}
    wrong = [page for page in orders["fusion"] if page not in gold][:2]
    if len(wrong) != 2:
        raise ValueError("页库不足以构造两张无关页")
    groups = dict(**actual, reverse=actual["fusion"][::-1], oracle=list(gold), wrong=wrong, empty=[])
    groups.update(top1=actual["fusion"][:1], ocr=actual["fusion"], both=actual["fusion"])
    if len(gold) == 2:
        groups.update(first_only=gold[:1], second_only=gold[1:])
    return groups


def output_key(group, keys):
    return (group + ":" if group in OCR_GROUPS else "") + ",".join(keys)


def load_ranking(path, pages, cases, *, paraphrases=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["model"], data["revision"]) != (EMBED_ID, EMBED_REV):
        raise ValueError("检索模型版本不符")
    if data["pages"] != {k: v["sha256"] for k, v in pages.items()}:
        raise ValueError("检索结果与当前页库不一致")
    scores = data["scores"]
    if set(scores) != {case["id"] for case in cases}:
        raise ValueError("题号与检索结果不一致")
    texts = {key: row["ocr"] for key, row in pages.items()}
    result = {}
    for case in cases:
        entry = scores[case["id"]]
        prefix = "alt_" if paraphrases is not None else ""
        question = case["question"] if paraphrases is None else paraphrases[case["id"]]
        if entry[prefix + "question"] != question:
            raise ValueError("问题与检索版本不一致")
        result[case["id"]] = rankings(question, texts, entry[prefix + "cosine"])
    return result
