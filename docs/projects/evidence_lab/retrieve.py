"""只用问题和页图计算视觉检索分数。复算排名时再读 OCR 和标注。"""
import argparse
import json
from pathlib import Path

from page_lab import EMBED_ID, EMBED_REV, load_corpus, model_options, read_image


def encode(model, processor, part, instruction):
    import torch

    messages = [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": [part]},
    ]
    batch = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    batch.pop("token_type_ids", None)
    # 每次只有一个样本，无填充，最后位置即最后一个有效 token。
    with torch.inference_mode():
        hidden = model(**batch, use_cache=False).last_hidden_state[0, -1]
        return torch.nn.functional.normalize(hidden.float(), dim=0).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights", help="本地同版本权重目录，默认下载固定版本")
    args = parser.parse_args()
    pages, cases = load_corpus(args.directory)
    target = args.directory / "ranking.json"
    if target.exists():
        parser.error("ranking.json 已存在，请使用新的实验目录")

    import torch
    from transformers import AutoProcessor, Qwen3VLModel

    kwargs = model_options(args.weights, EMBED_REV)
    processor = AutoProcessor.from_pretrained(args.weights or EMBED_ID, **kwargs)
    model = Qwen3VLModel.from_pretrained(
        args.weights or EMBED_ID, dtype=torch.bfloat16, **kwargs
    ).to("cuda").eval()
    vectors = {}
    for key in pages:
        part = {"type": "image", "image": read_image(args.directory, pages, key)}
        vectors[key] = encode(model, processor, part, "Represent the user's input.")
        print("indexed", key, flush=True)

    scores = {}
    paraphrases = json.loads(Path(__file__).with_name("paraphrases.json").read_text(encoding="utf-8"))
    instruction = "Retrieve the document page that provides evidence for answering this question."
    for case in cases:
        entry = {}
        for prefix, text in [("", case["question"]), ("alt_", paraphrases[case["id"]])]:
            query = encode(model, processor, {"type": "text", "text": text}, instruction)
            entry[prefix + "question"] = text
            entry[prefix + "cosine"] = {k: float(query @ v) for k, v in vectors.items()}
        scores[case["id"]] = entry
    data = dict(model=EMBED_ID, revision=EMBED_REV, instruction=instruction, dimension=query.numel(),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                pages={k: v["sha256"] for k, v in pages.items()}, scores=scores)
    with target.open("x", encoding="utf-8") as out:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
