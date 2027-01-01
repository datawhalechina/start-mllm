"""对同一问题干预证据页，逐题保存原始回答。"""
import argparse
import json
from pathlib import Path

from page_lab import (
    OCR_GROUPS, READER_ID, READER_REV, interventions, load_corpus, load_ranking, model_options,
    output_key, read_image,
)


def load_reader(weights, *, channels_last=True):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    kwargs = model_options(weights, READER_REV)
    processor = AutoProcessor.from_pretrained(weights or READER_ID, **kwargs)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        weights or READER_ID, dtype=torch.bfloat16, **kwargs
    ).to("cuda").eval()
    # 固定卷积权重的内存格式，所有读图组保持一致。数值差异见 patch_probe.py。
    if channels_last:
        torch.nn.utils.convert_conv3d_weight_memory_format(
            model.model.visual.patch_embed.proj, torch.channels_last_3d
        )
    return model, processor


def messages(question, sources):
    content = []
    for key, image, ocr in sources:
        document, number = key.split("P")
        content.append({"type": "text", "text": f"资料 {document} 第 {number} 页\n"})
        if image is not None:
            content.append({"type": "image", "image": image})
        if ocr is not None:
            content.append({"type": "text", "text": f"页面 OCR 记录\n{ocr}\n"})
    content.append({"type": "text", "text": (
        "请只根据本次提供的页面回答。缺页、找不到字段或看不清时只回答 MISSING。"
        "证据充分时只输出一个数字或原样编号，不要解释。\n问题：" + question
    )})
    return [{"role": "user", "content": content}]


def encode(processor, directory, pages, keys, question, device, group="visual"):
    sources = [
        (key, None if group == "ocr" else read_image(directory, pages, key),
         pages[key]["ocr"] if group in OCR_GROUPS else None)
        for key in keys
    ]
    return prepare_batch(processor, messages(question, sources), device)


def prepare_batch(processor, request, device):
    batch = processor.apply_chat_template(
        request, add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True, return_tensors="pt"
    ).to(device)
    batch.pop("token_type_ids", None)
    return batch


def generate(model, processor, batch):
    import torch

    length = batch.input_ids.shape[1]
    with torch.inference_mode():
        ids = model.generate(**batch, max_new_tokens=24, do_sample=False)[0, length:].tolist()
    eos = model.generation_config.eos_token_id
    return dict(text=processor.decode(ids, skip_special_tokens=True),
                finished=bool(ids and ids[-1] in (eos if isinstance(eos, list) else [eos])),
                prompt_tokens=length, image_tokens=int((batch.input_ids == model.config.image_token_id).sum()),
                generated_tokens=len(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights", help="本地同版本权重目录，默认下载固定版本")
    args = parser.parse_args()
    root = args.directory
    pages, cases = load_corpus(root)
    ranking = load_ranking(root / "ranking.json", pages, cases)
    target = root / "answers.jsonl"
    if target.exists():
        parser.error("answers.jsonl 已存在，请使用新的实验目录")

    import torch

    model, processor = load_reader(args.weights)
    with target.open("x", encoding="utf-8") as out:
        for case in cases:
            qid = case["id"]
            groups = interventions(ranking[qid], case["gold"])
            outputs = {}
            # 同题、同序、同模态只生成一次。空串代表无资料。
            for group, keys in groups.items():
                selection = output_key(group, keys)
                if selection not in outputs:
                    batch = encode(processor, root, pages, keys, case["question"], model.device, group)
                    outputs[selection] = generate(model, processor, batch)
            row = dict(id=qid, model=READER_ID, revision=READER_REV, outputs=outputs,
                       peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
            print(qid, {key: v["text"] for key, v in outputs.items()}, flush=True)


if __name__ == "__main__":
    main()
