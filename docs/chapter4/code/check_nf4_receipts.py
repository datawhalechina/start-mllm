"""用新进程加载 NF4 基座和磁盘适配器，对比六张合成小票的严格抄写结果。"""
import argparse
import base64
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error("请传入保存好的 lora_adapter 目录")
    if args.output_dir.exists():
        parser.error("请使用新的输出目录")

    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor
    from lora_finetune_minimal import load_base_model

    docs = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(docs / "projects"))
    from receipt_lab import review, samples

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("请只选择一张原生支持 BF16 的 CUDA GPU")
    processor = AutoProcessor.from_pretrained(args.adapter, local_files_only=True)
    base = load_base_model(args.model_id, nf4=True)
    model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False).eval()
    args.output_dir.mkdir(parents=True)
    with torch.inference_mode():
        for variant in ("base", "adapter"):
            rows = []
            with model.disable_adapter() if variant == "base" else nullcontext():
                for case, png in samples():
                    image = Image.open(io.BytesIO(png)).convert("RGB")
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": case["question"]},
                    ]}]
                    batch = processor.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True,
                        return_dict=True, return_tensors="pt",
                    ).to(model.device)
                    batch.pop("token_type_ids", None)
                    output = model.generate(**batch, do_sample=False, max_new_tokens=32)
                    tokens = output[0, batch.input_ids.shape[1]:]
                    answer = processor.decode(tokens, skip_special_tokens=True).strip()
                    digest = hashlib.sha256(b"data:image/png;base64," + base64.b64encode(png)).hexdigest()
                    rows.append(dict(id=case["id"], question=case["question"], reference=case["reference"],
                                     dry_run=False, model=f"{Path(args.model_id).name}-nf4-{variant}",
                                     image_sha256=digest, prediction=answer, generated_tokens=len(tokens),
                                     status="ok" if answer else "error"))
            path = args.output_dir / f"receipts_{variant}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            stats = review(rows)
            print(json.dumps(stats, ensure_ascii=False), flush=True)
            if stats["失败请求"]:
                raise RuntimeError("有小票未返回文本")


if __name__ == "__main__":
    main()
