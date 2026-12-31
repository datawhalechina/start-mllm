"""检查两份本地权重目录的处理器，在同一图文请求上是否给出完全相同的输入。"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("merged", type=Path)
    parser.add_argument("--image", type=Path, default=Path(__file__).parent / "images/sample_receipt.png")
    parser.add_argument("--question", default="请只输出小票上的商户名称、日期、总金额，不要解释。")
    args = parser.parse_args()
    if not args.base.is_dir() or not args.merged.is_dir() or not args.image.is_file():
        parser.error("需要基座目录、合并目录和本地图片")
    import torch
    from transformers import AutoProcessor

    def encode(path):
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(args.image.resolve())},
            {"type": "text", "text": args.question},
        ]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        return inputs

    before, after = encode(args.base), encode(args.merged)
    if set(before) != set(after):
        raise ValueError(f"输入字段不一致：{set(before) ^ set(after)}")
    for name in sorted(before):
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
        print(name, list(before[name].shape), "OK")


if __name__ == "__main__":
    main()
