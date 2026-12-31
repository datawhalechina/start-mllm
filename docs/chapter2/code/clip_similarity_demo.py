"""真实 CLIP 检索实验。默认用仓库的五张合成图，可用 --image 和多次 --text 自选。"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_runtime import lab_parser, prepare, report
from sample_images import render_sample

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CAPTIONS = {
    "receipt": "a store receipt",
    "error": "a database error message",
    "ui": "a screenshot of a task list",
    "chart": "a bar chart of sales",
    "product": "a desk organizer with three compartments",
}


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("--model", default=MODEL, help="Hugging Face ID 或本地 CLIP 目录")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--text", action="append", help="重复传入多条候选文本")
    args = parser.parse_args()
    if args.text and (len(args.text) < 2 or any(not s.strip() for s in args.text)):
        parser.error("请给出至少两条非空的 --text 候选")
    if args.image and not args.image.is_file():
        parser.error("找不到 --image 文件")
    device = prepare(args, [args.image])

    import torch
    import transformers
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    if args.image:
        with Image.open(args.image) as image:
            images = {"custom": image.convert("RGB")}
    else:
        images = {key: Image.open(io.BytesIO(render_sample(key))).convert("RGB") for key in CAPTIONS}
    texts = args.text or list(CAPTIONS.values())
    options = {"revision": REVISION} if args.model == MODEL else {}
    processor = CLIPProcessor.from_pretrained(args.model, use_fast=False, **options)
    model = CLIPModel.from_pretrained(args.model, **options).to(device).eval()
    inputs = processor(text=texts, images=list(images.values()), return_tensors="pt", padding=True)
    if inputs.input_ids.shape[1] > model.config.text_config.max_position_embeddings:
        parser.error("候选文本超过模型的上下文长度，请缩短 --text")

    with torch.inference_mode():
        outputs = model(**inputs.to(device))
        # CLIPModel 返回归一化后的两个向量。点积是余弦，乘学习到的尺度才得到 logits。
        cosine = outputs.image_embeds @ outputs.text_embeds.T
        logits = outputs.logits_per_image
        probs = logits.softmax(dim=1)
        # 只复制首选项的 logit。原图和原句均未改变，分母里多了一项。
        top = logits.argmax(dim=1, keepdim=True)
        expanded = torch.cat([logits, logits.gather(1, top)], dim=1)
        after = expanded.softmax(dim=1).gather(1, top)

    rows = []
    for i, name in enumerate(images):
        scores = [dict(text=text, cosine=round(float(cosine[i, j]), 6),
                       logit=round(float(logits[i, j]), 6), probability=round(float(probs[i, j]), 6))
                  for j, text in enumerate(texts)]
        rows.append(dict(image=name, scores=scores, top_text=texts[top[i].item()],
                         top_probability_after_duplicate=round(after[i].item(), 6)))
    report(args, device, transformers=transformers.__version__,
           model=args.model if not Path(args.model).is_dir() else Path(args.model).name,
           scale=round(model.logit_scale.exp().item(), 6), rows=rows)


if __name__ == "__main__":
    main()
