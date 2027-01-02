"""
多模态 LoRA 微调教学脚本（单卡 BF16，可选 NF4）
================================
目标：在单进程、单张可见且原生支持 BF16 的 NVIDIA CUDA GPU 上，
      对 Qwen3-VL-4B-Instruct（或其他支持 AutoModelForImageTextToText 的 VLM）做小规模微调。
      CPU、T4、自动卸载不在本示例支持范围。

依赖安装（与 requirements-api.txt 不冲突，需要 torch）：
    python -m pip install -r docs/chapter4/code/requirements.txt
    # 使用 --nf4 时额外安装 bitsandbytes>=0.45.0（归档实测 0.49.1）

最低版本要求：transformers >= 4.57.0（支持 Qwen3-VL 与 Transformers v5 通用接口）

运行前准备（在仓库根目录）：
    1. 准备自己的图文数据，格式同 sample_multimodal_sft.jsonl
    2. 修改下面 DATA_PATH（或传入 --data）指向你的 JSONL
    3. 运行：python docs/chapter4/code/lora_finetune_minimal.py --output-dir output/lora-4b
"""

import json
from pathlib import Path

from PIL import Image


# ======================== 用户配置区 ========================
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DATA_PATH = Path(__file__).with_name("sample_multimodal_sft.jsonl")
OUTPUT_DIR = Path(__file__).resolve().parent / "lora_output"
MAX_SAMPLES = 100          # 本次训练最多读取 100 条样本
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRAD_ACCUM = 4             # 等效 batch_size = 1 * 4 = 4
LR = 2e-4
MAX_SEQ_LEN = 1024         # 包含图像和文本；Qwen3-VL 的示例图本身就占 609 个视觉 token
LORA_R = 16                # LoRA rank：越大表达能力越强，显存越高
LORA_ALPHA = 32            # 常见取值为 rank 或 2 * rank；越大对原模型影响越强
LORA_DROPOUT = 0.05
# Qwen3-VL 文本骨干的微调目标模块（含注意力与 FFN 层），不同模型需查官方文档
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# ==========================================================


from prepare_dataset_manifest import validate_sft_format


def load_jsonl(path: Path) -> list[dict]:
    """加载 JSONL，取前 MAX_SAMPLES 条。"""
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
            if len(samples) >= MAX_SAMPLES:
                break
    return samples


def format_for_qwen25vl(sample: dict) -> dict | None:
    """保留角色与图像占位；图片相对 DATA_PATH 解析，纯文本样本不打开图片。"""
    errors = validate_sft_format(sample, 1, dataset_dir=DATA_PATH.parent)
    if errors:
        raise ValueError("; ".join(errors))
    messages = []
    image_count = 0
    for index, message in enumerate(sample.get("messages", [])):
        role = message["role"]
        if role not in ("system", "user", "assistant") or (role == "system" and index != 0):
            raise ValueError("仅支持开头的 system 和交替的 user/assistant 消息")
        parts = []
        for part in message["content"]:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image" and role == "user":
                path = Path(part["image"])
                if not path.is_absolute():
                    path = DATA_PATH.parent / path
                if not path.is_file():
                    return None
                with Image.open(path) as image:
                    parts.append({"type": "image", "image": image.convert("RGB")})
                image_count += 1
            else:
                raise ValueError("本示例只支持文本回复与 user 消息中的图片")
        if role == "assistant" and not any(p["type"] == "text" and p["text"].strip() for p in parts):
            raise ValueError("assistant 回复不能为空")
        messages.append({"role": role, "content": parts})
    turns = [m["role"] for m in messages if m["role"] != "system"]
    if not turns or len(turns) % 2 or turns != ["user", "assistant"] * (len(turns) // 2):
        raise ValueError("训练样本必须包含完整、交替的 user/assistant 轮次")
    if sample.get("image") and not image_count:
        raise ValueError("顶层 image 不会自动插入占位；请在 user.content 中声明图片")
    return {"messages": messages}


def _images_in(messages):
    return [part["image"] for message in messages for part in message["content"]
            if part["type"] == "image"]


def _encode_prefix(processor, messages, *, generation_prompt=False):
    """边界也走多模态 processor，计入展开后的视觉 token。"""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation_prompt,
    )
    return processor(
        text=[text], images=_images_in(messages) or None,
        add_special_tokens=False, truncation=False,
    )["input_ids"][0]


def collate_fn(batch, processor):
    """只监督每轮 assistant；边界无法对齐或过长时停止，避免静默错训。"""
    texts = [processor.apply_chat_template(
        item["messages"], tokenize=False, add_generation_prompt=False,
    ) for item in batch]
    images = [image for item in batch for image in _images_in(item["messages"])]
    # 不截断视觉 token；Trainer 负责把 CPU batch 移到训练设备。
    inputs = processor(
        text=texts, images=images or None, return_tensors="pt", padding=True,
        add_special_tokens=False, truncation=False,
    )
    labels = inputs["input_ids"].clone()
    for i, item in enumerate(batch):
        positions = [j for j, active in enumerate(inputs["attention_mask"][i].tolist()) if active]
        token_ids = [inputs["input_ids"][i, j].item() for j in positions]
        if len(token_ids) > MAX_SEQ_LEN:
            raise ValueError(f"样本含 {len(token_ids)} tokens，超过 MAX_SEQ_LEN={MAX_SEQ_LEN}；"
                             "请缩短文本、降低图片分辨率或调整预算，不能直接截断视觉 token")
        labels[i, :] = -100
        supervised = 0
        messages = item["messages"]
        for turn, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prompt_ids = _encode_prefix(processor, messages[:turn], generation_prompt=True)
            through_ids = _encode_prefix(processor, messages[:turn + 1])
            start, end = len(prompt_ids), len(through_ids)
            if not (start < end and token_ids[:start] == prompt_ids and token_ids[:end] == through_ids):
                raise ValueError("chat template/tokenizer 前缀不一致，无法安全定位 assistant 标签")
            for j in positions[start:end]:
                labels[i, j] = inputs["input_ids"][i, j]
                supervised += 1
        if not supervised:
            raise ValueError("样本没有可监督的 assistant token")
    inputs["labels"] = labels
    return inputs


class SimpleMultimodalDataset:
    """极简 Dataset，返回格式化后的单条样本。"""
    def __init__(self, samples: list[dict]):
        formatted = [format_for_qwen25vl(s) for s in samples]
        # 过滤掉图片缺失的样本
        before_count = len(formatted)
        self.samples = [s for s in formatted if s is not None]
        skipped = before_count - len(self.samples)
        if skipped > 0:
            print(f"[警告] 跳过 {skipped} 条图片缺失的样本（共 {before_count} 条）")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def verify_adapter(model, processor, item, adapter_dir):
    """同一基座上对照禁用、训练后、从磁盘重载三种状态，检查首个答案 token 的整行 logits。"""
    import torch
    from transformers import AutoProcessor
    def next_logits(current_processor):
        model.eval()
        batch = collate_fn([item], current_processor)
        labels = batch.pop("labels")[0]
        position = int((labels != -100).nonzero()[0].item()) - 1
        if position < 0:
            raise ValueError("首个监督位置前缺少提示词")
        inputs = {key: value.to(model.device) for key, value in batch.items()}
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False).logits
            return logits[0, position].float().cpu()

    trained = next_logits(processor)
    with model.disable_adapter():
        base = next_logits(processor)
    delta = (trained - base).abs().max().item()
    if not 0 < delta < float("inf"):
        raise RuntimeError("训练前后探针输出无变化或含非有限值，请检查梯度与目标模块")
    model.load_adapter(str(adapter_dir), adapter_name="reloaded")
    model.set_adapter("reloaded")
    reloaded = next_logits(AutoProcessor.from_pretrained(adapter_dir, local_files_only=True))
    torch.testing.assert_close(reloaded, trained, rtol=1e-4, atol=1e-4)
    return {"max_delta_vs_base": delta, "max_reload_error": (reloaded - trained).abs().max().item()}


def load_base_model(model_id, *, nf4=False):
    """训练和冷启动评测使用同一套基座加载参数。"""
    import torch
    from transformers import AutoModelForImageTextToText

    load_options = {}
    if nf4:
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig

        # 保留视觉编码器和输出头的 BF16 精度，在一张卡上直接量化。
        load_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        load_options["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        **load_options,
    )
    if nf4:
        quantized = [name for name, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
        if not quantized or any("language_model" not in name.split(".") for name in quantized):
            raise RuntimeError("NF4 量化范围异常，请核对 Qwen3-VL 模块名")
        print(f"NF4 text linear layers: {len(quantized)}")
    return model


def parse_args(argv=None):
    import argparse
    from pathlib import Path as _Path

    parser = argparse.ArgumentParser(description="多模态 LoRA 微调教学脚本（支持 --dry-run 离线数据预检）")
    parser.add_argument("--model-id", default=MODEL_ID, help="基座多模态模型 ID 或本地路径")
    parser.add_argument("--nf4", action="store_true", help="用 bitsandbytes 将 Qwen3-VL 文本线性层载入为 NF4")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="训练轮数，默认 3")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="反向传播时重算部分激活，降低显存占用，增加计算量")
    parser.add_argument("--data-path", type=_Path, default=DATA_PATH, help="训练 JSONL 路径")
    parser.add_argument("--output-dir", type=_Path, default=OUTPUT_DIR, help="输出目录（默认相对脚本所在目录）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="离线预检数据格式与图片读取，不加载模型也不需要 GPU")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有 lora_adapter 目录")
    mode.add_argument("--verify-reload", action="store_true", help="保存后用首条样本检查 adapter 与 processor 重载")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs 必须为正整数")
    return args


def main(argv=None):
    global DATA_PATH, MODEL_ID, OUTPUT_DIR
    args = parse_args(argv)
    MODEL_ID = args.model_id
    DATA_PATH = args.data_path.expanduser().resolve()
    OUTPUT_DIR = args.output_dir.expanduser().resolve()

    raw_samples = load_jsonl(DATA_PATH)
    dataset = SimpleMultimodalDataset(raw_samples)
    if not len(dataset):
        raise ValueError("没有有效训练样本；请先检查 JSONL 与图片路径")
    if args.dry_run:
        print(f"[LoRA dry-run] validated {len(dataset)}/{len(raw_samples)} samples from {DATA_PATH}")
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, TrainingArguments, Trainer, set_seed

    if not args.overwrite and (OUTPUT_DIR / "lora_adapter").exists():
        raise FileExistsError(f"LoRA adapter already exists: {OUTPUT_DIR / 'lora_adapter'}; pass --overwrite or use a fresh --output-dir")

    if not torch.cuda.is_available():
        raise RuntimeError("本训练示例需要 NVIDIA CUDA GPU；请按基础篇 00 配置带 GPU 的独立 conda 环境")
    print(f"PyTorch version: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("请通过 CUDA_VISIBLE_DEVICES 只选择一张原生支持 BF16 的 GPU")
    set_seed(42)  # 在初始化 LoRA 层之前固定随机种子。

    # 1. 加载模型和 processor
    print(f"\nLoading model: {MODEL_ID}")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = load_base_model(MODEL_ID, nf4=args.nf4)

    # 2. 配置 LoRA
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. 用真实 processor 核对第一条样本的监督范围
    probe = collate_fn([dataset[0]], processor)
    print(f"Samples: {len(dataset)}, first sample tokens: {probe['input_ids'].numel()}, "
          f"supervised: {(probe['labels'] != -100).sum().item()}")

    # 4. 非重入检查点允许首层输入不需要梯度，适用于冻结基座的 LoRA。
    if args.gradient_checkpointing:
        model.config.use_cache = False
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        learning_rate=LR,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        fp16=False,
        bf16=True,
        remove_unused_columns=False,
        report_to="none",  # 不连 wandb，简化首次体验
    )

    # 5. 自定义 data collator（简化版）
    def data_collator(batch):
        return collate_fn(batch, processor)

    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    # 7. 开始训练
    print("\n========== 开始训练 ==========")
    result = trainer.train()

    # 8. 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR / "lora_adapter")
    processor.save_pretrained(OUTPUT_DIR / "lora_adapter")
    print(f"\nLoRA adapter saved to: {OUTPUT_DIR / 'lora_adapter'}")
    if args.verify_reload:
        check = verify_adapter(model, processor, dataset[0], OUTPUT_DIR / "lora_adapter")
        print("[LoRA verify]", json.dumps(dict(steps=result.global_step, train_loss=result.training_loss,
                                              **check), allow_nan=False))

    # 9. 显存占用总结
    if torch.cuda.is_available():
        max_mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"Peak GPU memory allocated: {max_mem:.2f} GiB")
        print(f"\n若显存不足，可尝试：")
        print(f"  - 减小 LORA_R（当前 {LORA_R}）→ 8")
        print(f"  - 缩短文本或降低输入图片分辨率（token 上限 {MAX_SEQ_LEN}，不自动截断）")
        if not args.nf4:
            print("  - 使用 --nf4 --gradient-checkpointing 尝试 QLoRA")

    print("\n========== 训练完成 ==========")
    print("下一步建议：")
    print("  1. 用 merge_and_unload() 合并 LoRA 权重，或直接加载 adapter 推理")
    print("  2. 用训练样本检查是否学会拟合；另留未参与训练的图片评估泛化")
    print("  3. 把评测 JSONL（第六章格式）跑一遍，量化收益")


if __name__ == "__main__":
    main()
