import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from transformers import AutoModelForImageTextToText, AutoProcessor

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_paths import resolve_image_path
from learner_runtime import positive_env_int

load_dotenv()


MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "").strip()
IMAGE_PATH = os.getenv("IMAGE_PATH", "").strip()
QUESTION = os.getenv("QUESTION", "请详细描述这张图，并指出最重要的视觉元素。")


_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _is_hub_repo_id(spec: str) -> bool:
    """区分标准远程 Hugging Face 仓库 ID（org/repo）与本地目录路径。"""
    if "\\" in spec or ":" in spec or spec.startswith((".", "/", "~")):
        return False
    if Path(spec).exists():
        return False
    return bool(_HUB_REPO_RE.fullmatch(spec))


def _local_arch_signature(directory: Path) -> tuple | None:
    """读取本地模型目录 config.json 的核心结构签名，用于区分不同规模/架构的本地权重。"""
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = cfg.get("model_type")
    hidden = text_cfg.get("hidden_size")
    layers = text_cfg.get("num_hidden_layers")
    if model_type is None or hidden is None or layers is None:
        return None
    return (model_type, hidden, layers)


def adapter_revision(model_id: str, directory: Path, revision: str | None) -> str | None:
    """读取 PEFT 记录的训练基座，在下载模型前拦截明确错配，允许本地同模型迁移并给提示。"""
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("adapter_config.json 应为 JSON 对象")
    base = config.get("base_model_name_or_path")
    if not isinstance(base, str) or not base.strip():
        raise ValueError("adapter_config.json 缺少 base_model_name_or_path，请核对训练基座")
    base_dir, model_dir = Path(base), Path(model_id)
    same_path = model_id == base or (
        base_dir.is_dir() and model_dir.is_dir() and base_dir.resolve() == model_dir.resolve()
    )
    if not same_path:
        if _is_hub_repo_id(base) and _is_hub_repo_id(model_id):
            raise ValueError(f"适配器训练基座为 {base}，当前 MODEL_ID={model_id}。请使用训练时的基座或换用匹配的 ADAPTER_PATH")
        sig_base = _local_arch_signature(base_dir) if base_dir.is_dir() else None
        sig_model = _local_arch_signature(model_dir) if model_dir.is_dir() else None
        if sig_base is not None and sig_model is not None:
            if sig_base != sig_model:
                raise ValueError(
                    f"适配器训练基座 {base}（结构 {sig_base}）与当前 MODEL_ID={model_id}（结构 {sig_model}）不匹配。"
                )
            print(f"提示：适配器记录本地路径为 {base}，当前 MODEL_ID={model_id}（结构配置一致，请确认权重相同）。", file=sys.stderr)
        else:
            base_name = Path(base.rstrip("/\\")).name
            model_name = Path(model_id.rstrip("/\\")).name
            if base_name != model_name:
                raise ValueError(f"适配器训练基座为 {base}，当前 MODEL_ID={model_id}。请使用训练时的基座或换用匹配的 ADAPTER_PATH")
            print(f"提示：适配器记录基座为 {base}，当前 MODEL_ID={model_id}（模型目录名一致，请确认权重相同）。", file=sys.stderr)
    trained = config.get("revision")
    if trained is not None and not isinstance(trained, str):
        raise ValueError("adapter_config.json 的 revision 应为版本字符串或 null")
    if trained and revision and trained != revision:
        raise ValueError(f"适配器训练版本为 {trained}，当前 MODEL_REVISION={revision}")
    return trained or revision


def main() -> int:
    try:
        max_new_tokens = positive_env_int("MAX_NEW_TOKENS", 256)
    except ValueError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1
    adapter_path = os.getenv("ADAPTER_PATH", ADAPTER_PATH).strip()
    if adapter_path and not Path(adapter_path).is_dir():
        print(f"配置错误：ADAPTER_PATH 目录不存在：{adapter_path}", file=sys.stderr)
        return 1
    revision = os.getenv("MODEL_REVISION", "").strip() or None
    if adapter_path:
        try:
            revision = adapter_revision(MODEL_ID, Path(adapter_path), revision)
        except (OSError, ValueError) as exc:
            print(f"无法核对 LoRA 基座：{exc}", file=sys.stderr)
            return 1
    image_path = str(resolve_image_path(IMAGE_PATH or None, script_file=__file__))
    profile = os.getenv("SHOW_RUNTIME") == "1"
    if profile and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    import importlib.util

    if torch.cuda.is_available():
        bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)
        load_kwargs = {"dtype": torch.bfloat16 if bf16_ok else torch.float16}
    else:
        load_kwargs = {"dtype": "auto"}
    if importlib.util.find_spec("accelerate") is not None:
        load_kwargs["device_map"] = "auto"
    version = {"revision": revision} if revision else {}
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **load_kwargs, **version)
    if "device_map" not in load_kwargs:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    processor = AutoProcessor.from_pretrained(MODEL_ID, **version)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": QUESTION},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    if profile and torch.cuda.is_available():
        torch.cuda.synchronize()
    ready = time.perf_counter()
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if profile and torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()
    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    print(output_text[0])
    if profile:
        placements = getattr(model, "hf_device_map", None) or {"": model.device}
        stats = {
            "model": Path(MODEL_ID).name,
            "adapter": bool(adapter_path),
            "devices": sorted({str(value) for value in placements.values()}),
            "dtype": str(model.dtype),
            "input_tokens": inputs.input_ids.shape[-1],
            "generated_tokens": len(generated_ids_trimmed[0]),
            "prepare_s": round(ready - start, 3),
            "generate_s": round(end - ready, 3),
        }
        if torch.cuda.is_available():
            stats["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        print(json.dumps(stats, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

