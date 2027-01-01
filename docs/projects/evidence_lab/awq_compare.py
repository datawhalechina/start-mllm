"""固定 vLLM 的 KV 预算，分进程比较官方原版和 AWQ。命令不会启动网络服务。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

from page_lab import load_corpus, read_image
from public_forms import question_for, tasks
from read_pages import messages as page_messages
from score import correct

REVISIONS = {"fp16": "66285546d2b821cf421d4f5eb2576359d3770cd3",
             "awq": "e7b623934290c5a4da0ee3c6e1e57bfb6b5abbf2"}
KV_MIB = 512
SHARDS = {
    "fp16": {
        "model-00001-of-00002.safetensors": "41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8",
        "model-00002-of-00002.safetensors": "365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4",
    },
    "awq": {"model.safetensors": "72014d68fe47d4974e21fcab0cabef2e90de711f9fb1a179c5fa1400e71672d7"},
}


def check_weights(variant, weights):
    if {f.name for f in weights.glob("*.safetensors")} != set(SHARDS[variant]):
        raise ValueError("权重分片与版本不符")
    for name, digest in SHARDS[variant].items():
        h = hashlib.sha256()
        with (weights / name).open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"权重校验失败 {name}")


def used_mib():
    data = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True
    )
    return sum(int(mem) for pid, mem in (line.split(",") for line in data.splitlines())
               if int(pid) == os.getpid())


def cases_for(root, synthetic):
    if synthetic:
        pages, cases = load_corpus(root)
        return pages, [(q["gold"][0], q["id"], q) for q in cases if len(q["gold"]) == 1]
    return {}, [(f, k, dict(match_mode="substring", reference=ref)) for f, k, ref in tasks()]


def filename(name, synthetic):
    return f"{name}-pages.json" if synthetic else f"{name}.json"


def measure(root, variant, weights, synthetic):
    check_weights(variant, weights)
    # 在本进程中运行引擎，避免把同卡其他任务的显存计入对照。
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import vllm
    from PIL import Image
    from transformers import AutoProcessor
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    config = json.loads((weights / "config.json").read_text("utf-8"))
    quant = config.get("quantization_config")
    if variant == "awq":
        if (quant is None or quant.get("quant_method") != "awq" or quant.get("bits") != 4
                or quant.get("group_size") != 128 or "visual" not in quant.get("modules_to_not_convert", [])):
            raise ValueError("需要官方 4 位 AWQ 版本，视觉塔保留原精度")
    elif quant:
        raise ValueError("基线不应含量化配置")
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    before = used_mib()
    engine = vllm.LLM(
        model=str(weights), dtype="float16", enforce_eager=True, max_model_len=6144,
        max_num_seqs=1, max_num_batched_tokens=6144, enable_chunked_prefill=True,
        gpu_memory_utilization=0.72,
        enable_prefix_caching=False, mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 1, "video": 0}, seed=0,
        kv_cache_memory_bytes=KV_MIB * 2**20, async_scheduling=False, swap_space=0,
    )
    params = vllm.SamplingParams(temperature=0, max_tokens=24)

    pages, cases = cases_for(root, synthetic)

    def ask(form, field, case):
        if synthetic:
            image = read_image(root, pages, form, full=True)
            digest = pages[form]["full_sha256"]
            messages = page_messages(case["question"], [(form, image, None)])
        else:
            path = root / "forms" / f"{form}-page.png"
            with Image.open(path) as im:
                image = im.convert("RGB")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            content = [{"type": "image"}, {"type": "text", "text": question_for(field)}]
            messages = [{"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        request = {"prompt": prompt, "multi_modal_data": {"image": image}}
        start = time.perf_counter()
        result = engine.generate([request], params, use_tqdm=False)[0]
        elapsed = time.perf_counter() - start
        response = result.outputs[0]
        print(variant, form, field, round(elapsed, 3), response.finish_reason, flush=True)
        return dict(form=form, field=field, image_sha=digest,
                    prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(), prompt_tokens=len(result.prompt_token_ids),
                    text=response.text, finished=response.finish_reason == "stop",
                    generated_tokens=len(response.token_ids), elapsed_ms=round(elapsed * 1000, 3))

    ask(*cases[0])
    warm = used_mib()
    if warm <= before:
        raise RuntimeError("无法读取当前推理进程的显存增量")
    rows = [ask(*entry) for entry in cases]
    data = dict(variant=variant, revision=REVISIONS[variant], version=vllm.__version__, kv_mib=KV_MIB,
                before_mib=before, warm_mib=warm, after_mib=used_mib(),
                weight_bytes=sum(f.stat().st_size for f in weights.glob("*.safetensors")),
                quantization=quant, rows=rows)
    print(variant, "warm delta", warm-before, "MiB", len(rows), "requests")
    del engine
    cleanup_dist_env_and_memory()
    return data


def report(root, synthetic=False):
    pages, cases = cases_for(root, synthetic)
    baseline = None
    version = None
    for name, revision in REVISIONS.items():
        data = json.loads((root / filename(name, synthetic)).read_text("utf-8"))
        rows = data["rows"]
        if version and version != data["version"]:
            raise ValueError("vLLM 版本不一致")
        version = data["version"]
        if data["warm_mib"] <= data["before_mib"] or any(
            not (0 < r["elapsed_ms"] < float("inf") and 1 <= r["generated_tokens"] <= 24
                 and 0 < r["prompt_tokens"] <= 6144 - 24) for r in rows
        ):
            raise ValueError("显存、时间或 token 数异常")
        if (data["variant"] != name or data["revision"] != revision or data["kv_mib"] != KV_MIB
                or [(r["form"], r["field"]) for r in rows] != [(f, k) for f, k, _ in cases]):
            raise ValueError("模型、预算或样本不匹配")
        if synthetic and any(r["image_sha"] != pages[r["form"]]["full_sha256"] for r in rows):
            raise ValueError("合成页图与页库不符")
        signature = [(r["image_sha"], r["prompt_sha"], r["prompt_tokens"]) for r in rows]
        if baseline is not None and baseline != signature:
            raise ValueError("两组输入不一致")
        baseline = signature
        hits = [(f, k) for r, (f, k, case) in zip(rows, cases) if correct(case, r)]
        yield dict(model=name, weight_gib=round(data["weight_bytes"] / 2**30, 3),
                   warm_delta_mib=data["warm_mib"]-data["before_mib"],
                   p50_ms=round(median(r["elapsed_ms"] for r in rows), 1),
                   tokens=sum(r["generated_tokens"] for r in rows),
                   correct=len(hits), missed=[(f, k) for f, k, _ in cases if (f, k) not in hits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--variant", choices=REVISIONS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="改用合成文档的 16 道单页原图题")
    args = parser.parse_args()
    if args.variant:
        if args.weights is None:
            parser.error("请提供对应的本地模型目录")
        target = args.directory / filename(args.variant, args.synthetic)
        if target.exists():
            parser.error("本组已有结果")
        data = measure(args.directory, args.variant, args.weights, args.synthetic)
        with target.open("x", encoding="utf-8") as out:
            print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), file=out)
    else:
        for row in report(args.directory, args.synthetic):
            print(row)


if __name__ == "__main__":
    main()
