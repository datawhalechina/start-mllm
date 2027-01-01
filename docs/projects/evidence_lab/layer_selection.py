"""在 Qwen3.5 第一层全注意力之后选取或合并视觉位置，检查各层的真实 KV 长度。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median

from decode_pruned import decode
from page_lab import load_corpus, read_image
from prune import keep_indices
from read_pages import load_reader, messages
from score import correct

POLICIES = ("full", "random", "odd", "attention", "merge")
CUT = 4
DENSE = tuple(range(3, 24, 4))


def image_span(ids, image_id):
    indices = [i for i, value in enumerate(ids) if value == image_id]
    if (not indices or len(indices) % 2 or indices[-1] - indices[0] + 1 != len(indices)
            or indices[-1] == len(ids) - 1):
        raise ValueError("本对照要求单张图片、偶数视觉位置以及图后的问题")
    return indices[0], indices[-1] + 1


def rank_keys(attn, kwargs, span, method):
    """只对提示词最后一个位置重建一行注意力。合并使用旋转前的头均值键。"""
    import torch
    from torch.nn.functional import normalize
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

    x = kwargs["hidden_states"]
    a, b = span
    dim = attn.head_dim
    k = attn.k_norm(attn.k_proj(x).view(1, x.shape[1], -1, dim)).transpose(1, 2)
    if method == "merge":
        keys = normalize(k[0, :, a:b].float().mean(0), dim=-1)
        # 偶数位置作为源，允许多个源选择同一奇数位置作为目的地。
        return (keys[::2] @ keys[1::2].T).argmax(-1)
    q = attn.q_proj(x).view(1, x.shape[1], -1, 2 * dim)[..., :dim]
    q = attn.q_norm(q).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
    k = repeat_kv(k, attn.num_key_value_groups)
    scores = (q[:, :, -1:].float() @ k.float().transpose(-2, -1)) * attn.scaling
    return scores.softmax(-1)[0, :, 0, a:b].mean(0)


def reduce_visual(states, ids, image_id, method, metric):
    import torch

    a, b = image_span(ids, image_id)
    if method == "attention":
        chosen = metric.argsort(descending=True, stable=True)[:(b-a)//2].sort().values
        indices = list(range(a)) + (a + chosen).tolist() + list(range(b, len(ids)))
    else:
        indices = keep_indices(ids, image_id, "odd" if method == "merge" else method)
    keep = torch.tensor(indices, device=states.device)
    result = states.index_select(1, keep)
    if method == "merge":
        src = states[0, a:b:2].float()
        dst = states[0, a+1:b:2].float()
        # 所有初始位置权重为 1。碰撞时连同原目的向量一起平均。
        merged = dst.scatter_reduce(0, metric[:, None].expand_as(src), src, "mean", include_self=True)
        result[0, a:a+len(dst)] = merged.to(states.dtype)
    return result, keep


def run(model, processor, request, method):
    layers = model.model.language_model.layers
    dense = tuple(i for i, layer in enumerate(layers) if layer.layer_type == "full_attention")
    if dense != DENSE or model.config.text_config._attn_implementation != "sdpa":
        raise ValueError("需要指定的混合注意力布局以及 SDPA")
    image_id = model.config.image_token_id
    state = {}

    def prompt(module, args, kwargs):
        if kwargs["input_ids"].shape[1] > 1:
            state["ids"] = kwargs["input_ids"][0].tolist()

    def score(module, args, kwargs):
        if kwargs["hidden_states"].shape[1] > 1:
            state["metric"] = rank_keys(module, kwargs, image_span(state["ids"], image_id), method)

    def compress(module, args, output):
        if output.shape[1] > 1:
            output, state["keep"] = reduce_visual(output, state["ids"], image_id, method, state.get("metric"))
        return output

    def align(module, args, kwargs):
        # 单条无填充，SDPA 在预填充时隐式施加因果约束，逐 token 解码可见全部历史。
        if kwargs["attention_mask"] is not None:
            raise ValueError("显式掩码需重新对齐")
        if args[0].shape[1] > 1:
            idx = state["keep"]
            kwargs["position_embeddings"] = tuple(t.index_select(1, idx) for t in kwargs["position_embeddings"])
            if kwargs["position_ids"] is not None:
                kwargs["position_ids"] = kwargs["position_ids"].index_select(-1, idx)
        return args, kwargs

    def lengths(module, args, output):
        state["kv"] = [output.past_key_values.get_seq_length(i) for i in dense]
        if "first" not in state:
            state["first"] = state["kv"]

    with ExitStack() as hooks:
        hooks.callback(model.register_forward_pre_hook(prompt, with_kwargs=True).remove)
        if method in ("attention", "merge"):
            hooks.callback(layers[CUT-1].self_attn.register_forward_pre_hook(score, with_kwargs=True).remove)
        hooks.callback(layers[CUT-1].register_forward_hook(compress).remove)
        for layer in layers[CUT:]:
            hooks.callback(layer.register_forward_pre_hook(align, with_kwargs=True).remove)
        hooks.callback(model.register_forward_hook(lengths).remove)
        result = decode(model, processor, request, "full")
    return dict(**result, layer_prefix=state["first"], layer_final=state["kv"])


def measure(root, weights):
    import torch

    pages, cases = load_corpus(root)
    model, processor = load_reader(weights)
    single = [q for q in cases if len(q["gold"]) == 1]
    with (root / "layers.jsonl").open("x", encoding="utf-8") as out, torch.inference_mode():
        for i, q in enumerate(single):
            page = q["gold"][0]
            request = messages(q["question"], [(page, read_image(root, pages, page, full=True), None)])
            if i == 0:
                for method in POLICIES:
                    run(model, processor, request, method)
            shift = i % len(POLICIES)
            order = POLICIES[shift:] + POLICIES[:shift]
            values = {k: run(model, processor, request, k) for k in order}
            print(json.dumps(dict(id=q["id"], outputs=values), ensure_ascii=False, allow_nan=False),
                  file=out, flush=True)
            print(q["id"], {k: v["text"].strip() for k, v in values.items()}, flush=True)


def report(root):
    _, cases = load_corpus(root)
    single = [q for q in cases if len(q["gold"]) == 1]
    rows = [json.loads(line) for line in (root / "layers.jsonl").read_text("utf-8").splitlines()]
    tiles = {v["id"]: v["outputs"]["full"] for v in
             map(json.loads, (root / "tiles.jsonl").read_text("utf-8").splitlines())}
    if [r["id"] for r in rows] != [q["id"] for q in single]:
        raise ValueError("缺题或题序错误")
    for row in rows:
        base = tiles[row["id"]]
        if set(row["outputs"]) != set(POLICIES):
            raise ValueError("策略不齐全")
        if any(row["outputs"]["full"][k] != base[k] for k in ("text", "finished")):
            raise ValueError("未删位置时与原生生成不一致")
        for name, record in row["outputs"].items():
            n = base["prompt_tokens"]
            removed = 0 if name == "full" else base["image_tokens"] // 2
            expected = [n] + [n - removed] * (len(DENSE) - 1)
            if (record["layer_prefix"] != expected or not 1 <= record["generated"] <= 24
                    or record["layer_final"] != [v + record["generated"] - 1 for v in expected]
                    or not 0 < record["first_ms"] <= record["total_ms"] < float("inf")):
                raise ValueError("逐层缓存或计时有误")
    for method in POLICIES:
        outputs = [r["outputs"][method] for r in rows]
        yield dict(method=method, hits=sum(correct(q, v) for q, v in zip(single, outputs)),
                   first_ms=round(median(o["first_ms"] for o in outputs), 1),
                   total_ms=round(median(o["total_ms"] for o in outputs), 1),
                   peak_mib=max(o["peak_mib"] for o in outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--weights")
    args = parser.parse_args()
    if args.measure:
        measure(args.directory, args.weights)
    for row in report(args.directory):
        print(row)


if __name__ == "__main__":
    main()
