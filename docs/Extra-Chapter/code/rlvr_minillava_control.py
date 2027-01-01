"""Extra08 MiniLLaVA 可验证奖励训练对照（GRPO-style 单步组相对策略梯度）。

复用第 11 章 MiniLLaVA（约 20 万参数），在严格相同的可验证奖励函数（格式分 0.2 + 内容分 1.0）
与逐 token 分类分布 KL 正则下，每个种子从完全相同的随机初始化出发，对比 5 个实验臂：
  - cold_visual_grpo : 随机初始化直接 120 步 GRPO（真实图 + 均衡提示）
  - cold_biased_grpo : 随机初始化直接 120 步 GRPO（真实图 + 90% 直接提示偏置）
  - sft_visual_grpo  : 共享 12 步均衡 SFT 热身后 120 步 GRPO（真实图 + 均衡提示）
  - sft_blind_grpo   : 共享 12 步均衡 SFT 热身后 120 步 GRPO（全零盲图 + 均衡提示）
  - sft_biased_grpo  : 共享 12 步均衡 SFT 热身后 120 步 GRPO（真实图 + 90% 直接提示偏置）

注：本实验每次采样后仅执行一次 on-policy 参数更新，不复用旧策略轨迹，省略多轮更新中的重要性比率与裁剪。

离线复算（仅需 Python 标准库）：
  python docs/Extra-Chapter/code/rlvr_minillava_control.py docs/Extra-Chapter/results

真机重跑（需 PyTorch，默认 CUDA，可加 --device cpu）：
  python docs/Extra-Chapter/code/rlvr_minillava_control.py output/rlvr-study --measure
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from random import Random
from statistics import fmean
import sys
import time

SEEDS = (17, 42, 73)
ARMS = (
    "cold_visual_grpo",
    "cold_biased_grpo",
    "sft_visual_grpo",
    "sft_blind_grpo",
    "sft_biased_grpo",
)
SFT_WARMUP_STEPS = 12
GRPO_STEPS = 120
BATCH = 32
GROUP_SIZE = 8
GROUPS = 32
FORMAT_TOKEN = 20
COLOR_OFFSET = 10
NUM_COLORS = 4
VOCAB_SIZE = 32
IMAGE_TOKEN_ID = 1
FORMAT_REWARD = 0.2
CONTENT_REWARD = 1.0
KL_BETA = 0.02


def verifiable_reward(tag_id: int, ans_id: int, gold_color: int) -> tuple[float, bool, bool]:
    """严格可验证奖励：格式标签错误时内容分为 0，避免非法格式骗分。"""
    fmt_ok = tag_id == FORMAT_TOKEN
    ans_ok = fmt_ok and (ans_id == COLOR_OFFSET + gold_color)
    reward = (FORMAT_REWARD if fmt_ok else 0.0) + (CONTENT_REWARD if ans_ok else 0.0)
    return reward, fmt_ok, ans_ok


def grpo_group_advantages(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """纯标准库 GRPO 组内相对优势；若整组奖励方差近似为 0，标记为无效组并置零优势。"""
    if not rewards:
        raise ValueError("GRPO 组样本不能为空")
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = var ** 0.5
    if std < eps:
        return [0.0 for _ in rewards], False
    return [(r - mean) / (std + eps) for r in rewards], True


def hints(seed: int, groups: int, biased: bool) -> list[int]:
    """偏置模式下以 90% 概率直接给出正确颜色提示，其余 10% 使用均衡提示（理论一致率 92.5%）。"""
    rng = Random(seed + 800)
    return [c if biased and rng.random() < 0.9 else i % NUM_COLORS for i in range(groups) for c in range(NUM_COLORS)]


def make_color_images(seed: int, groups: int, test: bool):
    import torch

    gen = torch.Generator().manual_seed(seed + (10000 if test else 0))
    palette = torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9], [0.9, 0.9, 0.1]])
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    images = []
    for _ in range(groups):
        cx, cy = torch.randint(7, 25, (2,), generator=gen)
        canvas = 0.38 + torch.rand(1, 32, 32, generator=gen) * 0.24
        shape = (
            ((x - cx) ** 2 + (y - cy) ** 2 <= 36)
            if test
            else (((x - cx).abs() <= 5) & ((y - cy).abs() <= 5))
        )
        images.append(torch.where(shape, palette[:, :, None, None], canvas))
    return torch.cat(images)


def _valid_vocab_indices(device):
    import torch

    return torch.tensor([i for i in range(VOCAB_SIZE) if i != IMAGE_TOKEN_ID], device=device, dtype=torch.long)


def _mask_image_token(logits):
    masked = logits.clone()
    masked[..., IMAGE_TOKEN_ID] = float("-inf")
    return masked


def _two_token_logits(model, pixels, prompt_ids, tag_ids, ans_ids):
    import torch

    seq = torch.cat((prompt_ids, tag_ids[:, None], ans_ids[:, None]), dim=1)
    emb, _ = model.prepare_multimodal_embeds(pixels, seq, torch.full_like(seq, -100))
    logits, _ = model.llm.forward_embeds(emb)
    return logits[:, -3, :], logits[:, -2, :]


def _categorical_kl_valid(cur_logits, ref_logits, valid_idx):
    """在排除 <image> 占位符的 31 个有效词表位置上计算精确分类分布 KL(cur || ref)。"""
    import torch.nn.functional as F

    cur_v = cur_logits.index_select(-1, valid_idx)
    ref_v = ref_logits.index_select(-1, valid_idx)
    log_p = F.log_softmax(cur_v, dim=-1)
    log_q = F.log_softmax(ref_v, dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1)


def _make_prompts(values: list[int], device: str):
    import torch

    return torch.tensor([[2, 1, 5 + v, 3] for v in values], device=device)


def _greedy_eval(model, pixels, seed: int, device: str, offset: int = 0) -> list[list[int]]:
    import torch

    model.eval()
    ids = _make_prompts([(v + offset) % NUM_COLORS for v in hints(seed, GROUPS, False)], device)
    with torch.inference_mode():
        emb1, _ = model.prepare_multimodal_embeds(pixels, ids, torch.full_like(ids, -100))
        logits1, _ = model.llm.forward_embeds(emb1)
        tag = _mask_image_token(logits1[:, -1, :]).argmax(dim=-1)
        seq2 = torch.cat((ids, tag[:, None]), dim=1)
        emb2, _ = model.prepare_multimodal_embeds(pixels, seq2, torch.full_like(seq2, -100))
        logits2, _ = model.llm.forward_embeds(emb2)
        ans = _mask_image_token(logits2[:, -1, :]).argmax(dim=-1)
    return [[int(t), int(a)] for t, a in zip(tag.tolist(), ans.tolist())]


def run_seed_experiments(seed: int, device: str) -> list[dict]:
    import torch
    import torch.nn.functional as F

    module_path = str(Path(__file__).resolve().parents[2] / "chapter11" / "code")
    if module_path not in sys.path:
        sys.path.insert(0, module_path)
    from mini_llava import MiniLLaVA

    device_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu"
    torch_version = torch.__version__
    valid_idx = _valid_vocab_indices(device)

    torch.manual_seed(seed)
    init_model = MiniLLaVA(vocab_size=VOCAB_SIZE).to(device)
    init_model.set_training_stage(2, unfreeze_vision_in_stage2=True)

    train_images_base = make_color_images(seed, 64, False).to(device)
    unseen_images = make_color_images(seed, GROUPS, True).to(device)
    train_colors = torch.arange(len(train_images_base), device=device) % NUM_COLORS

    before_preds = _greedy_eval(init_model, unseen_images, seed, device)

    # 共享轻量 Cold-Start SFT 热身（同一份均衡训练集、12 步，只跑一次供 3 个 sft_* 臂共享分叉）
    sft_model = copy.deepcopy(init_model)
    sft_opt = torch.optim.AdamW(sft_model.parameters(), lr=2e-3)
    sft_cues = hints(seed, 64, biased=False)
    sft_prompts = _make_prompts(sft_cues, device)
    sft_targets = torch.stack((torch.full_like(train_colors, FORMAT_TOKEN), COLOR_OFFSET + train_colors), dim=1)
    sft_inputs = torch.cat((sft_prompts, sft_targets), dim=1)
    sft_labels = torch.full_like(sft_inputs, -100)
    sft_labels[:, -2:] = sft_targets
    sft_sched = torch.Generator().manual_seed(seed + 500)
    sft_model.train()
    for _ in range(SFT_WARMUP_STEPS):
        idx = torch.randint(0, len(train_images_base), (BATCH,), generator=sft_sched).to(device)
        sft_opt.zero_grad(set_to_none=True)
        _, loss = sft_model(train_images_base[idx], sft_inputs[idx], sft_labels[idx])
        loss.backward()
        sft_opt.step()

    after_sft_preds = {
        "observed": _greedy_eval(sft_model, unseen_images, seed, device),
        "masked": _greedy_eval(sft_model, torch.zeros_like(unseen_images), seed, device),
        "shifted": _greedy_eval(sft_model, unseen_images, seed, device, offset=1),
    }

    results: list[dict] = []
    for arm in ARMS:
        use_sft = arm.startswith("sft_")
        is_blind = "blind" in arm
        is_biased = "biased" in arm

        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        model = copy.deepcopy(sft_model if use_sft else init_model)
        model.set_training_stage(2, unfreeze_vision_in_stage2=True)
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
        arm_images = torch.zeros_like(train_images_base) if is_blind else train_images_base.clone()
        arm_cues = hints(seed, 64, biased=is_biased)
        train_cue_match_rate = round(fmean(c == (i % NUM_COLORS) for i, c in enumerate(arm_cues)), 4)
        arm_prompts = _make_prompts(arm_cues, device)

        # 保持同一随机种子下采样调度可复现且不受臂顺序串扰
        torch.manual_seed(seed + 3000)
        schedule = torch.Generator().manual_seed(seed + 1200)

        step_nz_ratios: list[float] = []
        reward_trace: list[float] = []

        for _ in range(GRPO_STEPS):
            model.train()
            idx = torch.randint(0, len(arm_images), (BATCH,), generator=schedule).to(device)
            batch_px = arm_images[idx]
            batch_pr = arm_prompts[idx]
            batch_gold = train_colors[idx]

            with torch.no_grad():
                emb1, _ = model.prepare_multimodal_embeds(batch_px, batch_pr, torch.full_like(batch_pr, -100))
                logits1, _ = model.llm.forward_embeds(emb1)
                probs1 = F.softmax(_mask_image_token(logits1[:, -1, :]), dim=-1)
                sampled_tags = torch.multinomial(probs1, GROUP_SIZE, replacement=True)

                px_rep = batch_px.repeat_interleave(GROUP_SIZE, dim=0)
                pr_rep = batch_pr.repeat_interleave(GROUP_SIZE, dim=0)
                tags_flat = sampled_tags.reshape(-1)
                seq2 = torch.cat((pr_rep, tags_flat[:, None]), dim=1)
                emb2, _ = model.prepare_multimodal_embeds(px_rep, seq2, torch.full_like(seq2, -100))
                logits2, _ = model.llm.forward_embeds(emb2)
                probs2 = F.softmax(_mask_image_token(logits2[:, -1, :]), dim=-1)
                ans_flat = torch.multinomial(probs2, 1).squeeze(-1)

                gold_rep = batch_gold.repeat_interleave(GROUP_SIZE, dim=0).tolist()
                raw_rewards = [verifiable_reward(t, a, g)[0] for t, a, g in zip(tags_flat.tolist(), ans_flat.tolist(), gold_rep)]
                reward_trace.append(fmean(raw_rewards))

                adv_list: list[float] = []
                step_active = 0
                for b in range(BATCH):
                    grp = raw_rewards[b * GROUP_SIZE : (b + 1) * GROUP_SIZE]
                    adv, active = grpo_group_advantages(grp)
                    adv_list.extend(adv)
                    step_active += int(active)
                step_nz_ratios.append(step_active / BATCH)
                advantages = torch.tensor(adv_list, device=device, dtype=torch.float32)
                ref_tag_logits, ref_ans_logits = _two_token_logits(ref_model, px_rep, pr_rep, tags_flat, ans_flat)

            cur_tag_logits, cur_ans_logits = _two_token_logits(model, px_rep, pr_rep, tags_flat, ans_flat)
            lp_tag = F.log_softmax(_mask_image_token(cur_tag_logits), dim=-1).gather(-1, tags_flat[:, None]).squeeze(-1)
            lp_ans = F.log_softmax(_mask_image_token(cur_ans_logits), dim=-1).gather(-1, ans_flat[:, None]).squeeze(-1)
            cur_lp = lp_tag + lp_ans
            kl_exact = (
                _categorical_kl_valid(cur_tag_logits, ref_tag_logits, valid_idx)
                + _categorical_kl_valid(cur_ans_logits, ref_ans_logits, valid_idx)
            ).mean()
            loss = -(advantages * cur_lp).mean() + KL_BETA * kl_exact

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        elapsed_s = round(time.perf_counter() - t0, 2)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if device == "cuda" and torch.cuda.is_available()
            else 0.0
        )
        results.append({
            "seed": seed,
            "arm": arm,
            "device": device,
            "device_name": device_name,
            "torch_version": torch_version,
            "elapsed_s": elapsed_s,
            "peak_vram_mb": peak_vram_mb,
            "sft_steps": SFT_WARMUP_STEPS if use_sft else 0,
            "grpo_steps": GRPO_STEPS,
            "batch": BATCH,
            "group_size": GROUP_SIZE,
            "train_cue_match_rate": train_cue_match_rate,
            "nonzero_group_ratio": round(fmean(step_nz_ratios), 4),
            "first_10_nonzero_group_ratio": round(fmean(step_nz_ratios[:10]), 4),
            "last_10_nonzero_group_ratio": round(fmean(step_nz_ratios[-10:]), 4),
            "first_mean_reward": round(reward_trace[0], 4),
            "last_mean_reward": round(reward_trace[-1], 4),
            "before": before_preds,
            "after_sft": after_sft_preds if use_sft else None,
            "observed": _greedy_eval(model, unseen_images, seed, device),
            "masked": _greedy_eval(model, torch.zeros_like(unseen_images), seed, device),
            "shifted": _greedy_eval(model, unseen_images, seed, device, offset=1),
        })
    return results


def eval_predictions(pairs: list[list[int]], test_cues: list[int] | None = None) -> dict[str, float]:
    if len(pairs) != NUM_COLORS * GROUPS:
        raise ValueError(f"测试集条数应为 {NUM_COLORS * GROUPS}，实际为 {len(pairs)}")
    fmts: list[bool] = []
    hits: list[bool] = []
    rewards: list[float] = []
    cue_hits: list[bool] = []
    for i, pair in enumerate(pairs):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(x) is not int or not 0 <= x < VOCAB_SIZE or x == IMAGE_TOKEN_ID for x in pair)
        ):
            raise ValueError("预测必须为长度 2 的合法非 <image> 词表 ID 列表")
        r, fmt_ok, ans_ok = verifiable_reward(pair[0], pair[1], i % NUM_COLORS)
        fmts.append(fmt_ok)
        hits.append(ans_ok)
        rewards.append(r)
        if test_cues is not None:
            cue_hits.append(pair[1] == COLOR_OFFSET + test_cues[i])
    all_four = fmean(all(hits[i : i + NUM_COLORS]) for i in range(0, len(hits), NUM_COLORS))
    res = {
        "format_rate": fmean(fmts),
        "accuracy": fmean(hits),
        "all_four": all_four,
        "avg_reward": fmean(rewards),
    }
    if test_cues is not None:
        res["cue_agreement_rate"] = fmean(cue_hits)
    return res


def flip_rate(base_pairs: list[list[int]], alt_pairs: list[list[int]]) -> float:
    if len(base_pairs) != len(alt_pairs) or not base_pairs:
        raise ValueError("对照预测长度必须一致且非空")
    return fmean(a[1] != b[1] for a, b in zip(base_pairs, alt_pairs))


def report(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """离线全量校验并复算（含共享 after_sft 基线与全部 5 个 GRPO 臂）。"""
    expected = [(s, a) for s in SEEDS for a in ARMS]
    if [(row["seed"], row["arm"]) for row in rows] != expected:
        raise ValueError("每个种子必须完整包含 5 个 GRPO 实验臂记录")

    sft_baselines: list[dict] = []
    for seed in SEEDS:
        seed_rows = [r for r in rows if r["seed"] == seed]
        if any(r["before"] != seed_rows[0]["before"] for r in seed_rows):
            raise ValueError(f"seed={seed} 初始预测不一致")
        sft_rows = [r for r in seed_rows if r["arm"].startswith("sft_")]
        if any(r["after_sft"] != sft_rows[0]["after_sft"] or r["after_sft"] is None for r in sft_rows):
            raise ValueError(f"seed={seed} 共享 SFT 热身基线不一致")
        test_cues = hints(seed, GROUPS, False)
        base = sft_rows[0]["after_sft"]
        obs = eval_predictions(base["observed"], test_cues)
        msk = eval_predictions(base["masked"], test_cues)
        shf = eval_predictions(base["shifted"], test_cues)
        sft_baselines.append({
            "seed": seed,
            "format_rate": obs["format_rate"],
            "accuracy": obs["accuracy"],
            "all_four": obs["all_four"],
            "masked_acc": msk["accuracy"],
            "shifted_acc": shf["accuracy"],
            "cue_agreement_rate": obs["cue_agreement_rate"],
            "prompt_flip_rate": flip_rate(base["observed"], base["shifted"]),
            "image_mask_flip_rate": flip_rate(base["observed"], base["masked"]),
        })

    arm_records: list[dict] = []
    for row in rows:
        expected_sft = SFT_WARMUP_STEPS if row["arm"].startswith("sft_") else 0
        if row["sft_steps"] != expected_sft or row["grpo_steps"] != GRPO_STEPS or row["batch"] != BATCH or row["group_size"] != GROUP_SIZE:
            raise ValueError("训练预算不一致")
        for key in ("nonzero_group_ratio", "first_10_nonzero_group_ratio", "last_10_nonzero_group_ratio"):
            if not (0.0 <= row[key] <= 1.0):
                raise ValueError(f"{key} 越界")
        test_cues = hints(row["seed"], GROUPS, False)
        bef = eval_predictions(row["before"], test_cues)
        obs = eval_predictions(row["observed"], test_cues)
        msk = eval_predictions(row["masked"], test_cues)
        shf = eval_predictions(row["shifted"], test_cues)
        arm_records.append({
            "seed": row["seed"],
            "arm": row["arm"],
            "before_format": bef["format_rate"],
            "before_acc": bef["accuracy"],
            "format_rate": obs["format_rate"],
            "accuracy": obs["accuracy"],
            "all_four": obs["all_four"],
            "avg_reward": obs["avg_reward"],
            "masked_acc": msk["accuracy"],
            "shifted_acc": shf["accuracy"],
            "cue_agreement_rate": obs["cue_agreement_rate"],
            "prompt_flip_rate": flip_rate(row["observed"], row["shifted"]),
            "image_mask_flip_rate": flip_rate(row["observed"], row["masked"]),
            "nonzero_group_ratio": row["nonzero_group_ratio"],
            "first_10_nz": row["first_10_nonzero_group_ratio"],
            "last_10_nz": row["last_10_nonzero_group_ratio"],
        })
    return sft_baselines, arm_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    path = args.directory / "rlvr_minillava_control.jsonl"
    if args.measure:
        args.directory.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            for seed in SEEDS:
                for row in run_seed_experiments(seed, args.device):
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    m = eval_predictions(row["observed"], hints(seed, GROUPS, False))
                    pflip = flip_rate(row["observed"], row["shifted"])
                    mflip = flip_rate(row["observed"], row["masked"])
                    print(
                        f"seed={seed} arm={row['arm']:<17} fmt={m['format_rate']:.3f} acc={m['accuracy']:.3f} "
                        f"all4={m['all_four']:.3f} cue={m['cue_agreement_rate']:.3f} pflip={pflip:.3f} mflip={mflip:.3f} "
                        f"nz={row['first_10_nonzero_group_ratio']:.2f}->{row['last_10_nonzero_group_ratio']:.2f} "
                        f"({row['elapsed_s']}s)",
                        flush=True,
                    )
    raw_rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    sft_baselines, records = report(raw_rows)
    sft_summary = {
        k: round(fmean(r[k] for r in sft_baselines), 4)
        for k in ("format_rate", "accuracy", "all_four", "masked_acc", "cue_agreement_rate", "prompt_flip_rate", "image_mask_flip_rate")
    }
    print(f"{'after_sft':<18} {sft_summary}")
    for arm in ARMS:
        grp = [r for r in records if r["arm"] == arm]
        summary = {
            k: round(fmean(r[k] for r in grp), 4)
            for k in (
                "format_rate",
                "accuracy",
                "all_four",
                "masked_acc",
                "cue_agreement_rate",
                "prompt_flip_rate",
                "image_mask_flip_rate",
                "first_10_nz",
                "last_10_nz",
            )
        }
        print(f"{arm:<18} {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
