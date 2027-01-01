"""Extra08 MiniLLaVA RLVR / GRPO 迷你对照实验的纯标准库离线回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXTRA_CODE = ROOT / "docs" / "Extra-Chapter" / "code"
EXTRA_RESULTS = ROOT / "docs" / "Extra-Chapter" / "results"
if str(EXTRA_CODE) not in sys.path:
    sys.path.insert(0, str(EXTRA_CODE))

import rlvr_minillava_control as rlvr


class Extra08RLVRControlTests(unittest.TestCase):
    def test_verifiable_reward_strict_format_gating(self) -> None:
        self.assertEqual(rlvr.verifiable_reward(rlvr.FORMAT_TOKEN, 10, 0), (1.2, True, True))
        self.assertEqual(rlvr.verifiable_reward(rlvr.FORMAT_TOKEN, 11, 0), (0.2, True, False))
        # 格式标签不对时，即使颜色 token 碰巧对也必须是 0 分
        self.assertEqual(rlvr.verifiable_reward(19, 10, 0), (0.0, False, False))

    def test_grpo_zero_variance_group_filter(self) -> None:
        adv_zero, active_zero = rlvr.grpo_group_advantages([1.2, 1.2, 1.2, 1.2])
        self.assertFalse(active_zero)
        self.assertEqual(adv_zero, [0.0, 0.0, 0.0, 0.0])

        adv, active = rlvr.grpo_group_advantages([1.2, 0.2, 0.2, 0.2])
        self.assertTrue(active)
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[1], 0.0)
        self.assertAlmostEqual(sum(adv), 0.0, places=5)

    def test_zero_advantage_does_not_cancel_kl(self):
        try:
            import torch
        except ImportError:
            self.skipTest("需要 PyTorch")
        adv, _ = rlvr.grpo_group_advantages([1.0] * 4)
        current = torch.tensor([[1., 0.]], requires_grad=True)
        kl = rlvr._categorical_kl_valid(current, torch.zeros_like(current), torch.arange(2))
        loss = -torch.tensor(adv).mean() * current.log_softmax(-1)[0, 0] + rlvr.KL_BETA * kl.mean()
        loss.backward()
        self.assertAlmostEqual(current.grad[0, 0].item(), 0.00393224, places=6)

    def test_archived_jsonl_replays_cleanly_and_separates_mechanisms(self) -> None:
        path = EXTRA_RESULTS / "rlvr_minillava_control.jsonl"
        self.assertTrue(path.is_file(), f"缺少归档文件: {path}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        sft_baselines, records = rlvr.report(rows)
        self.assertEqual(len(sft_baselines), len(rlvr.SEEDS))
        self.assertEqual(len(records), len(rlvr.SEEDS) * len(rlvr.ARMS))

        by_arm = {arm: [r for r in records if r["arm"] == arm] for arm in rlvr.ARMS}
        # 所有实验臂都学会了格式标记
        for arm, grp in by_arm.items():
            self.assertEqual(fmean(r["format_rate"] for r in grp), 1.0, arm)
            self.assertEqual(fmean(r["before_format"] for r in grp), 0.0, arm)

        # 偏置提示组表现出明显的提示一致率与提示翻转率，而视觉组不随提示翻转
        self.assertGreater(fmean(r["cue_agreement_rate"] for r in by_arm["cold_biased_grpo"]), 0.7)
        self.assertGreater(fmean(r["prompt_flip_rate"] for r in by_arm["cold_biased_grpo"]), 0.7)
        self.assertEqual(fmean(r["cue_agreement_rate"] for r in by_arm["sft_biased_grpo"]), 1.0)
        self.assertEqual(fmean(r["prompt_flip_rate"] for r in by_arm["sft_biased_grpo"]), 1.0)
        self.assertEqual(fmean(r["prompt_flip_rate"] for r in by_arm["sft_visual_grpo"]), 0.0)

        # SFT 热身后真实视觉组显著高于同热身盲图组且产生图像遮蔽翻转
        vis_acc = fmean(r["accuracy"] for r in by_arm["sft_visual_grpo"])
        blind_acc = fmean(r["accuracy"] for r in by_arm["sft_blind_grpo"])
        self.assertGreater(vis_acc, blind_acc)
        self.assertGreater(fmean(r["image_mask_flip_rate"] for r in by_arm["sft_visual_grpo"]), 0.0)
        self.assertEqual(fmean(r["image_mask_flip_rate"] for r in by_arm["sft_blind_grpo"]), 0.0)

        # 确认归档记录了真实硬件与训练前后有效组统计
        for row in rows:
            self.assertTrue(row["device_name"])
            self.assertTrue(row["torch_version"])
            self.assertGreater(row["elapsed_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
