"""Offline tests for Chapter 12 reproducibility auditor and DeepSpeed config (standard library only)."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest


CODE_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("repro_config_auditor", CODE_DIR / "repro_config_auditor.py")
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)


class ReproAuditorTests(unittest.TestCase):
    def test_main_passes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            auditor.main()

    def test_static_memory_budget_is_optional_and_per_rank(self):
        cfg = dict(per_device_bs=8, grad_accum=4, world_size=4, vision_feature_layer=-2,
                   connector_type="mlp2x_gelu", num_params_billions=7, zero_stage=2)
        self.assertEqual(auditor.audit_llava15_repro(cfg), [])
        warnings = auditor.audit_llava15_repro(dict(cfg, available_gib=24))
        self.assertIn("35.86 GiB", warnings[0])
        self.assertEqual(auditor.audit_llava15_repro(dict(cfg, available_gib=36)), [])
        for invalid in (float("nan"), -1, True):
            with self.assertRaises(ValueError):
                auditor.audit_llava15_repro(dict(cfg, available_gib=invalid))

    def test_sample_deepspeed_config_is_valid_json(self):
        cfg = json.loads((CODE_DIR / "deepspeed_zero2_sample.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["zero_optimization"]["stage"], 2)
        self.assertTrue(cfg["bf16"]["enabled"])

    def test_ddp_minillava_plan_math(self):
        ddp_spec = importlib.util.spec_from_file_location("ddp_minillava_train", CODE_DIR / "ddp_minillava_train.py")
        ddp_mod = importlib.util.module_from_spec(ddp_spec)
        ddp_spec.loader.exec_module(ddp_mod)
        plan = ddp_mod.build_ddp_plan(world_size=4, batch_size=8, grad_accum=2)
        self.assertEqual(plan["global_batch_size"], 64)
        self.assertTrue(plan["distributed"])

        # 覆盖奇数批次数（如 5 批分给 2 个 rank），各 rank 步数必须严格相等防止 AllReduce 死锁
        odd_batches = [[0], [1], [2], [3], [4]]
        r0 = ddp_mod.shard_batches_for_rank(odd_batches, rank=0, world_size=2)
        r1 = ddp_mod.shard_batches_for_rank(odd_batches, rank=1, world_size=2)
        self.assertEqual(len(r0), len(r1))
        self.assertEqual(len(r0), 2)
        self.assertEqual(r0, [[0], [2]])
        with self.assertRaises(ValueError):
            ddp_mod.shard_batches_for_rank([[0]], 0, 2)
        self.assertEqual(r1, [[1], [3]])


if __name__ == "__main__":
    unittest.main()
