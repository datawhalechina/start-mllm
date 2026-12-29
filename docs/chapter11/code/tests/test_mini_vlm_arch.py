"""Chapter 11 offline architecture & contract tests.

Pure standard library sequence-expansion tests always run; PyTorch module/gradient/visual
counterfactual tests run automatically when torch is installed.
"""

import ast
import importlib.util
from pathlib import Path
import unittest


CODE_DIR = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


def load_pure_spec_func():
    source = (CODE_DIR / "mini_llava.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "expand_multimodal_sequence_spec"]
    ns = {}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "mini_llava.py", "exec"), ns)
    return ns["expand_multimodal_sequence_spec"]


class MiniVlmSpecTests(unittest.TestCase):
    def test_multimodal_sequence_expansion_and_label_masking(self):
        expand = load_pure_spec_func()
        # [BOS=2, IMG=1, Q=3, A1=10, EOS=4] -> 展开 4 个视觉 token，总长变为 8
        pos, mask, labels = expand([2, 1, 3, 10, 4], [-100, -100, -100, 10, 4], image_token_id=1, num_vision_tokens=4)
        self.assertEqual(pos, 1)
        self.assertEqual(mask, [1] * 8)
        self.assertEqual(labels, [-100, -100, -100, -100, -100, -100, 10, 4])

    def test_rejects_missing_or_duplicate_image_placeholder(self):
        expand = load_pure_spec_func()
        for bad_ids in ([2, 3, 10, 4], [2, 1, 1, 10]):
            with self.assertRaises(ValueError):
                expand(bad_ids, [-100] * 4, image_token_id=1, num_vision_tokens=4)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class MiniVlmTorchTests(unittest.TestCase):
    def test_clip_recall_uses_held_out_labels_in_eval_mode(self):
        import io
        import sys
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import torch
        from torch.utils.data import TensorDataset

        with patch.object(sys, "path", [str(CODE_DIR), *sys.path]):
            import mini_clip

        # 直接把每张“图”作为四类得分。训练集全对，留出集标签打乱且最后一张预测错误。
        train = TensorDataset(torch.eye(4), torch.arange(4))
        test = TensorDataset(torch.eye(4)[[2, 0, 1, 3, 0]], torch.tensor([2, 0, 1, 3, 2]))
        calls = []

        def forward(model, images, prompts):
            calls.append((len(images), model.training, torch.is_grad_enabled()))
            return images * model.logit_scale, None, None

        with (
            patch.object(sys, "argv", ["mini_clip.py", "--epochs", "2"]),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(mini_clip, "make_synthetic_shape_dataset", return_value=(train, test)),
            patch.object(mini_clip.MiniCLIP, "forward", forward),
            redirect_stdout(io.StringIO()) as output,
        ):
            mini_clip.main()
        self.assertEqual(calls, [(4, True, True), (5, False, False)] * 2)
        self.assertEqual(output.getvalue().count("R@1=80.0%"), 2)

    def test_vit_clip_and_llava_contracts(self):
        import sys
        import torch

        sys.path.insert(0, str(CODE_DIR))
        import mini_clip
        import mini_llava
        import mini_vit

        vit = mini_vit.MiniViT(image_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=4, num_classes=4)
        x = torch.randn(2, 3, 32, 32)
        self.assertEqual(vit.forward_features(x).shape, (2, 16, 32))
        self.assertEqual(vit(x).shape, (2, 4))

        clip = mini_clip.MiniCLIP(proj_dim=16)
        logits, _, _ = clip(x, torch.tensor([[1, 2, 9], [3, 4, 9]]))
        self.assertEqual(logits.shape, (2, 2))
        self.assertGreater(mini_clip.compute_clip_loss(logits, "siglip", clip.siglip_bias).item(), 0.0)

        llava = mini_llava.MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=32, d_lm=32)
        llava.set_training_stage(1)
        ids, lbls = mini_llava.build_vqa_batch(x, torch.tensor([0, 1]))
        _, loss = llava(x, ids, lbls)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in llava.llm.parameters()))
        self.assertTrue(any(p.grad is not None for p in llava.connector.parameters()))

        # 验证 save_pretrained / from_pretrained 导出重载前后 logits 数值一致
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = llava.save_pretrained(tmp)
            self.assertTrue((ckpt_dir / "config.json").is_file())
            self.assertTrue((ckpt_dir / "model.pt").is_file())
            reloaded = mini_llava.MiniLLaVA.from_pretrained(ckpt_dir).eval()
            llava.eval()
            with torch.no_grad():
                logits_a, _ = llava(x, ids, lbls)
                logits_b, _ = reloaded(x, ids, lbls)
            self.assertLess(float((logits_a - logits_b).abs().max().item()), 1e-6)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers not installed")
    def test_hf_export_rejects_missing_checkpoint_before_writing(self):
        import sys
        import tempfile
        from unittest.mock import patch

        with patch.object(sys, "path", [str(CODE_DIR), *sys.path]):
            from hf_export_minillava import export_and_verify

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            partial = root / "partial"
            partial.mkdir()
            (partial / "model.pt").touch()
            output = root / "export"
            for ckpt in (root / "typo", partial):
                with self.subTest(ckpt=ckpt.name):
                    with self.assertRaises(FileNotFoundError):
                        export_and_verify(ckpt, output)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
