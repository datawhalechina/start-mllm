"""只装标准库也能检查推理参数。安装 PyTorch 后用真实 CPU 前向、反向和存盘做回归。"""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import infer_minillava as infer
import mini_llava as mini

torch = mini.torch


class InferenceInputs(unittest.TestCase):
    def test_class_names_follow_the_checkpoint(self):
        for n, cifar in [(10, True), (4, False)]:
            self.assertEqual(len(infer.resolve_label_names(n, use_cifar=cifar, single_image=False)), n)
            self.assertEqual(len(infer.resolve_label_names(n, use_cifar=False, single_image=True)), n)
            with self.assertRaises(ValueError):
                infer.resolve_label_names(n, use_cifar=not cifar, single_image=False)
        with self.assertRaises(ValueError):
            infer.resolve_label_names(8, use_cifar=False, single_image=True)

    def test_invalid_options_fail_before_loading_weights(self):
        for flags in [["--num-samples", "0"], ["--image", "x", "--cifar10-dir", "y"]]:
            with patch.object(sys, "argv", ["infer", "--ckpt", "unused", *flags]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    infer.main()
                self.assertEqual(caught.exception.code, 2)


@unittest.skipIf(torch is None, "需要 PyTorch")
class MiniLLaVAReplay(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)

    def test_heldout_uses_the_noise_after_all_training_images(self):
        train, test = mini.make_minillava_splits()
        self.assertEqual((len(train), len(test)), (160, 40))
        _, expected = mini.make_synthetic_shape_dataset(n_train=160, n_test=40, seed=42)
        torch.testing.assert_close(test.tensors[0], expected.tensors[0], rtol=0, atol=0)
        _, wrong = mini.make_synthetic_shape_dataset(n_train=16, n_test=40, seed=42)
        self.assertTrue(torch.equal(wrong[3][0], train[19][0]))
        self.assertFalse(torch.equal(test[3][0], train[19][0]))

    def test_batched_expansion_matches_row_spec_and_gradient(self):
        model = mini.MiniLLaVA(image_token_id=-200, vocab_size=20, d_vis=32, d_lm=32).eval()
        x = torch.randn(3, 3, 32, 32)
        ids = torch.tensor([[-200, 2, 3, 4], [2, -200, 3, 4], [2, 3, 4, -200]])
        labels = ids.clone()
        labels[:, 0] = -100
        embeds, targets = model.prepare_multimodal_embeds(x, ids, labels)
        vision = model.connector(model.vision_encoder.forward_features(x))
        reference = []
        for i, (row, y) in enumerate(zip(ids, labels)):
            pos, mask, aligned = mini.expand_multimodal_sequence_spec(row.tolist(), y.tolist(), -200, vision.size(1))
            self.assertEqual(len(mask), embeds.size(1))
            self.assertEqual(targets[i].tolist(), aligned)
            embed = model.llm.embed_tokens
            reference.append(torch.cat([embed(row[:pos]), vision[i], embed(row[pos + 1:])]))
        expected = torch.stack(reference)
        torch.testing.assert_close(embeds, expected)
        parameters = [model.llm.embed_tokens.weight, *model.connector.parameters()]
        weight = torch.randn_like(embeds)
        actual_grad = torch.autograd.grad((embeds * weight).sum(), parameters)
        expected_grad = torch.autograd.grad((expected * weight).sum(), parameters)
        for actual, wanted in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, wanted)
        for broken in (ids.abs(), torch.full_like(ids, -200)):
            with self.assertRaises(ValueError):
                model.prepare_multimodal_embeds(x, broken, labels)

    def test_answer_token_cannot_leak_into_its_prediction(self):
        model = mini.MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=32, d_lm=32).eval()
        x = torch.randn(2, 3, 32, 32)
        ids, labels = mini.build_vqa_batch(x, torch.tensor([0, 1]))
        other = ids.clone()
        other[:, 3] += 2
        with torch.no_grad():
            logits_a, _ = model(x, ids, labels)
            logits_b, _ = model(x, other, labels)
        prediction = 1 + model.vision_encoder.num_patches
        torch.testing.assert_close(logits_a[:, :prediction + 1], logits_b[:, :prediction + 1])
        self.assertFalse(torch.allclose(logits_a[:, prediction + 1], logits_b[:, prediction + 1]))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "需要 Transformers")
    def test_hf_export_checks_the_requested_model_and_preserves_input(self):
        from hf_export_minillava import export_and_verify

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "export"
            with self.assertRaises(FileNotFoundError):
                export_and_verify(root / "missing", out)
            self.assertFalse(out.exists())
            source = mini.MiniLLaVA(vocab_size=20, d_vis=32, d_lm=32).save_pretrained(root / "raw")
            original = (source / "config.json").read_bytes()
            with self.assertRaises(FileExistsError):
                export_and_verify(source, source)
            with self.assertRaises(ValueError):
                export_and_verify(source, out, cifar10_dir="unused")
            self.assertFalse(out.exists())
            diff, preds = export_and_verify(source, out)
            self.assertLess(diff, 1e-6)
            self.assertEqual(len(preds), 4)
            self.assertEqual((source / "config.json").read_bytes(), original)
            with self.assertRaises(FileExistsError):
                export_and_verify(source, out)

    @patch("torch.cuda.is_available", return_value=False)
    def test_short_run_weights_tail_batch_and_replays_all_heldout_images(self, _):
        observed = []
        forward = mini.MiniLLaVA.forward

        def record(model, images, ids, labels):
            result = forward(model, images, ids, labels)
            if model.training:
                observed.append((len(images), result[1].item()))
            return result

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ckpt"
            log = io.StringIO()
            argv = ["train", "--stage1-epochs", "1", "--stage2-epochs", "0", "--save-dir", str(path)]
            with patch.object(sys, "argv", argv), patch.object(mini.MiniLLaVA, "forward", record), redirect_stdout(log):
                mini.main()
            self.assertNotIn("self-test: PASS", log.getvalue())
            self.assertEqual([n for n, _ in observed], [128, 32])
            metric = json.loads((path / "train_metrics.jsonl").read_text(encoding="utf-8"))
            self.assertAlmostEqual(metric["loss"], sum(n * loss for n, loss in observed) / 160, delta=1e-6)
            card = (path / "README.md").read_text(encoding="utf-8")
            self.assertNotIn(str(path), card)
            self.assertNotIn("license: apache-2.0", card)
            infer_log = io.StringIO()
            args = ["infer", "--ckpt", str(path), "--num-samples", "100"]
            with patch.object(sys, "argv", args), redirect_stdout(infer_log):
                self.assertEqual(infer.main(), 0)
            self.assertIn("heldout_samples=40", infer_log.getvalue())
            loss = infer_log.getvalue().split("fixed_samples_loss=")[1].splitlines()[0]
            self.assertIn(f"normal loss={loss} ", log.getvalue())


if __name__ == "__main__":
    unittest.main()
