"""Offline tests for CLI token validation and unusable model responses."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

PATH = Path(__file__).resolve().parents[1] / 'eval_vlm_dataset.py'
spec = importlib.util.spec_from_file_location('eval_response_runner', PATH)
runner = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {'dotenv': SimpleNamespace(load_dotenv=lambda: None)}):
    spec.loader.exec_module(runner)


class EvalResponseTests(unittest.TestCase):
    def test_dry_run_does_not_overwrite_environment_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.png").write_bytes(b"sample")
            dataset = root / "sample.jsonl"
            dataset.write_text(json.dumps({"image": "sample.png", "question": "q", "reference": "a"}))
            real = root / "eval_results.jsonl"
            real.write_text("keep")
            args = ["eval", "--dataset", str(dataset), "--dry-run", "--overwrite"]
            with patch.dict(os.environ, {"OUTPUT_PATH": str(real)}), patch.object(sys, "argv", args), \
                    patch.object(Path, "cwd", return_value=root), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            self.assertEqual(real.read_text(), "keep")
            self.assertTrue(json.loads((root / "eval_results_dry_run.jsonl").read_text())["dry_run"])

    def test_preview_checks_destination_without_exposing_credentials_or_contacting_server(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.png").write_bytes(b"sample")
            data, output = root / "data.jsonl", root / "results.jsonl"
            data.write_text(json.dumps({"image": "sample.png", "question": "q"}))
            args = ["eval", "--check-config", "--dataset", str(data), "--output", str(output)]
            client = Mock()
            for overrides, expected in [
                ([], "http://127.0.0.1:8000  模型 your-vlm  密钥 未设置"),
                (["--base-url", "http://me:secret@127.0.0.1:29001/private?key=hidden",
                  "--api-key", "fake-token", "--model", "local"], "http://127.0.0.1:29001  模型 local  密钥 已设置"),
            ]:
                with patch.dict(os.environ, {}, clear=True), patch.object(sys, "argv", args + overrides), \
                        patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=client)}), \
                        contextlib.redirect_stdout(io.StringIO()) as log:
                    runner.main()
                self.assertIn(expected, log.getvalue())
                self.assertIn("题数 1", log.getvalue())
                self.assertNotRegex(log.getvalue(), "secret|private|hidden|fake-token")
                client.assert_not_called()
                self.assertFalse(output.exists())
            for invalid in ("", "{}", '{"image": "sample.png"}', '{"image": ".", "question": "q"}'):
                data.write_text(invalid)
                with patch.object(sys, "argv", args), self.assertRaises((ValueError, FileNotFoundError)):
                    runner.main()
            # 空数据集在普通/dry-run 模式下也必须报错
            data.write_text("")
            with patch.object(sys, "argv", ["eval", "--dataset", str(data), "--dry-run", "--output", str(output)]), \
                    self.assertRaises(ValueError):
                runner.main()

    def test_request_summary_and_strict_exit_keep_all_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.png").write_bytes(b"sample")
            data, output = root / "data.jsonl", root / "results.jsonl"
            data.write_text("".join(json.dumps({"id": i, "image": "sample.png", "question": "q",
                                               "reference": "answer"}) + "\n" for i in range(3)))
            args = ["eval", "--dataset", str(data), "--output", str(output), "--overwrite"]
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="wrong"))])
            for failures, strict in ((3, False), (3, True), (1, True), (0, True)):
                client = Mock()
                client.chat.completions.create.side_effect = [RuntimeError("offline")] * failures + [response] * (3 - failures)
                argv = args + (["--fail-on-error"] if strict else [])
                with self.subTest(failures=failures, strict=strict), patch.object(sys, "argv", argv), \
                        patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=Mock(return_value=client))}), \
                        contextlib.redirect_stdout(io.StringIO()) as log:
                    if strict and failures:
                        with self.assertRaises(SystemExit) as raised:
                            runner.main()
                        self.assertEqual(raised.exception.code, 1)
                    else:
                        runner.main()
                    self.assertIn(f"成功 {3 - failures}  失败 {failures}", log.getvalue())
                    self.assertIn("尚未判分", log.getvalue())
                    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual([r["id"] for r in rows], [0, 1, 2])
                    self.assertEqual(sum(r["status"] == "error" for r in rows), failures)

    def test_help_ignores_invalid_environment_default(self):
        with patch.dict(os.environ, {'EVAL_MAX_TOKENS': 'bad'}), patch.object(sys, 'argv', ['eval', '--help']), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                runner.parse_args()
        self.assertEqual(raised.exception.code, 0)

    def test_invalid_token_limits_exit_before_client(self):
        client = Mock()
        for raw in ('0', '-1', 'bad', '1.5'):
            for argv in (['eval'], ['eval', '--max-tokens', raw]):
                with self.subTest(raw=raw, argv=argv), patch.dict(os.environ, {'EVAL_MAX_TOKENS': raw}), patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()), patch.dict(sys.modules, {'openai': SimpleNamespace(OpenAI=client)}):
                    with self.assertRaises(SystemExit) as raised:
                        runner.main()
                    self.assertEqual(raised.exception.code, 2)
        client.assert_not_called()

    def test_explicit_valid_limit_overrides_invalid_default(self):
        with patch.dict(os.environ, {'EVAL_MAX_TOKENS': 'bad'}), patch.object(sys, 'argv', ['eval', '--max-tokens', '7']):
            self.assertEqual(runner.parse_args().max_tokens, 7)

    def test_unusable_answers_become_error_rows(self):
        for answer in (None, '', ' ', [], 2, 'valid answer'):
            for empty_choices in (False, True):
                with self.subTest(answer=answer, empty_choices=empty_choices), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / 'image.png').write_bytes(b'image')
                    dataset = root / 'data.jsonl'
                    dataset.write_text(json.dumps({'image': 'image.png', 'question': 'describe'}) + '\n')
                    output = root / 'results.jsonl'
                    choices = [] if empty_choices else [SimpleNamespace(message=SimpleNamespace(content=answer))]
                    client = Mock()
                    client.chat.completions.create.return_value = SimpleNamespace(choices=choices)
                    with patch.dict(sys.modules, {'openai': SimpleNamespace(OpenAI=Mock(return_value=client))}), patch.object(sys, 'argv', ['eval', '--dataset', str(dataset), '--output', str(output)]), contextlib.redirect_stdout(io.StringIO()):
                        runner.main()
                    row = json.loads(output.read_text())
                    ok = answer == 'valid answer' and not empty_choices
                    self.assertRegex(row['image_sha256'], '^[0-9a-f]{64}$')
                    self.assertEqual(row['status'], 'ok' if ok else 'error')
                    self.assertRegex(row['dataset_sha256'], '^[0-9a-f]{64}$')
                    self.assertNotIn('api_key', row)
                    for field in ('max_tokens', 'temperature'):
                        self.assertEqual(row[field], client.chat.completions.create.call_args.kwargs[field])
                    self.assertEqual(row['prediction'], answer if ok else '')
                    if not ok:
                        self.assertIn('Model returned no', row['error'])


if __name__ == '__main__':
    unittest.main()
