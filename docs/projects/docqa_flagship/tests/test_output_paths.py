"""DocQA 评测和压测应在调用模型前拒绝覆盖输入文件。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

_PROJ = Path(__file__).resolve().parents[1]
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

import benchmark_vllm_load as load_mod
import run_docqa_benchmark as bench_mod


class OutputPathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.page = self.root / "pages" / "second.png"
        self.page.parent.mkdir()
        self.page.write_bytes(b"page content")
        (self.page.parent / "first.png").write_bytes(b"first page")
        self.dataset = self.root / "input.jsonl"
        self.dataset.write_text(json.dumps({
            "id": "case", "category": "cross_page", "evidence_page": 2,
            "question": "ID?", "match_mode": "substring", "reference": "A-1",
            "pages": ["pages/first.png", "pages/second.png"],
        }) + "\n", encoding="utf-8")

    def test_dataset_and_later_page_are_protected_before_model_setup(self):
        for target in (self.page, self.dataset):
            with self.subTest(target=target), patch.object(bench_mod, "_build_transformers_caller") as build:
                build.return_value = Mock(return_value="A-1"), None
                before = target.read_bytes()
                with self.assertRaisesRegex(ValueError, "output"):
                    bench_mod.run_benchmark(self.dataset, "full_page", target, backend="transformers")
                build.assert_not_called()
                self.assertEqual(target.read_bytes(), before)

    def test_load_log_cannot_replace_image_before_warmup(self):
        before = self.page.read_bytes()
        with patch("urllib.request.urlopen") as send:
            reply = b'{"choices":[{"message":{"content":"A-1"}}]}'
            send.return_value.__enter__.return_value.read.return_value = reply
            for overwrite in (False, True):
                with self.subTest(overwrite=overwrite), self.assertRaisesRegex(ValueError, "output"):
                    load_mod.run_load_test(
                        self.page, "ID?", output_path=self.page,
                        warmup_requests=1, num_requests=1, overwrite=overwrite,
                    )
            send.assert_not_called()
        self.assertEqual(self.page.read_bytes(), before)

    def test_hard_link_aliases_including_derived_summary(self):
        log = self.root / "load.jsonl"
        summary = log.with_suffix(".summary.json")
        try:
            os.link(self.page, summary)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        before = self.page.read_bytes()
        with self.assertRaisesRegex(ValueError, "output"):
            bench_mod.run_benchmark(self.dataset, "full_page", summary, dry_run=True)
        with self.assertRaisesRegex(ValueError, "output"):
            load_mod.run_load_test(self.page, "ID?", output_path=log, mock=True, overwrite=True)
        self.assertFalse(log.exists())
        self.assertEqual(self.page.read_bytes(), before)

    def test_log_and_summary_must_be_distinct(self):
        log = self.root / "load.jsonl"
        log.write_bytes(b"original")
        try:
            os.link(log, log.with_suffix(".summary.json"))
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "output"):
            load_mod.run_load_test(None, "ID?", output_path=log, mock=True, overwrite=True)
        self.assertEqual(log.read_bytes(), b"original")

    def test_distinct_paths_can_create_a_new_directory(self):
        log = self.root / "new" / "results.jsonl"
        summary = load_mod.run_load_test(self.page, "ID?", output_path=log, num_requests=1, mock=True)
        self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["status"], "ok")
        self.assertEqual(json.loads(log.with_suffix(".summary.json").read_text(encoding="utf-8")), summary)
