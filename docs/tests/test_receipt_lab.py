"""用真实 PNG 和第六章命令测试跨章实验，无需服务或模型。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS))
from projects import receipt_lab as lab
from sample_images import render_sample


class ReceiptLabTests(unittest.TestCase):
    def test_tied_scores_need_different_fixes(self):
        calculated = lab.report(dict(zip(lab.CASES, ["58.60", "87.90"] * 3)))
        fixed_box = lab.report(dict(zip(lab.CASES, ["58.60", "87.90"] + ["MISSING"] * 4)))
        for result in (calculated, fixed_box):
            self.assertEqual(result["逐题命中"], 4)
        self.assertEqual(calculated["错题"], ["A3", "B3"])
        self.assertEqual(fixed_box["错题"], ["A2", "B2"])
        self.assertEqual(fixed_box["换金额两题都对"], 1)
        self.assertEqual(calculated["缺行正确拒答"], 0)
        self.assertEqual(fixed_box["平移前后都对"], 0)
        self.assertEqual(lab.report(dict.fromkeys(lab.CASES, "58.60"))["换金额两题都对"], 0)

    def test_real_chapter6_dry_run_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "六张 小票"
            dataset = lab.prepare(root)
            with self.assertRaises(FileExistsError):
                lab.prepare(root)
            self.assertEqual((root / "A1.png").read_bytes(), render_sample("receipt"))
            self.assertEqual(len({p.read_bytes() for p in root.glob("*.png")}), 6)
            out = root / "result.jsonl"
            subprocess.run(
                [sys.executable, str(DOCS / "chapter6/code/eval_vlm_dataset.py"),
                 "--dataset", str(dataset), "--output", str(out), "--dry-run"],
                check=True, cwd=tmp, capture_output=True,
            )
            rows = lab.load_results(out)
            self.assertNotIn("逐题命中", lab.review(rows))
            # 以下为构造的单元测试输入，不是模型结果。
            fixtures = [dict(r, model="fixture", dry_run=False) for r in rows]
            self.assertEqual(lab.review(fixtures[::-1])["逐题命中"], 6)
            failed = [dict(fixtures[0], status="error"), *fixtures[1:]]
            self.assertEqual(lab.review(failed)["逐题命中"], 5)
            self.assertEqual(lab.review(failed)["失败请求"], ["A1"])
            for wrong in [rows[0], fixtures[1], dict(fixtures[0], image_sha256="changed"),
                          dict(fixtures[0], reference="58.6"), dict(fixtures[0], model="other")]:
                with self.assertRaises(ValueError):
                    lab.review([wrong, *fixtures[1:]])
            with self.assertRaises(ValueError):
                lab.review(fixtures[:-1])
            cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([c["id"] for c in cases], list(lab.CASES))


if __name__ == "__main__":
    unittest.main()
