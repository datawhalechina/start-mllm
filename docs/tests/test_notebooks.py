"""Pure-stdlib validation tests for repository Jupyter notebooks."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"


class NotebookIntegrityTests(unittest.TestCase):
    def test_optional_adapter_matches_chapter4_training_command(self):
        path = DOCS_ROOT / "chapter5/code/first_vlm_quickstart.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "".join(line for c in cells if c["cell_type"] == "code" for line in c["source"])
        chapter, = (DOCS_ROOT / "chapter4").glob("*.md")
        # Notebook 的选做行默认注释，普通语法检查不会运行它。
        model = re.search(r"env_local\['MODEL_ID'\] = '([^']+)'", code)[1]
        directory = re.search(r"ROOT / '([^']+)/lora_adapter'", code)[1]
        self.assertIn(f"--model-id {model} --output-dir {directory}", chapter.read_text(encoding="utf-8"))

    def test_offline_labs(self):
        for name in ("eval_and_metrics_lab", "multimodal_agent_lab",
                     "vlm_demo_lab", "serving_budget_lab", "distributed_repro_lab",
                     "rlvr_grpo_lab", "colpali_maxsim_lab", "fastv_tome_pruning_lab"):
            path, = DOCS_ROOT.rglob(name + ".ipynb")
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            with self.subTest(lab=name):
                subprocess.run([sys.executable, "-S", "-X", "utf8", "-c", code],
                               cwd=path.parent, check=True, timeout=60)

    def test_notebooks_are_valid_nbformat_v4_with_valid_python_syntax(self) -> None:
        notebooks = sorted(DOCS_ROOT.rglob("*.ipynb"))
        self.assertGreaterEqual(
            len(notebooks),
            12,
            f"Expected at least 12 notebooks under docs/, found {len(notebooks)}",
        )

        for nb_path in notebooks:
            with self.subTest(notebook=str(nb_path.relative_to(REPO_ROOT))):
                data = json.loads(nb_path.read_text(encoding="utf-8"))
                self.assertEqual(data.get("nbformat"), 4)
                self.assertIn("cells", data)
                cells = data["cells"]
                self.assertIsInstance(cells, list)
                self.assertGreater(len(cells), 0)

                if data.get("nbformat_minor", 0) >= 5:
                    ids = [cell.get("id", "") for cell in cells]
                    self.assertEqual(len(ids), len(set(ids)), "Repeated notebook cell ID")
                    for cell_id in ids:
                        self.assertRegex(cell_id, r"^[A-Za-z0-9_-]{1,64}$")

                code_cells = [c for c in cells if c.get("cell_type") == "code"]
                self.assertGreater(len(code_cells), 0, "Notebook should contain at least one code cell")

                for idx, cell in enumerate(cells):
                    self.assertIn(cell.get("cell_type"), {"markdown", "code", "raw"})
                    source = cell.get("source", [])
                    text = "".join(source) if isinstance(source, list) else str(source)
                    self.assertTrue(text.strip(), f"Cell {idx} in {nb_path.name} is empty")

                    if cell.get("cell_type") == "code":
                        # Strip IPython line magics / shell escapes before AST parsing.
                        cleaned_lines = [
                            "" if line.lstrip().startswith(("!", "%")) else line
                            for line in text.splitlines()
                        ]
                        cleaned_code = "\n".join(cleaned_lines)
                        try:
                            ast.parse(cleaned_code, filename=f"{nb_path.name}#cell{idx}")
                        except SyntaxError as exc:
                            self.fail(f"Syntax error in {nb_path.name} cell {idx}: {exc}")


if __name__ == "__main__":
    unittest.main()
