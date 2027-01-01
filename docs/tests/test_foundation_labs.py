"""Offline verification for foundation math & mechanism lab scripts (standard library only)."""

import contextlib
import importlib.util
import io
from pathlib import Path
import unittest


CODE_DIR = Path(__file__).resolve().parents[1] / "foundation" / "code"


def load_module(filename: str):
    path = CODE_DIR / filename
    spec = importlib.util.spec_from_file_location(f"foundation_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FoundationLabTests(unittest.TestCase):
    def test_all_foundation_labs_pass_offline(self):
        scripts = [
            "00_path_check.py",
            "01_tensor_shapes.py",
            "02_array_broadcast_svd.py",
            "03_autograd_chain_rule.py",
            "04_mlp_backprop_from_scratch.py",
            "05_bpe_and_template.py",
            "06_modern_transformer_blocks.py",
            "07_patchify_and_2d_rope.py",
            "08_infonce_vs_siglip.py",
            "09_connector_and_compression.py",
            "llm_causal_walkthrough.py",
        ]
        for filename in scripts:
            with self.subTest(script=filename), contextlib.redirect_stdout(io.StringIO()):
                module = load_module(filename)
                self.assertTrue(callable(getattr(module, "main", None)), f"{filename} missing main()")
                if filename == "llm_causal_walkthrough.py":
                    import sys
                    old_argv = sys.argv
                    try:
                        sys.argv = [filename]
                        module.main()
                    finally:
                        sys.argv = old_argv
                elif filename == "04_mlp_backprop_from_scratch.py":
                    import sys
                    old_argv = sys.argv
                    try:
                        sys.argv = [filename]
                        module.main()
                    finally:
                        sys.argv = old_argv
                else:
                    module.main()


if __name__ == "__main__":
    unittest.main()
