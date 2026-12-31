import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_swift_dataset import convert_dataset


class SwiftDatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.source = root / "data.jsonl"
        self.output = root / "train" / "swift.jsonl"
        self.image = root / "a.png"
        self.image.write_bytes(b"original")
        (root / "b.png").touch()
        self.row = {"id": "001", "image": "a.png", "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Compare."}]},
            {"role": "user", "content": [
                {"type": "image", "image": "b.png"}, {"type": "text", "text": "和"},
                {"type": "image", "image": "a.png"}, {"type": "text", "text": "有何区别？"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "金额不同"}]},
        ]}
        self.source.write_text(json.dumps(self.row) + "\n", encoding="utf-8")

    def test_keep_order_and_protect_inputs(self):
        self.assertEqual(convert_dataset(self.source, self.output), 1)
        row = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(row["messages"][1]["content"], "<image>和<image>有何区别？")
        self.assertEqual(row["images"], [str((self.source.parent / p).resolve()) for p in ("b.png", "a.png")])
        self.assertEqual([r["role"] for r in row["messages"]], ["system", "user", "assistant"])
        with self.assertRaises(FileExistsError):
            convert_dataset(self.source, self.output)
        for target in (self.source, self.image):
            with self.assertRaises(ValueError):
                convert_dataset(self.source, target, overwrite=True)
        self.assertEqual(self.image.read_bytes(), b"original")

    def test_bad_second_line_does_not_create_partial_file(self):
        with self.source.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(self.row).replace("b.png", "absent.png"))
        with self.assertRaisesRegex(FileNotFoundError, r"\[2\]"):
            convert_dataset(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_literal_placeholder_is_ambiguous(self):
        self.row["messages"][2]["content"][0]["text"] = "OK <image>"
        self.source.write_text(json.dumps(self.row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "<image>"):
            convert_dataset(self.source, self.output)
