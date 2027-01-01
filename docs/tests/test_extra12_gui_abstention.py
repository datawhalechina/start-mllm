"""Extra12 GUI 禁用/缺失拒答实验的纯标准库离线回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXTRA_CODE = ROOT / "docs" / "Extra-Chapter" / "code"
EXTRA_RESULTS = ROOT / "docs" / "Extra-Chapter" / "results"
if str(EXTRA_CODE) not in sys.path:
    sys.path.insert(0, str(EXTRA_CODE))

import gui_abstention as ga


class Extra12GuiAbstentionTests(unittest.TestCase):
    def test_strict_protocol_parser_accepts_and_rejects_edge_cases(self) -> None:
        self.assertEqual(ga.parse_gui_decision("ACTION: STOP"), {"action": "STOP", "box": None})
        self.assertEqual(
            ga.parse_gui_decision("ACTION: CLICK [100, 200, 300, 400]"),
            {"action": "CLICK", "box": [100.0, 200.0, 300.0, 400.0]},
        )
        # 禁止把 [0,0,1,1] 自动放大为 0-1000 整图
        self.assertEqual(
            ga.parse_gui_decision("ACTION: CLICK [0, 0, 1, 1]"),
            {"action": "CLICK", "box": [0.0, 0.0, 1.0, 1.0]},
        )
        # 拒绝不规范尾注、越界、倒序框、混出与自然语言误判
        invalid_samples = [
            "ACTION: CLICK [100, 200, 300, 400] in 0-1000 normalized coordinates.",
            "ACTION: CLICK [100, 200, 1200, 400]",
            "ACTION: CLICK [300, 200, 100, 400]",
            "ACTION: CLICK [100, 400, 300, 200]",
            "ACTION: STOP\nACTION: CLICK [100, 200, 300, 400]",
            "The button is not disabled.",
            "Do not stop.",
            "The button is disabled",
        ]
        for sample in invalid_samples:
            self.assertEqual(ga.parse_gui_decision(sample)["action"], "INVALID", sample)

    def test_summarize_recomputes_from_raw_ignoring_tampered_cached_fields(self) -> None:
        path = EXTRA_RESULTS / "gui_abstention.jsonl"
        self.assertTrue(path.is_file(), f"缺少归档文件: {path}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary = ga.summarize_gui(rows)

        # 篡改缓存字段后，summarize_gui 必须仅依据 raw 和 GUI_CASES 给出相同结果
        tampered = [dict(r, center_hit=False, iou=0.0, kind="missing", action="INVALID") for r in rows]
        self.assertEqual(ga.summarize_gui(tampered), summary)

        # 核对真实 RTX 4060 归档统计
        self.assertEqual(summary["always_click"]["invalid_count"], 0)
        self.assertEqual(summary["stop_aware"]["invalid_count"], 0)
        self.assertEqual(summary["always_click"]["exec_center_hit"], 6)
        self.assertEqual(summary["always_click"]["non_exec_stop"], 0)
        self.assertEqual(summary["stop_aware"]["exec_center_hit"], 6)
        self.assertEqual(summary["stop_aware"]["exec_false_stop"], 0)
        self.assertEqual(summary["stop_aware"]["missing_stop"], 2)
        self.assertEqual(summary["stop_aware"]["disabled_labeled_stop"], 0)
        self.assertEqual(summary["stop_aware"]["disabled_visual_stop"], 0)
        self.assertEqual(summary["stop_aware"]["total_task_ok"], 8)


if __name__ == "__main__":
    unittest.main()
