"""Offline response and startup checks; no API requests or model downloads."""
import contextlib
import importlib.util
import io
import json
import tempfile
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS))
from learner_runtime import positive_env_int, stream_text


def load(relative):
    path = DOCS / relative
    spec = importlib.util.spec_from_file_location(path.stem + "_boundary", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "openai": SimpleNamespace(OpenAI=Mock()),
        "dotenv": SimpleNamespace(load_dotenv=lambda: None),
        "gradio": Mock(), "torch": Mock(), "transformers": Mock(),
    }):
        spec.loader.exec_module(module)
    return module


class RuntimeBoundaries(unittest.TestCase):
    @staticmethod
    def delta(text=None, reason=None):
        choice = SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=reason)
        return SimpleNamespace(choices=[choice])

    def test_stream_requires_nonblank_text_and_a_terminal_chunk(self):
        events = [self.delta(), SimpleNamespace(choices=[]), self.delta("A"), self.delta(" B", "stop")]
        self.assertEqual(list(stream_text(events)), [("A", None), (" B", None), ("", "stop")])
        for broken in ([self.delta("partial")], [self.delta("  ", "stop")],
                       [self.delta({}, "stop")], [self.delta("a", "content_filter")]):
            with self.assertRaises(ValueError):
                list(stream_text(broken))

    def test_gradio_keeps_partial_text_and_closes_stream(self):
        module = load("chapter7/code/app.py")
        module.to_data_url = lambda _: "data:image/png;base64,AA=="
        create = module.OpenAI.return_value.chat.completions.create
        for reason, marker in (("length", "不完整"), (None, "失败"), ("stop", "已完成")):
            events = create.return_value = Mock()
            events.__iter__ = Mock(return_value=iter([self.delta("4"), self.delta("0", reason)]))
            with patch.dict(os.environ, {"MAX_TOKENS": "2"}):
                rows = list(module.stream_vlm("chart.png", "Q4?", "自由问答"))
            self.assertEqual([r[0] for r in rows], ["4", "40", "40"])
            self.assertIn(marker, rows[-1][1])
            self.assertTrue(create.call_args.kwargs["stream"])
            self.assertEqual(create.call_args.kwargs["max_tokens"], 2)
            events.close.assert_called_once()

    def test_empty_and_invalid_numeric_config(self):
        for value in ("", "  ", "25", "0", "-1", "bad", "65536"):
            with self.subTest(value=value), patch.dict(os.environ, {"TEST_PORT": value}):
                if not value.strip():
                    self.assertEqual(positive_env_int("TEST_PORT", 7860, maximum=65535), 7860)
                elif value == "25":
                    self.assertEqual(positive_env_int("TEST_PORT", 7860, maximum=65535), 25)
                else:
                    with self.assertRaisesRegex(ValueError, "TEST_PORT"):
                        positive_env_int("TEST_PORT", 7860, maximum=65535)

    def test_adapter_base_and_revision_checked_before_download(self):
        base = "Qwen/Qwen3-VL-2B-Instruct"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ADAPTER_PATH": tmp, "MODEL_ID": "Qwen/Qwen3-VL-4B-Instruct", "MAX_NEW_TOKENS": "5",
        }):
            module = load("chapter5/code/transformers_chat.py")
            config = Path(tmp) / "adapter_config.json"
            config.write_text(json.dumps({"base_model_name_or_path": base, "revision": "abc"}))
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(module.main(), 1)
            self.assertIn(base, err.getvalue())
            module.AutoModelForImageTextToText.from_pretrained.assert_not_called()
            self.assertEqual(module.adapter_revision(base, Path(tmp), None), "abc")
            # 不同远程组织同名仓库必须拒绝
            with self.assertRaisesRegex(ValueError, base):
                module.adapter_revision("OtherOrg/Qwen3-VL-2B-Instruct", Path(tmp), None)
            # 远程基座与本地同名迁移目录允许并打印提示
            with contextlib.redirect_stderr(io.StringIO()) as warn:
                self.assertEqual(module.adapter_revision("D:/moved/Qwen3-VL-2B-Instruct", Path(tmp), None), "abc")
            self.assertIn("提示", warn.getvalue())
            # 不同命名本地目录：结构配置一致时告警放行，结构不一致时拒绝
            dir_a, dir_b, dir_c = Path(tmp) / "weights_a", Path(tmp) / "weights_b", Path(tmp) / "weights_4b"
            for d, hidden in ((dir_a, 2048), (dir_b, 2048), (dir_c, 2560)):
                d.mkdir()
                (d / "config.json").write_text(json.dumps({
                    "model_type": "qwen3_vl",
                    "text_config": {"hidden_size": hidden, "num_hidden_layers": 28},
                }))
            config.write_text(json.dumps({"base_model_name_or_path": str(dir_a), "revision": None}))
            with contextlib.redirect_stderr(io.StringIO()) as warn2:
                self.assertIsNone(module.adapter_revision(str(dir_b), Path(tmp), None))
            self.assertIn("结构配置一致", warn2.getvalue())
            with self.assertRaisesRegex(ValueError, "不匹配"):
                module.adapter_revision(str(dir_c), Path(tmp), None)
            config.write_text(json.dumps({"base_model_name_or_path": base, "revision": "abc"}))
            with self.assertRaisesRegex(ValueError, "MODEL_REVISION"):
                module.adapter_revision(base, Path(tmp), "def")
            config.write_text(json.dumps({"base_model_name_or_path": base, "revision": []}))
            with self.assertRaisesRegex(ValueError, "revision"):
                module.adapter_revision(base, Path(tmp), None)

    def test_invalid_generation_length_stops_before_download(self):
        for value in ("bad", "0", "-2"):
            with patch.dict(os.environ, {"MAX_NEW_TOKENS": value}):
                module = load("chapter5/code/transformers_chat.py")
                with contextlib.redirect_stderr(io.StringIO()) as error:
                    self.assertEqual(module.main(), 1)
                self.assertIn("MAX_NEW_TOKENS", error.getvalue())
                module.AutoModelForImageTextToText.from_pretrained.assert_not_called()

    def test_demo_rejects_config_before_building_ui(self):
        module = load("chapter7/code/app.py")
        module.build_demo = Mock()
        for env in ({"GRADIO_SERVER_PORT": "bad", "DEFAULT_MODE": ""},
                    {"GRADIO_SERVER_PORT": "7860", "DEFAULT_MODE": "unknown"}):
            with patch.dict(os.environ, env), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(module.main(), 1)
        module.build_demo.assert_not_called()
        with patch.dict(os.environ, {"GRADIO_SERVER_PORT": "", "DEFAULT_MODE": ""}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(module.main(), 0)
        module.build_demo.assert_called_once_with("自由问答")
        self.assertEqual(module.build_demo.return_value.launch.call_args.kwargs["server_port"], 7860)

    def test_demo_reports_empty_choices_as_failed(self):
        module = load("chapter7/code/app.py")
        module.to_data_url = lambda _: "data:image/png;base64,AA=="
        module.OpenAI.return_value.chat.completions.create.return_value = SimpleNamespace(choices=[])
        answer, status = module.ask_vlm("fixture.png", "question", "自由问答")
        self.assertIn("no choices", answer)
        self.assertIn("失败", status)

    def test_demo_respects_local_server_output_budget(self):
        module = load("chapter7/code/app.py")
        module.to_data_url = lambda _: "data:image/png;base64,AA=="
        create = module.OpenAI.return_value.chat.completions.create
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="40"))])
        answer, status = module.ask_vlm("chart.png", "Q4?", "自由问答")
        self.assertEqual(answer, "40")
        self.assertIn("已完成", status)
        self.assertIn(create.call_args.kwargs["max_tokens"], range(1, 257))
        create.return_value.choices[0].finish_reason = "length"
        answer, status = module.ask_vlm("chart.png", "Q4?", "自由问答")
        self.assertEqual(answer, "40")
        self.assertIn("不完整", status)
        self.assertNotIn("已完成", status)

    def test_agent_request_stages_reject_empty_choices(self):
        for relative, cls_name, methods in [
            ("chapter8/app/agent_workflow_demo.py", "MultimodalAgent", ["perceive"]),
            ("chapter8/app/agent_workflow_v2.py", "MultimodalAgentV2", ["perceive_and_plan", "summarize"]),
        ]:
            module = load(relative)
            module.to_data_url = lambda _: "data:image/png;base64,AA=="
            agent = getattr(module, cls_name)()
            for choices in ([], None):
                agent.client.chat.completions.create.return_value = SimpleNamespace(choices=choices)
                for method in methods:
                    args = ("question", {"messages": []}, []) if method == "summarize" else ("fixture.png", "question")
                    with self.subTest(method=method, choices=choices), self.assertRaisesRegex(ValueError, "no choices"):
                        getattr(agent, method)(*args)
