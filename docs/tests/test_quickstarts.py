"离线验证第 5、6、9 章与 DocQA 快捷命令。只向本机模拟服务发送教学图片。"
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest


ROOT = Path(__file__).resolve().parents[2]
CLIENT = "docs/chapter5/code/openai_compatible_client.py"
DOCQA = "docs/projects/docqa_flagship"
BUILD = f"{DOCQA}/build_docqa_dataset.py"
BENCH = f"{DOCQA}/run_docqa_benchmark.py"


class LocalChat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        parts = request["messages"][-1]["content"]
        if not any(p.get("image_url", {}).get("url", "").startswith("data:image/") for p in parts):
            self.send_error(400, "missing image")
            return
        self.server.requests += 1
        data = json.dumps({"id": "local", "object": "chat.completion", "created": 1, "model": "test",
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": "58.60"},
                                        "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


class EntryPoints(unittest.TestCase):
    def test_guide_prepares_assets_before_client(self):
        for number, generator in ((5, 6), (9, 4)):
            path, = (ROOT / f"docs/chapter{number}").glob("*.md")
            text = path.read_text(encoding="utf-8").split(
                "## 三、方式二" if number == 5 else "#### 从服务就绪", 1
            )[1]
            request = text.index("python " + CLIENT)
            self.assertIn("python -m pip install -r docs/chapter5/code/requirements-api.txt", text[:request])
            self.assertIn(f"python docs/chapter{generator}/code/create_placeholder_images.py", text[:request])
        guide = (ROOT / DOCQA / "README.md").read_text(encoding="utf-8")
        self.assertLess(guide.index("code/requirements-api.txt"), guide.index("### 入口 A"))
        self.assertLess(guide.index("code/requirements.txt"), guide.index("--backend transformers"))

    @unittest.skipUnless(find_spec("openai") and find_spec("dotenv"), "选装第五章 API 依赖")
    def test_clean_starts(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), LocalChat) as server:
            server.requests = 0
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for number, image in ((6, "ui"), (4, "receipt")):
                    with self.subTest(image=image), tempfile.TemporaryDirectory() as tmp:
                        folder = f"docs/chapter{number}/code"
                        generator = f"{folder}/create_placeholder_images.py"
                        self.copy_sources(tmp, generator, CLIENT)
                        self.command(tmp, server, generator)
                        answer = self.command(tmp, server, CLIENT, IMAGE_PATH=f"{folder}/images/sample_{image}.png")
                        self.assertEqual(answer.strip(), "58.60")
                self.assertEqual(server.requests, 2)

                with tempfile.TemporaryDirectory() as tmp:
                    folder = "docs/chapter6/code"
                    generator = f"{folder}/create_placeholder_images.py"
                    dataset = f"{folder}/sample_eval_dataset.jsonl"
                    evaluate = f"{folder}/eval_vlm_dataset.py"
                    summarize = f"{folder}/summarize_eval_results.py"
                    self.copy_sources(tmp, generator, dataset, evaluate, summarize)
                    self.command(tmp, server, generator)
                    for n in (32, 256):
                        self.command(tmp, server, evaluate, "--dataset", dataset, "--output", f"{n}.jsonl",
                                     "--model-revision", "test-revision", "--max-tokens", str(n), "--fail-on-error")
                    report = self.command(tmp, server, summarize, "32.jsonl", "--compare", "256.jsonl",
                                          "--allow-budget-change", "--markdown")
                    self.assertIn("| max_tokens | 32 | 256 |", report)
                    self.assertIn("| model_revision | test-revision | test-revision |", report)
                    self.assertIn("输出预算对照", report)
                    self.assertIn("| P95 (s) |", report)
                    self.assertEqual(server.requests, 8)

                with tempfile.TemporaryDirectory() as tmp:
                    self.copy_sources(tmp, BUILD, BENCH)
                    self.command(tmp, server, BUILD)
                    self.command(tmp, server, BENCH, "--route", "full_page", "--output", "results.jsonl")
                    rows = (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").splitlines()
                    self.assertEqual(len(rows), 16)
                    self.assertTrue(all(json.loads(row)["status"] == "ok" for row in rows))
                    self.assertEqual(server.requests, 24)
            finally:
                server.shutdown()

    @staticmethod
    def copy_sources(tmp, *scripts):
        # 只复制源码和题目，不带已生成的样图、历史答案和 .env。
        for path in [*(ROOT / "docs").glob("*.py"), *(ROOT / s for s in scripts)]:
            target = Path(tmp) / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    def command(self, tmp, server, script, *args, **settings):
        env = dict(os.environ, PYTHON_DOTENV_DISABLED="1", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1",
                   OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1", OPENAI_API_KEY="EMPTY",
                   MODEL_ID="test", STREAM="0", MAX_TOKENS="32", **settings)
        result = subprocess.run([sys.executable, script, *args], cwd=tmp, env=env, timeout=90,
                                text=True, encoding="utf-8", capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout
