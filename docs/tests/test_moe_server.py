"""不联网，构造 InferSSD 的 HTTP 和流式响应，校验验收边界。"""

import base64
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projects.moe_serving import check_server as lab
from sample_images import render_receipt


def chunk(content=None, finish=None):
    data = {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}
    return b"data: " + json.dumps(data).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


class ServerTests(unittest.TestCase):
    def test_loading_then_ready(self):
        responses = [ConnectionRefusedError(), {}, {"status": "ok"},
                     {"modalities": {"vision": True}}, {"data": [{"id": "local.gguf"}]}]
        with patch.object(lab, "get_json", side_effect=responses) as get, patch.object(lab.time, "sleep"):
            self.assertEqual(lab.probe(18961, 30), "local.gguf")
        self.assertEqual([call.args[1] for call in get.call_args_list],
                         ["/health"] * 3 + ["/props", "/v1/models"])

    def test_reject_missing_service_projection_or_model(self):
        ready = {"status": "ok"}
        vision = {"modalities": {"vision": True}}
        for responses, message in (([{}], "health"), ([ready, {}], "mmproj"),
                                   ([ready, {"modalities": {"vision": "false"}}], "mmproj"),
                                   ([ready, vision, {"data": []}], "models"),
                                   ([ready, vision, {"data": [{}]}], "ID")):
            with self.subTest(responses=responses), patch.object(lab, "get_json", side_effect=responses):
                with self.assertRaisesRegex(lab.CheckError, message):
                    lab.probe(18961, 0)

    def test_http_no_redirects_and_retry_only_for_health(self):
        with patch.object(lab.http.client, "HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 503
            self.assertEqual(lab.get_json(18961, "/health"), {})
            for code in (302, 503):
                response.status = code
                with self.assertRaisesRegex(lab.CheckError, str(code)):
                    lab.get_json(18961, "/props")
            self.assertEqual(http.call_count, 3)
            self.assertEqual(http.return_value.close.call_count, 3)

    def test_first_visible_content(self):
        lines = [b": comment", chunk(), b'data: {"choices":[{"delta":{"reasoning_content":"x"}}]}',
                 chunk(" "), chunk("58."), chunk("60"), chunk(finish="stop"),
                 b'data: {"choices":[]}', DONE]
        with patch.object(lab.time, "perf_counter", side_effect=[3.25, 4.5]):
            result = lab.read_stream(lines, 3)
        self.assertEqual(result, {"answer": "58.60", "finish_reason": "stop",
                                  "first_text_s": .25, "elapsed_s": 1.5})

    def test_reject_broken_or_empty_stream(self):
        for lines in ([chunk("58.60", "stop")], [chunk("58.60"), DONE], [chunk(" ", "stop"), DONE],
                      [b'data: {"error":"boom"}', DONE], [b'data: {"choices":[{}]}', DONE]):
            with self.subTest(lines=lines), self.assertRaises(lab.CheckError):
                lab.read_stream(lines, 0)

    def test_send_generated_image_and_require_exact_answer_and_stop(self):
        for case, text, reason, ok in (("B", "87.90", "stop", True), ("B", "58.60", "stop", False),
                                      ("A", "58.60", "length", False), ("A", "58.6", "stop", False)):
            with self.subTest(text=text, reason=reason), patch.object(lab.http.client, "HTTPConnection") as http:
                conn = http.return_value
                stream = conn.getresponse.return_value
                stream.status = 200
                stream.__iter__.return_value = [chunk(text, reason), DONE]
                self.assertEqual(lab.ask(12345, "demo", case, 9)["ok"], ok)
                http.assert_called_once_with("127.0.0.1", 12345, timeout=9)
                method, path, body, headers = conn.request.call_args.args
                self.assertEqual((method, path, headers),
                                 ("POST", "/v1/chat/completions", {"Content-Type": "application/json"}))
                payload = json.loads(body)
                self.assertTrue(payload["stream"])
                self.assertEqual(payload["model"], "demo")
                content = payload["messages"][0]["content"]
                self.assertEqual(content[0]["text"], lab.QUESTION)
                data_url = content[1]["image_url"]["url"]
                self.assertEqual(base64.b64decode(data_url.split(",")[1]), render_receipt(2 if case == "A" else 3))
                conn.close.assert_called_once()

    def test_probe_only_and_failed_sequence_exit_codes(self):
        with patch.object(lab, "probe", return_value="demo"), patch.object(lab, "ask") as ask, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with patch.object(sys, "argv", ["check_server.py", "--check-only"]):
                self.assertEqual(lab.main(), 0)
            ask.assert_not_called()
            ask.side_effect = [{"ok": valid} for valid in [True, False, True, True]]
            with patch.object(sys, "argv", ["check_server.py", "--sequence", "AABA"]):
                self.assertEqual(lab.main(), 1)
            self.assertEqual("".join(c.args[2] for c in ask.call_args_list), "AABA")


    def test_published_receipts_match_labels_and_event_totals(self):
        path = Path(lab.__file__).with_name("runs.json")
        archive = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(archive["question"], lab.QUESTION)
        self.assertEqual([r["sequence"] for r in archive["runs"]], ["AABA", "BBAB", "A", "A"])
        for run in archive["runs"]:
            rows = run["requests"]
            self.assertEqual("".join(r["case"] for r in rows), run["sequence"])
            for r in rows:
                self.assertTrue(r["ok"])
                self.assertEqual((r["answer"], r["finish_reason"]), (lab.CASES[r["case"]][1], "stop"))
                self.assertLessEqual(r["first_text_s"], r["elapsed_s"])
            if len(rows) == 4:
                self.assertEqual([r["image_encodes"] for r in rows], [1, 0, 1, 0])
                self.assertEqual([r["prompt_eval_tokens"] for r in rows], [627, 1, 615, 1])
                continue
            groups, events = rows[0]["layer_groups"], rows[0]["events"]
            self.assertEqual(sum(g["layers"] for g in groups), events["prefill_layer_events"])
            self.assertEqual(sum(g["read_bytes"] for g in groups), events["prefill_read_bytes"])
            self.assertEqual(sum(g["n_tokens"] for g in groups if g["first_layer"] == 0),
                             events["requested_tokens"])

    def test_only_count_new_prefill_layers_not_startup_or_placement(self):
        settings = {"ev": "ssd.settings", "values": {"expert.source": ["s1", "s2"]}}
        layer = {"ev": "ssd.prefill.layer", "read_bytes": 17}
        graph = {"ev": "ssd.prefill.graph", "requested_tokens": 641}

        def stream(items, start=0):
            return io.StringIO("".join(json.dumps({"v": 1, "seq": i, **event}) + "\n"
                                       for i, event in enumerate(items, start)))

        start = lab.mark(stream([settings, layer, layer]))
        self.assertEqual(start, 3)
        data = [graph, layer, {"ev": "ssd.place.layer", "read_bytes": 17}, layer]
        self.assertEqual(lab.summarize_events(stream(data, start), start),
                         {"seq_start": 3, "requested_tokens": 641,
                          "prefill_layer_events": 2, "prefill_read_bytes": 34})
        for items in ([], [graph], [layer], [graph, graph, layer], [graph, {**layer, "seq": 5}],
                      [graph, {**layer, "read_bytes": -1}], [graph, {**layer, "v": 2}]):
            with self.subTest(items=items), self.assertRaises(lab.CheckError):
                lab.summarize_events(stream(items, start), start)
        for items in ([], [layer], [{"ev": "ssd.settings", "values": {"expert.source": []}}]):
            with self.subTest(items=items), self.assertRaises(lab.CheckError):
                lab.mark(stream(items))


if __name__ == "__main__":
    unittest.main()
