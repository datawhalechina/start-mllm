"""从本机 Gradio 接口上传合成图，校验无图分支与两条真实图文问答。"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sample_images import render_sample

PROBES = [
    ("chart", "图里 Q4 柱子上方的数字是多少？只输出这个数字。", "40"),
    ("error", "图里以 E_ 开头的错误代码是什么？只输出代码。", "E_DB_CONNECT"),
]


def check(predict, upload):
    answer, status = predict(None, "没有图片", "自由问答", api_name="/ask_vlm")
    if "未执行" not in status:
        raise RuntimeError(f"缺少图片时应在调用模型前停止，收到 {status}")
    rows = [dict(image=None, answer=answer, status=status)]
    with tempfile.TemporaryDirectory() as tmp:
        for kind, question, expected in PROBES:
            image = Path(tmp) / f"{kind}.png"
            image.write_bytes(render_sample(kind))
            answer, status = predict(upload(str(image)), question, "自由问答", api_name="/ask_vlm")
            rows.append(dict(image=kind, question=question, answer=answer, status=status,
                             expected=expected, passed="已完成" in status and answer.strip() == expected))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 须在 1 到 65535 之间")

    from gradio_client import Client, handle_file

    client = Client(f"http://127.0.0.1:{args.port}", verbose=False)
    rows = check(client.predict, handle_file)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0 if all(row["passed"] for row in rows[1:]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
