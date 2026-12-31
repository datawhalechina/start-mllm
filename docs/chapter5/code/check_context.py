"""用合成图验证 8192 上下文服务。只向本机端口发送两次请求。"""
import argparse
import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sample_images import render_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=os.getenv("MODEL_ID", "qwen3vl"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口应在 1 到 65535 之间")
    from openai import BadRequestError, OpenAI

    url = "data:image/png;base64," + base64.b64encode(render_sample("chart")).decode("ascii")
    with OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="EMPTY", max_retries=0) as client:
        def ask(repeats):
            return client.chat.completions.create(
                model=args.model, temperature=0, max_tokens=16,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "以下是占位内容。" + " test" * repeats},
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "图里 Q4 柱子上方的数字是多少？只输出这个数字。"},
                ]}],
            )

        response = ask(6800)
        size = response.usage.prompt_tokens
        choice = response.choices[0]
        answer = (choice.message.content or "").strip()
        print(json.dumps(dict(prompt_tokens=size, answer=answer, finish_reason=choice.finish_reason)))
        if not (6144 < size <= 8192 and answer == "40" and choice.finish_reason == "stop"):
            return 1
        try:
            ask(8400)
        except BadRequestError as exc:
            # 权重名写错、图片格式错误等其他 400 不能当成长度校验成功。
            message = str(exc).lower()
            if "8192" in message and ("token" in message or "context" in message):
                print("overflow: HTTP 400 (8192)")
                return 0
            raise
        raise RuntimeError("超长请求未被拒绝，请检查分词器、服务端截断策略和上下文限制")


if __name__ == "__main__":
    raise SystemExit(main())
