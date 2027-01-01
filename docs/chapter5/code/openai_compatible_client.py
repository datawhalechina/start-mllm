import hashlib
import os
import sys
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_paths import resolve_image_path
from learner_io import to_data_url
from learner_runtime import first_message, stream_text

load_dotenv()


BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
MODEL_ID = os.getenv("MODEL_ID", "your-vlm")
IMAGE_PATH = os.getenv("IMAGE_PATH", "").strip()
QUESTION = os.getenv("QUESTION", "请详细描述这张图，并说明你判断的依据。")


def main() -> int:
    try:
        try:
            max_tokens = int(os.getenv("MAX_TOKENS", "256"))
        except ValueError:
            raise ValueError("MAX_TOKENS must be a positive integer.") from None
        if max_tokens <= 0:
            raise ValueError("MAX_TOKENS must be a positive integer.")

        client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
        image_file = str(resolve_image_path(IMAGE_PATH or None, script_file=__file__))
        data_url = to_data_url(image_file)
        if os.getenv("SHOW_IMAGE_HASH") == "1":
            print(f"image_sha256={hashlib.sha256(data_url.encode('ascii')).hexdigest()}", file=sys.stderr)

        streaming = os.getenv("STREAM", "0").strip() == "1"
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": QUESTION},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            **({"stream": True} if streaming else {}),
        )

        if streaming:
            for text, reason in stream_text(response):
                print(text, end="" if reason is None else "\n", flush=True)
        else:
            answer = first_message(response).content
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Model returned no text answer.")
            print(answer)
            reason = getattr(response.choices[0], "finish_reason", None)
        if reason == "length":
            print("回答达到 MAX_TOKENS 上限，可能不完整。", file=sys.stderr)
            return 1
        return 0
    except Exception as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
