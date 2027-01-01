import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_paths import resolve_image_path
from learner_io import to_data_url
from learner_runtime import first_message
from learner_tools import knowledge_lookup as lookup_local_error
from chapter8.app.receipt_ocr import read_receipt
from openai import OpenAI


load_dotenv()




class MultimodalAgent:
    def __init__(self) -> None:
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        )
        self.model_id = os.getenv("MODEL_ID", "your-vlm")

    def perceive(self, image_path: str, question: str) -> str:
        data_url = to_data_url(image_path)
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"用户目标：{question}\n"
                                "你只负责图像感知。用一句话概括图片类型和关键原文，"
                                "遇到报错保留完整错误码，遇到小票保留可见金额。不要调用工具或给出排查建议。"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.0, max_tokens=256,
        )
        summary = first_message(response).content
        if getattr(response.choices[0], "finish_reason", None) == "length":
            raise ValueError("感知摘要被截断，停止工具路由。")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Model returned no perception summary.")
        return summary

    def decide_tools(self, summary: str) -> list[str]:
        tools = []
        if "报错" in summary or "error" in summary.lower() or lookup_local_error(summary)["status"] == "ok":
            tools.append("knowledge_lookup")
        if any(marker in summary.upper() for marker in ("表格", "金额", "小票", "SUBTOTAL", "TOTAL CNY")):
            tools.append("structured_extract")
        return tools

    def knowledge_lookup(self, error_keywords: str) -> str:
        """按完整演示错误码查询本地条目，未知代码返回 not_found。"""
        return json.dumps(lookup_local_error(error_keywords), ensure_ascii=False)

    def structured_extract(self, summary: str, *, image_path=None) -> str:
        if os.getenv("AGENT_RECEIPT_OCR") == "1" and image_path:
            return json.dumps(read_receipt(image_path, ["merchant", "date", "amount"]), ensure_ascii=False)
        return f"结构化提取占位结果：后续可接 OCR、规则抽取或表格解析工具。\n摘要：{summary}"

    def run(self, image_path: str, question: str) -> dict[str, object]:
        if not question.strip():
            return {
                "status": "error",
                "error": "Question is empty.",
            }

        perception = self.perceive(image_path, question)
        tools = self.decide_tools(perception)
        tool_outputs = []

        for tool in tools:
            if tool == "knowledge_lookup":
                tool_outputs.append(self.knowledge_lookup(perception))
            elif tool == "structured_extract":
                tool_outputs.append(self.structured_extract(perception, image_path=image_path))

        final_response = {
            "status": "ok",
            "question": question,
            "perception": perception,
            "tools": tools,
            "tool_outputs": tool_outputs,
            "next_action": "你可以把这里改成最终总结、JSON 输出或进一步的工具调用。",
        }
        return final_response


def main() -> int:
    raw_path = os.getenv("IMAGE_PATH", "").strip()
    question = os.getenv("QUESTION", "请分析这张图片，并给出下一步建议。")
    try:
        image_path = str(resolve_image_path(raw_path or None, script_file=__file__))
        agent = MultimodalAgent()
        result = agent.run(image_path, question)
    except Exception as exc:
        result = {
            "status": "error",
            "error": str(exc),
            "question": question,
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
