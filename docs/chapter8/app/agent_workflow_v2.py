"""
多模态 Agent 骨架 v2：基于 OpenAI Tool-Calling 的 JSON Schema 路由
===============================================================
与 agent_workflow_demo.py 的区别：
  - v1（demo 版）用关键字匹配（if "报错" in summary）路由工具，教学和原型可用
  - v2（本文件）用 OpenAI 标准的 tool-calling JSON schema，演示多轮工具调用闭环（含 crop_image 局部放大与可选 RapidOCR 小票解析，仍是教学骨架）

依赖：
    python -m pip install -r docs/chapter8/app/requirements.txt

运行（在仓库根目录；连本地 vLLM/SGLang 服务时接口填 http://127.0.0.1:8000/v1、密钥填 EMPTY）：
    $env:OPENAI_BASE_URL="https://api.example.com/v1"
    $env:OPENAI_API_KEY="your-api-key"
    $env:MODEL_ID="your-vlm"
    $env:IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
    $env:QUESTION="请分析这张截图并给出下一步建议。"
    python docs/chapter8/app/agent_workflow_v2.py
"""

import json
import os
import sys
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # Offline crop exercises do not need a configured API.

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_paths import resolve_image_path
from learner_io import to_data_url
from learner_runtime import first_message
from learner_tools import knowledge_lookup as lookup_local_error
from chapter8.app.receipt_ocr import format_receipt, read_receipt


if load_dotenv:
    load_dotenv()




# ========== Tool Schema 定义 ==========
# 工具只接收参数。文件路径由调用方提供，模型不能选择本地文件。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "knowledge_lookup",
            "description": "按图片中读到的演示错误码（如 E_DB_CONNECT）查询本地错误表；不要猜测错误码",
            "parameters": {
                "type": "object",
                "properties": {
                    "error_keywords": {
                        "type": "string",
                        "description": "图片中可读的完整错误码，可包含多个；未识别到代码时不要调用",
                    },
                },
                "required": ["error_keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "structured_extract",
            "description": "从当前教学小票抽取商户名、日期与总金额。不支持任意表格或计算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "fields": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "需要提取的字段列表，可选 amount、date、merchant。",
                    },
                },
                "required": ["fields"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "crop_image",
            "description": "当图片局部小字或细节看不清时，按归一化坐标 [x1, y1, x2, y2] 裁剪并放大该区域重看",
            "parameters": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "归一化坐标 [x1, y1, x2, y2]，满足 0 <= x1 < x2 <= 1 且 0 <= y1 < y2 <= 1",
                    },
                },
                "required": ["bbox"],
            },
        },
    },
]


class MultimodalAgentV2:
    def __init__(self) -> None:
        if OpenAI is None:
            raise RuntimeError("Install openai to use the API agent.")
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        )
        self.model_id = os.getenv("MODEL_ID", "your-vlm")

    def perceive_and_plan(self, image_path: str, question: str) -> dict:
        """
        第一步：感知 + 规划。
        把图片和问题发给模型，让模型自己决定是否需要调用工具。
        如果模型决定调用工具，会返回 tool_calls；否则直接返回文本回答。
        """
        data_url = to_data_url(image_path)

        # 系统提示：告诉模型它的角色和可用工具
        system_prompt = (
            "你是一个多模态助手。请先分析用户提供的图片，然后根据用户问题决定下一步：\n"
            "1. 如果图片包含报错、异常、错误码，请调用 knowledge_lookup 工具\n"
            "2. 如果需要提取小票金额、日期或商户名，请调用 structured_extract 工具。\n"
            "3. 否则直接回答。得到工具结果后不要重复相同调用。只依据返回值回答，"
            "若字段为 null 或工具失败，请明确说未识别，不能用小计或推算值代替总金额。"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]

        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",  # 让模型自己决定是否调用工具
            temperature=0.0,
            max_tokens=256,
        )

        message = self._checked_message(response)
        result = {
            "content": message.content,
            "tool_calls": [],
            "messages": messages + [message.model_dump(exclude_none=True)],
        }

        # 检查模型是否请求了工具调用
        if message.tool_calls:
            for tc in message.tool_calls:
                result["tool_calls"].append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,  # 保留原始 JSON，执行前再校验
                })

        return result

    def execute_tools(self, tool_calls: list[dict], image_path: str | None = None) -> list[dict]:
        """
        第二步：执行工具。
        根据模型决定的 tool_calls，执行对应的本地函数。
        """
        outputs = []
        for tc in tool_calls:
            name = tc["name"]
            args = tc["arguments"]
            tool_id = tc["id"]
            extra_image_url = None

            try:
                if name not in {"knowledge_lookup", "structured_extract", "crop_image"}:
                    raise ValueError(f"Unknown tool: {name}")
                args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                if name == "knowledge_lookup":
                    keywords = args.get("error_keywords")
                    if not isinstance(keywords, str) or not keywords.strip():
                        raise ValueError("error_keywords must be a non-empty string.")
                    output = self.knowledge_lookup(keywords)
                elif name == "crop_image":
                    bbox = args.get("bbox")
                    output, extra_image_url = self.crop_image(image_path, bbox)
                else:
                    fields = args.get("fields")
                    if (not isinstance(fields, list) or not fields
                            or any(not isinstance(f, str) or not f.strip() for f in fields)):
                        raise ValueError("fields must be a non-empty list of non-empty strings.")
                    output = self.structured_extract(fields, image_path=image_path)
            except Exception as exc:
                # 一条调用失败也要返回对应结果，不能破坏其余调用的消息配对。
                output = json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)

            entry = {
                "tool_call_id": tool_id,
                "name": name,
                "output": output,
            }
            if extra_image_url is not None:
                entry["image_data_url"] = extra_image_url
            outputs.append(entry)

        return outputs

    @staticmethod
    def _crop_png_stdlib(image_path: str, x1: float, y1: float, x2: float, y2: float) -> tuple[bytes, int, int]:
        """纯标准库 PNG 裁剪回退（支持 8-bit RGB/RGBA 且 filter=0 的 PNG，用于无 Pillow 的离线环境）。"""
        import struct
        import zlib

        raw = Path(image_path).read_bytes()
        if raw[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("crop_image 需要安装 Pillow（python -m pip install pillow）以处理非 PNG 图像。")
        pos = 8
        width = height = bit_depth = color_type = 0
        idat_parts: list[bytes] = []
        while pos + 8 <= len(raw):
            length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
            data = raw[pos + 8:pos + 8 + length]
            pos += 12 + length
            if ctype == b"IHDR":
                width, height, bit_depth, color_type = struct.unpack(">IIBB", data[:10])
            elif ctype == b"IDAT":
                idat_parts.append(data)
            elif ctype == b"IEND":
                break
        channels = {2: 3, 6: 4}.get(color_type)
        if bit_depth != 8 or channels is None:
            raise RuntimeError("crop_image 需要安装 Pillow（python -m pip install pillow）以处理该 PNG 颜色格式。")
        decoded = zlib.decompress(b"".join(idat_parts))
        stride = 1 + width * channels
        left, top = int(round(x1 * width)), int(round(y1 * height))
        right, bottom = max(left + 1, int(round(x2 * width))), max(top + 1, int(round(y2 * height)))
        cw, ch = right - left, bottom - top
        rows = bytearray()
        for row_idx in range(top, bottom):
            row_start = row_idx * stride
            if decoded[row_start] != 0:
                raise RuntimeError("crop_image 需要安装 Pillow（python -m pip install pillow）以处理带滤波的 PNG。")
            rows.append(0)
            p_start = row_start + 1 + left * channels
            p_end = row_start + 1 + right * channels
            rows.extend(decoded[p_start:p_end])

        def chunk(tag: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", cw, ch, 8, color_type, 0, 0, 0)
        png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
        return png_bytes, cw, ch

    @classmethod
    def crop_image(cls, image_path: str | None, bbox: object) -> tuple[str, str | None]:
        """按归一化坐标 [x1, y1, x2, y2] 裁剪原图并编码为 PNG data URL（主动感知 / 以图思考）。"""
        import base64
        import io

        if not image_path:
            raise ValueError("crop_image requires a valid image_path.")
        if (not isinstance(bbox, list) or len(bbox) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox)):
            raise ValueError("bbox must be a list of 4 numbers [x1, y1, x2, y2].")
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError("bbox coordinates must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1.")

        try:
            from PIL import Image
        except ImportError:
            png_bytes, cw, ch = cls._crop_png_stdlib(image_path, x1, y1, x2, y2)
        else:
            with Image.open(image_path) as img:
                w, h = img.size
                left, top = int(round(x1 * w)), int(round(y1 * h))
                right, bottom = max(left + 1, int(round(x2 * w))), max(top + 1, int(round(y2 * h)))
                cropped = img.crop((left, top, right, bottom)).convert("RGB")
                buf = io.BytesIO()
                cropped.save(buf, format="PNG")
                png_bytes, cw, ch = buf.getvalue(), cropped.width, cropped.height

        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        meta = json.dumps({
            "status": "ok",
            "bbox": [x1, y1, x2, y2],
            "crop_size": [cw, ch],
            "message": "已裁剪并附上放大后的局部图像。",
        }, ensure_ascii=False)
        return meta, data_url

    def knowledge_lookup(self, error_keywords: str) -> str:
        """按完整演示错误码查询本地条目，未知代码返回 not_found。"""
        return json.dumps(lookup_local_error(error_keywords), ensure_ascii=False)

    @staticmethod
    def _checked_message(response):
        message = first_message(response)
        if getattr(response.choices[0], "finish_reason", None) == "length":
            raise ValueError("生成达到长度上限，停止执行未完成的工具调用或回答。")
        return message

    def structured_extract(self, fields: list[str], *, image_path=None) -> str:
        """仅显式启用时读取本轮输入图片。默认仍可在不安装 OCR 的环境跑通协议。"""
        if os.getenv("AGENT_RECEIPT_OCR") == "1" and image_path:
            return json.dumps(read_receipt(image_path, fields), ensure_ascii=False)
        return json.dumps({
            "status": "not_implemented",
            "requested_fields": fields,
            "values": {field: None for field in fields},
            "message": "本次没有启用小票 OCR 或缺少图片，未执行抽取。",
        }, ensure_ascii=False)

    def _append_tool_messages(self, messages: list[dict], tool_outputs: list[dict]) -> None:
        crop_images = []
        for out in tool_outputs:
            messages.append({
                "role": "tool",
                "content": out["output"],
                "tool_call_id": out["tool_call_id"],
            })
            if out.get("image_data_url"):
                crop_images.append(out["image_data_url"])
        if crop_images:
            content = [{"type": "text", "text": "以下是刚才 crop_image 裁剪得到的局部放大图，请结合原图继续分析："}]
            content.extend({"type": "image_url", "image_url": {"url": url}} for url in crop_images)
            messages.append({"role": "user", "content": content})

    @staticmethod
    def _receipt_answer(outputs):
        """启用 OCR 后，抽取是终止动作。其他工具结果仍保留在轨迹中。"""
        if os.getenv("AGENT_RECEIPT_OCR") != "1":
            return None
        lines = [format_receipt(json.loads(out["output"])) for out in outputs
                 if out["name"] == "structured_extract"]
        if not lines:
            return None
        if len(lines) < len(outputs):
            lines.append("其他工具结果见 tool_outputs。")
        return "\n".join(lines)

    def summarize(self, original_question: str, perception: dict, tool_outputs: list[dict]) -> str:
        """
        第三步：汇总。
        把感知结果和工具执行结果发给模型，生成最终回答。
        """
        grounded = self._receipt_answer(tool_outputs)
        if grounded is not None:
            return grounded
        # 延续原始图文上下文，并保留 assistant.tool_calls，才能匹配 tool_call_id。
        messages = list(perception["messages"])
        self._append_tool_messages(messages, tool_outputs)

        # 请求最终总结
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            temperature=0.0,
            max_tokens=256,
        )

        answer = self._checked_message(response).content
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Model returned no final answer.")
        return answer

    def run(self, image_path: str, question: str, *, max_turns: int = 3) -> dict[str, object]:
        if not question.strip():
            return {"status": "error", "error": "Question is empty."}
        if max_turns <= 0:
            raise ValueError("max_turns must be a positive integer.")

        # Step 1: 首轮感知 + 规划
        perception = self.perceive_and_plan(image_path, question)
        all_tool_calls = list(perception["tool_calls"])
        all_tool_outputs: list[dict] = []

        if not perception["tool_calls"]:
            final_answer = perception["content"]
            if not isinstance(final_answer, str) or not final_answer.strip():
                raise ValueError("Model returned no answer or tool calls.")
            return {
                "status": "ok",
                "question": question,
                "perception": perception["content"],
                "tool_calls": [],
                "tool_outputs": [],
                "final_answer": final_answer,
            }

        messages = list(perception["messages"])
        pending_calls = perception["tool_calls"]
        final_answer = None

        for turn in range(1, max_turns + 1):
            step_outputs = self.execute_tools(pending_calls, image_path=image_path)
            all_tool_outputs.extend(
                {k: v for k, v in item.items() if k != "image_data_url"} for item in step_outputs
            )
            self._append_tool_messages(messages, step_outputs)
            final_answer = self._receipt_answer(all_tool_outputs)
            if final_answer is not None:
                break

            # 最后一轮不再提供 tools，强制模型汇总输出，防止死循环。
            kwargs = {"model": self.model_id, "messages": messages, "max_tokens": 256, "temperature": 0.0}
            if turn < max_turns:
                kwargs["tools"] = TOOLS
                kwargs["tool_choice"] = "auto"

            response = self.client.chat.completions.create(**kwargs)
            message = self._checked_message(response)
            if turn < max_turns and getattr(message, "tool_calls", None):
                messages.append(message.model_dump(exclude_none=True))
                pending_calls = [
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                    for tc in message.tool_calls
                ]
                all_tool_calls.extend(pending_calls)
                continue

            answer = message.content
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Model returned no final answer.")
            final_answer = answer
            break

        return {
            "status": "ok",
            "question": question,
            "perception": perception["content"],
            "tool_calls": all_tool_calls,
            "tool_outputs": all_tool_outputs,
            "final_answer": final_answer,
        }


def main() -> int:
    raw_path = os.getenv("IMAGE_PATH", "").strip()
    question = os.getenv("QUESTION", "请分析这张图片，并给出下一步建议。")

    try:
        image_path = str(resolve_image_path(raw_path or None, script_file=__file__))
        agent = MultimodalAgentV2()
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
