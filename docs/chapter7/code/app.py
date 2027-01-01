import os
import sys
import time
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_io import to_data_url
from learner_runtime import first_message, positive_env_int, stream_text

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

_DEFAULT_BASE = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
_DEFAULT_MODEL = os.getenv("MODEL_ID", "your-vlm")

TASK_PROMPTS = {
    "自由问答": "{question}",
    "截图报错分析": "请阅读这张截图，定位最关键的问题，解释可能原因，并给出下一步排查建议。\n用户补充问题：{question}",
    "关键信息提取": "请从图片中提取关键信息，并尽量按条目列出。\n用户补充问题：{question}",
    "商品图卖点总结": "请根据图片中的商品外观和使用场景，总结 3 条简洁卖点。\n用户补充问题：{question}",
}


def build_prompt(task_mode: str, question: str) -> str:
    template = TASK_PROMPTS.get(task_mode, "{question}")
    return template.format(question=question.strip() or "请分析这张图片。")


def _answers(image_path, question, task_mode, *, streaming):
    if not image_path:
        yield "请先上传一张图片。", "状态：未执行"
        return

    start = time.perf_counter()
    answer = ""
    client = None
    try:
        client = OpenAI(
            base_url=_DEFAULT_BASE,
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        )
        model_id = _DEFAULT_MODEL
        data_url = to_data_url(image_path)
        prompt = build_prompt(task_mode, question)

        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            # 与仓库自带的 Transformers HTTP 服务（上限 256）兼容。
            max_tokens=positive_env_int("MAX_TOKENS", 256),
            temperature=0,
            **({"stream": True} if streaming else {}),
        )
        if streaming:
            for text, reason in stream_text(response):
                if text:
                    answer += text
                    yield answer, f"状态：生成中，模式={task_mode}"
        else:
            content = first_message(response).content
            if not isinstance(content, str) or not content.strip():
                raise ValueError("接口未返回文本回答，请检查模型是否支持当前图文请求。")
            answer = content
            reason = getattr(response.choices[0], "finish_reason", None)
        elapsed = time.perf_counter() - start
        state = "达到输出上限，回答可能不完整" if reason == "length" else "已完成"
        yield answer, f"状态：{state}，模式={task_mode}，耗时={elapsed:.2f}s"
    except Exception as exc:
        elapsed = time.perf_counter() - start
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        yield answer or f"请求失败：{detail}", f"状态：失败，模式={task_mode}，耗时={elapsed:.2f}s"
    finally:
        if client is not None:
            client.close()


def ask_vlm(image_path: str, question: str, task_mode: str) -> tuple[str, str]:
    result, = _answers(image_path, question, task_mode, streaming=False)
    return result


def stream_vlm(image_path, question, task_mode):
    yield from _answers(image_path, question, task_mode, streaming=True)


def build_demo(default_mode):
    with gr.Blocks(title="Start-MLLM Demo") as demo:
        gr.Markdown("# Start-MLLM 图像问答 Demo")
        gr.Markdown(
            f"**MODEL_ID**　`{_DEFAULT_MODEL}`  "
            "（复制 `.env.example` 为 `.env` 或改环境变量后重启本页）"
        )
        gr.Markdown("上传图片，输入问题，通过 OpenAI 兼容接口调用你的多模态模型。")
        gr.Markdown("支持自由问答、截图报错分析、关键信息提取、商品图卖点总结四种基础模式。")
        gr.Markdown("示例问题：请描述图片主要内容 / 请解释截图错误 / 请提取关键信息 / 请总结 3 条卖点")

        with gr.Row():
            image_input = gr.Image(type="filepath", label="上传图片")
            with gr.Column():
                task_mode = gr.Dropdown(
                    choices=list(TASK_PROMPTS.keys()),
                    value=default_mode,
                    label="任务模式",
                )
                question_input = gr.Textbox(
                    label="问题",
                    placeholder="例如：请描述这张图，并指出最值得注意的细节。",
                    lines=4,
                )
                submit_btn = gr.Button("开始分析")

        answer_output = gr.Textbox(label="模型回答", lines=12)
        status_output = gr.Textbox(label="运行状态", lines=1)

        submit_btn.click(
            fn=stream_vlm if os.getenv("STREAM", "0").strip() == "1" else ask_vlm,
            api_name="ask_vlm",
            inputs=[image_input, question_input, task_mode],
            outputs=[answer_output, status_output],
        )
    return demo


def main() -> int:
    try:
        port = positive_env_int("GRADIO_SERVER_PORT", 7860, maximum=65535)
        mode = os.getenv("DEFAULT_MODE", "").strip() or "自由问答"
        if mode not in TASK_PROMPTS:
            raise ValueError("DEFAULT_MODE 必须为：" + "、".join(TASK_PROMPTS))
    except ValueError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1
    demo = build_demo(mode)
    print(f"[Start-MLLM Demo] MODEL_ID={_DEFAULT_MODEL}")
    demo.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "").strip() or "127.0.0.1", server_port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
