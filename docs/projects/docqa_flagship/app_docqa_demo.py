"""P0 旗舰项目端到端文档问答 Web Demo（支持 PDF 上传拆页 / 图片上传 + full_page / auto_crop 路线切换）。

支持两种后端（无需修改业务代码）：
  1. OpenAI 兼容接口（云端 API 或本地 vLLM）：设置 OPENAI_BASE_URL / OPENAI_API_KEY / MODEL_ID
  2. 本地单卡 Transformers：传入 --backend transformers --model Qwen/Qwen3-VL-2B-Instruct

运行：
    pip install gradio pymupdf
    python docs/projects/docqa_flagship/app_docqa_demo.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_docqa_benchmark import (
    _build_openai_caller,
    _build_transformers_caller,
    build_auto_crop_locate_messages,
    build_messages_for_route,
    parse_predicted_crop,
)

SUPPORTED_DEMO_ROUTES = ("full_page", "auto_crop", "real_ocr")
DEFAULT_MAX_PAGES = 4
DEFAULT_DPI = 150
DEFAULT_MAX_IMAGE_SIDE = 1280
DEFAULT_MAX_OCR_CHARS = 900


def render_pdf_to_pngs(pdf_path: Path, out_dir: Path, *, max_pages: int = 4, dpi: int = 150) -> list[Path]:
    """将 PDF 前 max_pages 页渲染为 PNG（需安装 pymupdf / fitz）。"""
    if max_pages < 1:
        raise ValueError("max_pages 必须 >= 1")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise RuntimeError("请先安装 PyMuPDF 以启用 PDF 拆页：pip install pymupdf") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    with fitz.open(pdf_path) as doc:
        limit = min(len(doc), max_pages)
        for i in range(limit):
            pix = doc[i].get_pixmap(dpi=dpi)
            out_png = out_dir / f"page_{i + 1}.png"
            pix.save(str(out_png))
            rendered.append(out_png)
    return rendered


def prepare_document_pages(upload_path: str | Path, work_dir: Path, *, max_pages: int = 4) -> list[Path]:
    """统一受理 PDF 或单张图像上传，返回可供多模态路线消费的 PNG/图像路径列表。"""
    src = Path(upload_path)
    if not src.is_file():
        raise FileNotFoundError(f"上传文件不存在: {src}")
    if src.suffix.lower() == ".pdf":
        return render_pdf_to_pngs(src, work_dir, max_pages=max_pages)
    if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        return [src]
    raise ValueError(f"不支持的文件格式: {src.suffix}（仅支持 .pdf / .png / .jpg / .webp）")


def answer_document_question(
    pages: list[Path],
    question: str,
    route: str,
    invoke_fn,
    *,
    max_ocr_chars: int = DEFAULT_MAX_OCR_CHARS,
    ocr_extractor=None,
    reference: str | None = None,
) -> dict:
    """按 full_page / auto_crop / real_ocr 路线执行一次端到端文档问答。"""
    if route not in SUPPORTED_DEMO_ROUTES:
        raise ValueError(f"不支持的 Demo 路线: {route}（可选: {SUPPORTED_DEMO_ROUTES}）")
    if not pages:
        raise ValueError("至少需要提供 1 页文档图像")
    if not (question or "").strip():
        raise ValueError("问题不能为空")

    t0 = time.perf_counter()
    dataset_dir = pages[0].parent
    rel_pages = [p.name if p.parent == dataset_dir else str(p) for p in pages]
    record = {
        "id": "demo-query",
        "pages": rel_pages,
        "evidence_page": 1,
        "crop_bbox": [0.0, 0.0, 1.0, 1.0],
        "question": question.strip(),
        "reference": reference,
        "ocr_blocks": {},
    }

    def invoke(messages):
        reply = invoke_fn(messages, record)
        # 兼容只返回文本的自定义推理函数。
        text, reason = reply if isinstance(reply, tuple) else (reply, None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty model reply")
        return text, reason

    locate_finish_reason = None
    predicted_crop = None
    crop_parsed = None
    ocr_stats: dict = {}
    if route == "auto_crop":
        loc_msgs = build_auto_crop_locate_messages(record, dataset_dir)
        loc_raw, locate_finish_reason = invoke(loc_msgs)
        pred_page, pred_bbox, crop_parsed = parse_predicted_crop(loc_raw, len(rel_pages))
        predicted_crop = (pred_page, pred_bbox)

    messages = build_messages_for_route(
        record,
        dataset_dir,
        route,
        override_crop=predicted_crop,
        max_ocr_chars=max_ocr_chars,
        ocr_extractor=ocr_extractor,
        ocr_stats_out=ocr_stats if route == "real_ocr" else None,
    )
    answer, finish_reason = invoke(messages)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "route": route,
        "num_pages": len(pages),
        "answer": answer,
        "finish_reason": finish_reason,
        "locate_finish_reason": locate_finish_reason,
        "elapsed_ms": elapsed_ms,
        "predicted_crop": predicted_crop,
        "crop_parsed": crop_parsed,
        "ocr_stats": ocr_stats or None,
    }


def launch_gradio(
    backend: str,
    model_id: str,
    base_url: str | None,
    api_key: str | None,
    max_pages: int,
    max_image_side: int,
    max_ocr_chars: int,
) -> int:
    try:
        import gradio as gr  # type: ignore
    except ImportError as exc:
        raise SystemExit("请先安装 Gradio：pip install gradio") from exc

    if backend == "transformers":
        invoke_fn, _ = _build_transformers_caller(
            model_id, max_image_side=max_image_side, return_finish_reason=True,
        )
    else:
        invoke_fn = _build_openai_caller(
            model_id, base_url=base_url, api_key=api_key, max_image_side=max_image_side,
        )

    def _on_submit(file_obj, question: str, route: str):
        if file_obj is None:
            return "请先上传 PDF 或文档图片。", ""
        with tempfile.TemporaryDirectory() as tmp:
            pages = prepare_document_pages(file_obj, Path(tmp), max_pages=max_pages)
            res = answer_document_question(pages, question, route, invoke_fn, max_ocr_chars=max_ocr_chars)
        meta = (
            f"路线：{res['route']} | 页数：{res['num_pages']}/{max_pages} | "
            f"图像上限：{max_image_side or '原图'}px | 耗时：{res['elapsed_ms']} ms"
        )
        if res["locate_finish_reason"] == "length":
            meta += " | 定位输出已截断，请检查裁剪框"
        if res["finish_reason"] == "length":
            meta += " | 回答已达到上限，可能不完整"
        if res["predicted_crop"] is not None:
            meta += f" | 自动裁剪：第 {res['predicted_crop'][0]} 页 {res['predicted_crop'][1]} (parsed={res['crop_parsed']})"
        if res["ocr_stats"] is not None:
            st = res["ocr_stats"]
            meta += f" | OCR 筛选：{st['kept_blocks']}/{st['raw_blocks']} 块 ({st['kept_chars']} 字符)"
        return res["answer"], meta

    demo = gr.Interface(
        fn=_on_submit,
        inputs=[
            gr.File(label=f"上传文档（支持 PDF / PNG / JPG，最多拆前 {max_pages} 页 @ {DEFAULT_DPI} DPI）", type="filepath"),
            gr.Textbox(label="提问", placeholder="例如：这张发票的应付总金额是多少？"),
            gr.Radio(choices=list(SUPPORTED_DEMO_ROUTES), value="full_page", label="推理路线（8GB 显存已内置尺寸与 OCR 预算）"),
        ],
        outputs=[
            gr.Textbox(label="模型回答", lines=6),
            gr.Textbox(label="运行元信息（页数 / 预算上限 / 耗时 / 自动裁剪框或 OCR 筛选）"),
        ],
        title="Start-MLLM 旗舰文档问答 Demo（8GB 单卡 PDF 拆页 + 三路线对比）",
        description=(
            f"输入限制：PDF 最多解析前 {max_pages} 页（{DEFAULT_DPI} DPI），"
            f"8GB 显存模式下图像最长边上限 {max_image_side}px、`real_ocr` 筛选上限 {max_ocr_chars} 字符。"
        ),
    )
    demo.launch()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("openai", "transformers"), default="openai")
    parser.add_argument("--model", default=os.getenv("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    parser.add_argument("--max-image-side", type=int, default=DEFAULT_MAX_IMAGE_SIDE)
    parser.add_argument("--max-ocr-chars", type=int, default=DEFAULT_MAX_OCR_CHARS)
    args = parser.parse_args()
    if args.max_image_side < 0:
        parser.error("--max-image-side 不能为负数")
    return launch_gradio(
        args.backend,
        args.model,
        args.base_url,
        args.api_key,
        args.max_pages,
        args.max_image_side,
        args.max_ocr_chars,
    )


if __name__ == "__main__":
    raise SystemExit(main())
