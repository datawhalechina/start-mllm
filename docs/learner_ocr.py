"""DocQA 和第八章共用的本地 OCR。首次读图才加载可选依赖。"""

from pathlib import Path

_REAL_OCR_ENGINE = None


def extract_real_ocr_blocks(img_path: Path) -> list[dict]:
    """调用本地开源 RapidOCR (ONNX) 真实识别整页文本与边界框（非预填模拟 OCR）。"""
    global _REAL_OCR_ENGINE
    if _REAL_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError("需要安装本地 OCR 引擎：pip install rapidocr-onnxruntime") from exc
        _REAL_OCR_ENGINE = RapidOCR()
    result, _ = _REAL_OCR_ENGINE(str(img_path))
    blocks: list[dict] = []
    for item in result or []:
        box, text, score = item[0], str(item[1]), float(item[2])
        xs = [int(pt[0]) for pt in box]
        ys = [int(pt[1]) for pt in box]
        blocks.append({"bbox": [min(xs), min(ys), max(xs), max(ys)], "text": text, "score": round(score, 3)})
    return blocks
