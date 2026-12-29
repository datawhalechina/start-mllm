"""图像 API 请求共用的文件编码和输出路径检查。"""
import base64
import mimetypes
from pathlib import Path


def validate_output_paths(inputs: set[Path], *outputs: Path) -> None:
    """在调用模型前检查输出路径，包括符号链接与已存在的硬链接。"""
    protected = set(inputs)
    for output in outputs:
        exists = output.exists()
        if exists and not output.is_file():
            raise ValueError(f"--output 需要文件路径：{output}")
        resolved = output.resolve()
        for other in protected:
            if resolved == other.resolve() or (exists and other.exists() and output.samefile(other)):
                raise ValueError(f"--output 路径冲突，{output} 与 {other} 指向同一个文件")
        protected.add(output)


def to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type is None:
        mime_type = "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"
