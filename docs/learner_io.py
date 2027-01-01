"""图像 API 请求共用的文件编码与训练/评测输出路径安全护栏。"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Iterable


def _same_path(a: Path, b: Path) -> bool:
    """判断两个路径是否指向同一文件（兼容符号链接、硬链接、相对路径与大小写不敏感文件系统）。"""
    try:
        if a.resolve() == b.resolve():
            return True
    except OSError:
        pass
    if a.exists() and b.exists():
        try:
            return a.samefile(b)
        except OSError:
            return False
    return False


def validate_output_paths(
    inputs: Iterable[Path],
    *outputs: Path,
    overwrite: bool = False,
    flag_name: str = "--output",
    input_label: str = "输入文件",
    require_parent_dir: bool = False,
) -> None:
    """在加载模型、发起请求或写盘前统一校验输出路径：

    1. 拒绝将目录路径充当输出文件（抛 ValueError）；
    2. 拒绝任一输出与任一输入文件或另一输出文件冲突（含软/硬链接别名，即使 overwrite=True 也绝不放行，抛 ValueError）；
    3. 当 require_parent_dir=True 时要求父目录已存在（抛 NotADirectoryError）；
    4. 除非 overwrite=True，否则拒绝覆盖已存在的输出文件（抛 FileExistsError）。
    """
    protected: list[Path] = [Path(p) for p in inputs if p is not None]
    checked_outputs: list[Path] = [Path(p) for p in outputs if p is not None]

    for output in checked_outputs:
        if output.exists() and not output.is_file():
            raise ValueError(f"{flag_name} 需要文件路径而非目录：{output}")
        for other in protected:
            if _same_path(output, other):
                raise ValueError(f"{flag_name} 路径冲突：{output} 与{input_label} {other} 指向同一个文件，请指定独立输出路径")
        protected.append(output)

    for output in checked_outputs:
        if require_parent_dir and not output.parent.is_dir():
            raise NotADirectoryError(f"Output directory does not exist: {output.parent}。请先创建父目录，或改用当前目录下的新文件名")
        if output.exists() and not overwrite:
            raise FileExistsError(f"输出文件已存在：{output}；请换一个 {flag_name} 或显式传入 --overwrite")


def validate_checkpoint_dir(
    save_dir: Path,
    *,
    resume_from: Path | None = None,
    overwrite: bool = False,
    marker_paths: tuple[str, ...] = ("model.pt", "training_state.pt"),
) -> None:
    """在训练启动前校验 checkpoint 目录，避免静默覆盖已训好的权重。"""
    sd = Path(save_dir)
    if sd.exists() and not sd.is_dir():
        raise ValueError(f"--save-dir 需要目录路径而非文件：{sd}")
    if overwrite:
        return
    if resume_from is not None and _same_path(Path(resume_from), sd):
        return
    if any((sd / marker).exists() for marker in marker_paths):
        raise FileExistsError(f"checkpoint already exists in {sd}; pass --overwrite or use --resume-from")


def to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type is None:
        mime_type = "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"
