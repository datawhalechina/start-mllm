import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_io import to_data_url, validate_output_paths
from learner_scoring import answer_text

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:
        return False

load_dotenv()


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("max_tokens must be a positive integer.") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("max_tokens must be a positive integer.")
    return value




def _resolve_image_path(raw: str, *, dataset_path: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = dataset_path.parent / p
    return p


def _validate_image_output_path(dataset_path: Path, output_path: Path) -> None:
    """输出也不能覆盖 JSONL 引用的源图片，包含符号链接与硬链接别名。"""
    with dataset_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            raw = json.loads(line).get("image", "")
            if raw:
                image_path = _resolve_image_path(raw, dataset_path=dataset_path)
                validate_output_paths(
                    [image_path],
                    output_path,
                    overwrite=True,
                    flag_name="--output",
                    input_label=f"第 {lineno} 行输入图片",
                )


def _ensure_dataset_images_exist(dataset_path: Path, *, preview: bool = False) -> int:
    """在发请求前检查 JSONL 非空及引用的图片是否存在，避免跑到一半才 FileNotFound。"""
    base = dataset_path.parent
    count = 0
    with dataset_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            count += 1
            if preview and (not isinstance(sample, dict) or
                            not all(isinstance(sample.get(k), str) and sample[k].strip()
                                    for k in ("image", "question"))):
                raise ValueError(f"line {lineno}: image 和 question 必须是非空字符串")
            raw = sample.get("image", "")
            if not raw:
                continue
            path = _resolve_image_path(raw, dataset_path=dataset_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"line {lineno}: image not found: {path} "
                    f"(run create_placeholder_images.py under {base}, or update JSONL paths)"
                )
    if not count:
        raise ValueError("数据集没有题目，请检查 JSONL 文件")
    return count


def _preview(args: argparse.Namespace, count: int) -> None:
    """核对实测目的地和题数，不发送图片，不展示凭证、URL 路径或查询参数。"""
    try:
        url = urlsplit(args.base_url)
        host, port = url.hostname, url.port
        if url.scheme not in ("http", "https") or not host:
            raise ValueError
    except ValueError:
        raise SystemExit("请检查 OPENAI_BASE_URL 的协议、主机和端口") from None
    if ":" in host:
        host = f"[{host}]"
    target = f"{url.scheme}://{host}" + (f":{port}" if port is not None else "")
    key = "已设置" if args.api_key and args.api_key != "EMPTY" else "未设置或为 EMPTY"
    print(f"预检（未发请求）  目标主机 {target}  模型 {args.model}  密钥 {key}  题数 {count}")
    if not args.model or args.model == "your-vlm" or args.base_url == "http://127.0.0.1:8000/v1":
        print("请核对默认地址或占位模型名。第六章不会自动读取第五章子目录的 .env。")


def _resolve_path_arg(raw: str) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    return p


def _validate_output_path(dataset_path: Path, output_path: Path) -> None:
    """在任何 API 请求或写入之前拒绝覆盖输入，包括符号链接和硬链接。"""
    validate_output_paths([dataset_path], output_path, overwrite=True, flag_name="--output", require_parent_dir=True)


def parse_args() -> argparse.Namespace:
    env = os.environ
    parser = argparse.ArgumentParser(
        description="对 JSONL 评测集批量调用 OpenAI 兼容多模态接口，写出 eval_results.jsonl。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "跑通后可用同目录 summarize_eval_results.py 汇总结果；"
            "未接 API 时可先用 sample_eval_results_output.jsonl 试汇总脚本。"
        ),
    )
    parser.add_argument(
        "--dataset",
        "-d",
        default=env.get("DATASET_PATH", "sample_eval_dataset.jsonl"),
        help="评测 JSONL 路径（默认环境变量 DATASET_PATH 或 sample_eval_dataset.jsonl）",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="实测默认读 OUTPUT_PATH 或写 eval_results.jsonl，自检默认单独写 eval_results_dry_run.jsonl",
    )
    parser.add_argument(
        "--base-url",
        default=env.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI 兼容 API 根地址",
    )
    parser.add_argument(
        "--api-key",
        default=env.get("OPENAI_API_KEY", "EMPTY"),
        help="API Key（默认读环境变量 OPENAI_API_KEY）",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=env.get("MODEL_ID", "your-vlm"),
        help="模型名（默认环境变量 MODEL_ID）",
    )
    parser.add_argument("--model-revision", help="记录服务端实际权重版本（需自行向服务端确认）")
    parser.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=env.get("EVAL_MAX_TOKENS", "256"),
        help="每条请求 max_tokens（默认 256 或环境变量 EVAL_MAX_TOKENS）",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-config",
        action="store_true",
        help="检查目标主机、模型、密钥设置状态、题数和图片路径，不发请求或写日志",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="离线自检：校验数据集、图片编码与写入流程，回放 reference（默认写 eval_results_dry_run.jsonl）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在的输出文件",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="任一样本请求失败时以退出码 1 结束（--dry-run 默认开启）",
    )
    return parser.parse_args()


def _code_commit() -> str | None:
    root = _DOCS.parent
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> None:
    args = parse_args()
    dry_run = bool(getattr(args, "dry_run", False))
    overwrite = bool(getattr(args, "overwrite", False))
    fail_on_error = bool(getattr(args, "fail_on_error", False))
    model_name = getattr(args, "model", "your-vlm")

    raw_output = args.output
    if raw_output is None:
        # .env.example 的 OUTPUT_PATH 指向实测文件，自检不能隐式复用它。
        raw_output = "eval_results_dry_run.jsonl" if dry_run else os.getenv("OUTPUT_PATH") or "eval_results.jsonl"

    dataset_path = _resolve_path_arg(args.dataset)
    output_path = _resolve_path_arg(raw_output)

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if getattr(args, "check_config", False):
        _preview(args, _ensure_dataset_images_exist(dataset_path, preview=True))
        return

    _validate_output_path(dataset_path, output_path)
    _ensure_dataset_images_exist(dataset_path)
    _validate_image_output_path(dataset_path, output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"输出文件已存在：{output_path}；请换一个 --output 或显式传入 --overwrite")

    client = None
    if not dry_run:
        from openai import OpenAI

        client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    # 按行保存，保留失败请求的条件。接口地址和密钥不属于实验元数据。
    run = {
        "model_revision": args.model_revision if not dry_run else None,
        "code_commit": _code_commit(),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "max_tokens": args.max_tokens if not dry_run else None,
        "temperature": 0.0 if not dry_run else None,
    }
    results = []

    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            start = time.perf_counter()
            result = {
                **run,
                "id": sample.get("id", ""),
                "dry_run": dry_run,
                "model": "dry_run" if dry_run else model_name,
                "question": sample.get("question", ""),
                "reference": sample.get("reference", ""),
                "tags": sample.get("tags", []),
            }
            try:
                data_url = to_data_url(str(_resolve_image_path(sample["image"], dataset_path=dataset_path)))
                # 对实际发送的图像数据 URL 做摘要，不在日志中保存图片内容或本机路径。
                result["image_sha256"] = hashlib.sha256(data_url.encode("ascii")).hexdigest()
                if dry_run:
                    answer = answer_text(sample.get("reference")) or "DRY_RUN_OK"
                else:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": sample["question"]},
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                ],
                            }
                        ],
                        max_tokens=run["max_tokens"],
                        temperature=run["temperature"],
                    )
                    if not response.choices:
                        raise ValueError("Model returned no choices.")
                    answer = response.choices[0].message.content
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Model returned no text answer.")
                    result["finish_reason"] = getattr(response.choices[0], "finish_reason", None)
                result["prediction"] = answer
                result["status"] = "ok"
            except Exception as exc:
                result["prediction"] = ""
                result["status"] = "error"
                result["error"] = str(exc)
            result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
            results.append(result)

    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    errors = sum(r.get("status") != "ok" for r in results)
    print(f"Saved {len(results)} results to {output_path}")
    print(f"请求汇总  成功 {len(results) - errors}  失败 {errors}（尚未判分，下一步运行 summarize_eval_results.py）")
    if (fail_on_error or dry_run) and errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
