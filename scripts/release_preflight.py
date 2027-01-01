"""发版前复测总入口：分层执行离线 CI、五路线 DocQA 冒烟、单卡 GPU 冒烟与可选真实 API 冒烟，
并在报告中明确区分每一步实际运行的设备（CPU vs CUDA GPU）与覆盖的路线列表。

用法：
    # 1. 日常/PR 离线全检 + 五路线 DocQA 冒烟
    python scripts/release_preflight.py --docqa-smoke

    # 2. 发版前加跑本地单卡 GPU 冒烟并保存结构化 JSON 报告
    python scripts/release_preflight.py --docqa-smoke --gpu-smoke --report output/release_preflight.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DOCQA_ALL_ROUTES = ("full_page", "auto_crop", "real_ocr", "crop_zoom", "ocr_assist")


def _detect_runtime_device() -> dict:
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        return {
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "device": f"cuda:0 ({torch.cuda.get_device_name(0)})" if cuda_ok else "cpu",
        }
    except Exception:
        return {"torch_version": None, "cuda_available": False, "device": "cpu (no torch)"}


def _run_step(name: str, cmd: list[str], *, device_label: str) -> dict:
    t0 = time.perf_counter()
    # Windows 默认可能为 GBK。统一整条 Python 子进程链的输出和管道解码，
    # 外部命令的非 UTF-8 字节只替换在日志中，成败仍由退出码决定。
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, env=env,
                          encoding="utf-8", errors="replace")
    elapsed_s = round(time.perf_counter() - t0, 2)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:]
    return {
        "name": name,
        "device": device_label,
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "status": "pass" if proc.returncode == 0 else "fail",
        "elapsed_s": elapsed_s,
        "tail": "\n".join(tail),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-smoke", action="store_true", help="附加运行本地 GPU MiniLLaVA 保存重载与第 12 章单卡复用冒烟")
    parser.add_argument("--docqa-smoke", action="store_true", help="附加运行 DocQA-Flagship 评测集生成与全部 5 条路线离线 dry-run")
    parser.add_argument("--api-smoke", action="store_true", help="附加运行真实 OpenAI 兼容 API 1 条图文调用冒烟（需配置 OPENAI_BASE_URL/API_KEY）")
    parser.add_argument("--report", type=Path, default=None, help="可选：保存 JSON 复测报告路径")
    args = parser.parse_args()

    try:
        root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, text=True).strip()
        if Path(root).resolve() != ROOT:
            raise ValueError("not the repository root")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    except (OSError, ValueError, subprocess.CalledProcessError):
        revision = dirty = None
    py = sys.executable
    rt = _detect_runtime_device()
    gpu_or_cpu = rt["device"]
    source = {"revision": revision, "dirty": dirty}

    if args.gpu_smoke and not rt["cuda_available"]:
        err_msg = f"--gpu-smoke requires an available CUDA GPU, but detected device={rt['device']}"
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0],
            "runtime": rt, **source,
            "docqa_routes_executed": [],
            "overall": "fail",
            "error": err_msg,
            "steps": [],
        }
        print(f"ERROR: {err_msg}", file=sys.stderr)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 2

    steps: list[tuple[str, list[str], str]] = [
        ("docs_links_and_fences", [py, "scripts/check_docs.py"], "cpu"),
        ("offline_unit_tests", [py, "scripts/run_tests.py"], "cpu"),
        ("git_whitespace_check", ["git", "diff", "--check", "HEAD"], "cpu"),
    ]
    executed_routes: list[str] = []
    if args.docqa_smoke:
        # 同一次复测的五条路线放在一起，重复执行保留上一轮证据。
        run_dir = Path("output/preflight_docqa") / uuid4().hex
        steps.append(("docqa_dataset_build", [py, "docs/projects/docqa_flagship/build_docqa_dataset.py"], "cpu"))
        for route in DOCQA_ALL_ROUTES:
            executed_routes.append(route)
            steps.append(
                (
                    f"docqa_dry_run_{route}",
                    [
                        py,
                        "docs/projects/docqa_flagship/run_docqa_benchmark.py",
                        "--route",
                        route,
                        "--dry-run",
                        "--fail-on-error",
                        "--output",
                        (run_dir / f"{route}.jsonl").as_posix(),
                    ],
                    "cpu",
                )
            )
    if args.gpu_smoke:
        steps.extend(
            [
                (
                    "gpu_minillava_smoke",
                    [
                        py,
                        "docs/chapter11/code/mini_llava.py",
                        "--stage1-epochs",
                        "4",
                        "--stage2-epochs",
                        "10",
                        "--save-dir",
                        "output/preflight_minillava_ckpt",
                        "--overwrite",
                    ],
                    gpu_or_cpu,
                ),
                (
                    "ch12_ddp_single_rank_smoke",
                    [py, "docs/chapter12/code/ddp_minillava_train.py", "--epochs", "4", "--save-dir", "output/preflight_ch12_ckpt", "--overwrite"],
                    gpu_or_cpu,
                ),
                (
                    "ch12_ddp_resume_smoke",
                    [
                        py,
                        "docs/chapter12/code/ddp_minillava_train.py",
                        "--epochs",
                        "2",
                        "--resume-from",
                        "output/preflight_ch12_ckpt",
                        "--save-dir",
                        "output/preflight_ch12_ckpt_resumed",
                        "--overwrite",
                    ],
                    gpu_or_cpu,
                ),
            ]
        )
    if args.api_smoke:
        steps.append(("real_api_smoke", [py, "docs/chapter5/code/openai_compatible_client.py"], "remote-api"))

    results = [_run_step(name, cmd, device_label=dev) for name, cmd, dev in steps]
    failed = [r for r in results if r["status"] != "pass"]
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "runtime": rt, **source,
        "docqa_routes_executed": executed_routes,
        "overall": "pass" if not failed else "fail",
        "steps": results,
    }

    print(f"Runtime detected: python={payload['python']} | device={rt['device']}")
    if executed_routes:
        print(f"DocQA routes executed: {', '.join(executed_routes)}")
    print("| Check | Device | Status | Time (s) |")
    print("| --- | --- | :---: | ---: |")
    for r in results:
        icon = "PASS" if r["status"] == "pass" else "FAIL"
        print(f"| {r['name']} | {r['device']} | {icon} | {r['elapsed_s']} |")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved preflight report: {args.report}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
