"""汇总 eval_vlm_dataset.py 输出的 JSONL，便于写报告或做 A/B 对照（仅标准库）。"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_compare import is_dry_run, load_results, markdown_cell, paired_markdown
from learner_io import validate_output_paths
from learner_scoring import answer_text, score_prediction


def _try_utf8_stdio() -> None:
    """尽量在 Windows 等环境下用 UTF-8 输出，避免中文表头在终端乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is None:
            continue
        try:
            reconf(encoding="utf-8")
        except (OSError, ValueError, AttributeError):
            pass


def _rough_ref_hit(row: dict, match_mode: str = "substring") -> bool:
    return row.get("status") == "ok" and score_prediction(
        row.get("prediction", ""), row.get("reference", ""), match_mode
    )


def _p95(times: list[float]) -> float | None:
    return sorted(times)[math.ceil(0.95 * len(times)) - 1] if times else None


def _settings(rows: list[dict]) -> dict:
    """旧日志保持可读。混入未知配置时不能把已知值当作整次运行的设置。"""
    result = {}
    for key in ("model", "model_revision", "max_tokens", "temperature", "dataset_sha256", "code_commit"):
        values = [row.get(key) for row in rows]
        known = [value for value in values if value is not None]
        if known and any(value != known[0] for value in known):
            raise ValueError(f"同一文件含多种 {key}，请按配置拆开汇总")
        result[key] = known[0] if known and len(known) == len(rows) else None
    return result


def summarize(rows: list[dict], *, match_mode: str = "substring") -> dict:
    dry_run = is_dry_run(rows)
    n = len(rows)
    ok = ref_total = ref_den = hits = 0
    times = []
    by_tag: dict[str, dict] = {}
    for r in rows:
        succeeded = r.get("status") == "ok"
        labeled = bool(answer_text(r.get("reference")))
        hit = succeeded and labeled and _rough_ref_hit(r, match_mode)
        ok += succeeded
        ref_total += labeled
        ref_den += succeeded and labeled
        hits += hit
        elapsed = r.get("elapsed_seconds")
        timed = succeeded and type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0
        if timed:
            times.append(elapsed)

        tags = r.get("tags") or []
        if not isinstance(tags, list):
            continue
        for t in dict.fromkeys(tag for tag in tags if isinstance(tag, str)):
            bucket = by_tag.setdefault(t, {"n": 0, "ok": 0, "ref_ok": 0, "ref_total": 0, "hit": 0, "times": []})
            bucket["n"] += 1
            bucket["ok"] += succeeded
            bucket["ref_ok"] += succeeded and labeled
            bucket["ref_total"] += labeled
            bucket["hit"] += hit
            if timed:
                bucket["times"].append(elapsed)

    for bucket in by_tag.values():
        valid = bucket.pop("times")
        bucket["err"] = bucket["n"] - bucket["ok"]
        bucket["latency_n"] = len(valid)
        bucket["latency_p95"] = _p95(valid)
    return {
        "settings": _settings(rows),
        "dry_run": dry_run,
        "match_mode": match_mode,
        "n": n,
        "ok": ok,
        "err": n - ok,
        "ref_den": ref_den,
        "ref_total": ref_total,
        "end_to_end_hit_rate": (hits / ref_total) if ref_total else None,
        "rough_hits": hits,
        "rough_hit_rate": (hits / ref_den) if ref_den else None,
        "latency_mean": statistics.mean(times) if times else None,
        "latency_median": statistics.median(times) if times else None,
        "latency_p95": _p95(times),
        "latency_n": len(times),
        "by_tag": by_tag,
    }


def _format_text_section(label: str, s: dict) -> str:
    title = f"{label} [dry-run 自检]" if s.get("dry_run") else label
    lines = [
        f"=== {title} ===",
        f"样本数: {s['n']}, status=ok: {s['ok']}, status=error: {s['err']}",
    ]
    if s["dry_run"]:
        lines.append(f"自检回放参考答案，未调用模型。判分通过 {s['rough_hits']}/{s['ref_den']}（含参考答案的成功行）。")
        return "\n".join(lines) + "\n\n"
    if s["ref_den"]:
        lines.append(
            f"含 reference 且 ok: {s['ref_den']}, 粗粒度命中（{s['match_mode']}）: {s['rough_hits']} "
            f"({s['rough_hit_rate']:.1%})"
        )
    else:
        lines.append("无 reference 或无可评的 ok 行：粗粒度命中率跳过（可只做耗时与错误率）。")
    if s["ref_total"]:
        lines.append(
            f"端到端参考命中（失败计未命中）: {s['rough_hits']}/{s['ref_total']} "
            f"({s['end_to_end_hit_rate']:.1%})"
        )
    if s["latency_mean"] is not None:
        lines.append(
            f"耗时(s): n={s['latency_n']}, mean={s['latency_mean']:.3f}, "
            f"median={s['latency_median']:.3f}, P95={s['latency_p95']:.3f}"
        )
    lines.extend(f"{key}={value if value is not None else '未知'}" for key, value in s["settings"].items())
    lines.extend(_tag_table([label], [s]))
    lines.append("")
    return "\n".join(lines) + "\n"


def _tag_table(names: list[str], stats: list[dict]) -> list[str]:
    tags = sorted({tag for s in stats for tag in s["by_tag"]})
    if not tags:
        return []

    def ratio(b: dict, field: str) -> str:
        n = b[field]
        return f"{b['hit']}/{n} ({b['hit'] / n:.1%})" if n else "n/a"

    out = [
        "",
        "| 标签 | 运行 | 题数 | 失败 | 成功子集命中 | 端到端命中 | 有效计时数 | P95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag in tags:
        for name, s in zip(names, stats):
            b = s["by_tag"].get(tag)
            if b is None:
                continue
            p95 = f"{b['latency_p95']:.3f}" if b["latency_n"] else "n/a"
            out.append(
                f"| {markdown_cell(tag)} | {markdown_cell(name)} | {b['n']} | {b['err']} | "
                f"{ratio(b, 'ref_ok')} | {ratio(b, 'ref_total')} | {b['latency_n']} | {p95} |"
            )
    return out


def _format_markdown_table(names: list[str], stats: list[dict]) -> str:
    dry_run = is_dry_run(stats)
    headers = ["指标（dry-run 自检）" if dry_run else "指标", *map(markdown_cell, names)]
    rows_out: list[list[str]] = []

    def row(metric: str, cells: list[str]) -> None:
        rows_out.append([metric, *cells])

    row("判分规则", [s["match_mode"] for s in stats])
    row("样本数", [str(s["n"]) for s in stats])
    row("status=ok", [str(s["ok"]) for s in stats])
    row("status=error", [str(s["err"]) for s in stats])
    row("错误率", [f"{s['err'] / s['n']:.1%}" if s["n"] else "n/a" for s in stats])
    if dry_run:
        row("自检判分通过（含 reference 的 ok 行）", [f"{s['rough_hits']}/{s['ref_den']}" for s in stats])
        row("成功参考样本 / 全部参考样本", [f"{s['ref_den']}/{s['ref_total']}" for s in stats])
    else:
        for key in stats[0]["settings"]:
            values = [s["settings"][key] for s in stats]
            row(key, [markdown_cell(v) if v is not None else "未知" for v in values])
        row(
            "粗粒度参考命中率（仅含 reference 的 ok 行）",
            [
                f"{s['rough_hit_rate']:.1%}" if s["rough_hit_rate"] is not None else "n/a"
                for s in stats
            ],
        )
        row("成功参考样本 / 全部参考样本", [f"{s['ref_den']}/{s['ref_total']}" for s in stats])
        row(
            "端到端参考命中率（失败计未命中）",
            [f"{s['end_to_end_hit_rate']:.1%}" if s["end_to_end_hit_rate"] is not None else "n/a" for s in stats],
        )
        row("有耗时记录的成功样本", [str(s["latency_n"]) for s in stats])
        row(
            "P95 耗时(s)",
            [f"{s['latency_p95']:.3f}" if s["latency_p95"] is not None else "n/a" for s in stats],
        )
        row(
            "平均耗时(s)",
            [f"{s['latency_mean']:.3f}" if s["latency_mean"] is not None else "n/a" for s in stats],
        )

    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows_out:
        out.append("| " + " | ".join(r) + " |")
    if not dry_run:
        out.extend(_tag_table(names, stats))
    return "\n".join(out) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="汇总 eval_results.jsonl：错误率、粗粒度 reference 命中、耗时、按 tags 分桶。",
    )
    p.add_argument("input", type=str, help="eval_vlm_dataset.py 输出的 JSONL")
    p.add_argument(
        "--compare",
        "-c",
        action="append",
        default=[],
        help="可多次传入，同一评测集按唯一 id 与主文件配对（Markdown 表）",
    )
    p.add_argument("--allow-budget-change", action="store_true", help="显式比较不同 max_tokens 预算")
    p.add_argument(
        "--markdown",
        action="store_true",
        help="只输出 Markdown 表（单文件为一列，多文件为多列对比）",
    )
    p.add_argument(
        "--label",
        action="append",
        default=[],
        help="与每个输入文件对应的列名（顺序与 input + --compare 一致）",
    )
    p.add_argument(
        "--match-mode",
        choices=("substring", "numeric", "json_fields"),
        default="substring",
        help="参考答案核验方式：substring（默认子串）/ numeric（数值提取）/ json_fields（JSON 字段匹配）",
    )
    p.add_argument(
        "--write",
        "-w",
        type=str,
        default="",
        metavar="PATH",
        help="将本次终端应输出的全文写入 UTF-8 文件（便于 Windows 下用编辑器查看）",
    )
    return p.parse_args()


def _validate_output_path(input_paths: list[Path], output_path: Path) -> None:
    """拒绝覆盖任一输入结果，包括符号链接与硬链接别名。"""
    validate_output_paths(input_paths, output_path, overwrite=True, flag_name="--write")


def main() -> None:
    _try_utf8_stdio()
    args = parse_args()
    paths = [Path(args.input).expanduser().resolve(), *[Path(p).expanduser().resolve() for p in args.compare]]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

    out_path = (args.write or "").strip()
    output_path = Path(out_path).expanduser().resolve() if out_path else None
    if output_path is not None:
        _validate_output_path(paths, output_path)

    labels = list(args.label)
    default_labels = [path.stem for path in paths]
    if len(labels) < len(paths):
        labels = labels + default_labels[len(labels) :]
    labels = labels[: len(paths)]
    if len(set(labels)) < len(labels):
        labels = [f"{i} · {label}" for i, label in enumerate(labels, 1)]

    match_mode = getattr(args, "match_mode", "substring")
    try:
        runs = [load_results(p) for p in paths]
        stats_list = [summarize(rows, match_mode=match_mode) for rows in runs]
        paired = paired_markdown(
            labels, runs, lambda r: _rough_ref_hit(r, match_mode),
            allow_budget_change=args.allow_budget_change,
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(f"评测日志有误：{exc}") from exc

    chunks: list[str] = []
    if args.markdown:
        chunks.append(_format_markdown_table(labels, stats_list))
    else:
        for label, st in zip(labels, stats_list):
            chunks.append(_format_text_section(label, st))
        if len(stats_list) > 1:
            chunks.append("--- Markdown（便于粘贴进笔记/报告）---\n")
            chunks.append(_format_markdown_table(labels, stats_list))

    report = "".join(chunks) + paired
    if output_path is not None:
        output_path.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
