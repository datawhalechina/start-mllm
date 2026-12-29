"""汇总 eval_vlm_dataset.py 输出的 JSONL，便于写报告或做 A/B 对照（仅标准库）。"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import math
import re
import statistics
import sys
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from learner_io import validate_output_paths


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


def _load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


_NEGATION_PREFIX = (
    r"(?:不是|不为|不等于|(?<![东南西北中])非|(?<![a-z])not|!=)"
    r"""[\s"'`*（(“‘「『]*"""
)
_NUMBER_RE = re.compile(
    rf"(?P<negated>{_NEGATION_PREFIX}(?:[$¥￥]\s*)?)?"
    r"(?P<value>[+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def _extract_final_segment(text: str) -> str:
    """提取回答的最终结论片段，降低前文铺垫或否定项造成的误判。"""
    markers = (
        "最终答案：", "最终答案:", "答案是：", "答案是:", "答案为：", "答案为:",
        "答案：", "答案:", "因此，", "因此", "所以，", "所以", "结论：", "结论:",
    )
    best_pos = -1
    best_len = 0
    for marker in markers:
        pos = text.rfind(marker)
        if pos > best_pos:
            best_pos = pos
            best_len = len(marker)
    if best_pos != -1:
        tail = text[best_pos + best_len :].strip()
        if tail:
            return tail
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()


def _extract_json_object(text: str) -> dict | None:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", stripped)
    candidates = [fence.group(1)] if fence else []
    candidates.append(stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _is_dry_run_rows(rows: list[dict]) -> bool:
    """区分自检（dry_run / mock）与真实评测，禁止单文件内混杂，兼容无标记旧日志。"""
    flags = {bool(r.get("dry_run") or r.get("mock")) for r in rows}
    if len(flags) > 1:
        raise ValueError("cannot mix dry-run/mock and model evaluation rows in one summary")
    return flags == {True}


def _json_values_match(pred_val: object, ref_val: object) -> bool:
    ps = str(pred_val).strip().lower()
    rs = str(ref_val).strip().lower()
    if ps == rs:
        return True
    try:
        return abs(Decimal(ps.replace(",", "")) - Decimal(rs.replace(",", ""))) <= Decimal("0.01")
    except InvalidOperation:
        return False


def _rough_ref_hit(row: dict, match_mode: str = "substring") -> bool:
    """按指定规则核验 reference 与 prediction：substring / numeric / json_fields（含格式否定防护）。"""
    ref = (row.get("reference") or "").strip()
    if not ref or row.get("status") != "ok":
        return False
    pred = (row.get("prediction") or "").strip()
    if not pred:
        return False
    if match_mode == "numeric":
        ref_clean = ref.replace(",", "")
        try:
            ref_float = float(ref_clean)
            target = Decimal(ref_clean)
        except (ValueError, InvalidOperation):
            return False
        if not math.isfinite(ref_float):
            return False
        for segment in [_extract_final_segment(pred), *reversed(pred.splitlines())]:
            for match in reversed(list(_NUMBER_RE.finditer(segment))):
                value = Decimal(match["value"].replace(",", ""))
                if match["negated"]:
                    if value == target:
                        return False
                    continue
                return abs(value - target) <= Decimal("0.01")
        return False
    if match_mode == "json_fields":
        ref_obj = _extract_json_object(ref)
        pred_obj = _extract_json_object(pred)
        if ref_obj is None or pred_obj is None:
            return False
        return all(k in pred_obj and _json_values_match(pred_obj[k], v) for k, v in ref_obj.items())
    final_seg = _extract_final_segment(pred)
    escaped = re.escape(ref)
    neg_pattern = re.compile(_NEGATION_PREFIX + escaped, flags=re.IGNORECASE)
    cleaned = neg_pattern.sub(" ", final_seg)
    return re.search(rf"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])", cleaned, flags=re.IGNORECASE) is not None


def summarize(rows: list[dict], *, match_mode: str = "substring") -> dict:
    dry_run = _is_dry_run_rows(rows)
    n = len(rows)
    ok = sum(1 for r in rows if r.get("status") == "ok")
    err = n - ok
    ref_ok = [r for r in rows if (r.get("reference") or "").strip() and r.get("status") == "ok"]
    hits = sum(1 for r in ref_ok if _rough_ref_hit(r, match_mode=match_mode))
    ref_total = sum(1 for r in rows if (r.get("reference") or "").strip())
    ref_den = len(ref_ok)
    hit_rate = (hits / ref_den) if ref_den else None

    times = [
        float(r["elapsed_seconds"])
        for r in rows
        if r.get("status") == "ok" and isinstance(r.get("elapsed_seconds"), (int, float))
    ]
    mean_t = statistics.mean(times) if times else None
    median_t = statistics.median(times) if times else None

    by_tag: dict[str, dict[str, int]] = {}
    for r in rows:
        tags = r.get("tags") or []
        if not isinstance(tags, list):
            continue
        for t in tags:
            if not isinstance(t, str):
                continue
            bucket = by_tag.setdefault(t, {"n": 0, "ok": 0, "ref_ok": 0, "hit": 0})
            bucket["n"] += 1
            if r.get("status") == "ok":
                bucket["ok"] += 1
            if (r.get("reference") or "").strip() and r.get("status") == "ok":
                bucket["ref_ok"] += 1
                if _rough_ref_hit(r, match_mode=match_mode):
                    bucket["hit"] += 1

    return {
        "dry_run": dry_run,
        "n": n,
        "ok": ok,
        "err": err,
        "ref_den": ref_den,
        "ref_total": ref_total,
        "end_to_end_hit_rate": (hits / ref_total) if ref_total else None,
        "rough_hits": hits,
        "rough_hit_rate": hit_rate,
        "latency_mean": mean_t,
        "latency_median": median_t,
        "by_tag": by_tag,
    }


def _format_text_section(label: str, s: dict) -> str:
    title = f"{label} [dry-run 自检]" if s.get("dry_run") else label
    lines = [
        f"=== {title} ===",
        f"样本数: {s['n']}, status=ok: {s['ok']}, status=error: {s['err']}",
    ]
    if s["ref_den"]:
        lines.append(
            f"含 reference 且 ok: {s['ref_den']}, 粗粒度子串命中: {s['rough_hits']} "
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
        lines.append(f"耗时(s): mean={s['latency_mean']:.3f}, median={s['latency_median']:.3f}")
    if s["by_tag"]:
        lines.append("按 tags（在 ok 子集上有 reference 时统计 hit/ref_ok）：")
        for tag in sorted(s["by_tag"]):
            b = s["by_tag"][tag]
            hr = (b["hit"] / b["ref_ok"]) if b["ref_ok"] else None
            hr_s = f"{hr:.1%}" if hr is not None else "n/a"
            lines.append(
                f"  [{tag}] n={b['n']}, ok={b['ok']}, ref_ok={b['ref_ok']}, hit={b['hit']}, hit/ref_ok={hr_s}"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def _format_markdown_table(names: list[str], stats: list[dict]) -> str:
    modes = {bool(s.get("dry_run")) for s in stats}
    if len(modes) > 1:
        raise ValueError("cannot mix dry-run/mock and model evaluation files in --compare")
    dry_run = modes == {True}
    headers = ["指标（dry-run 自检）" if dry_run else "指标", *names]
    rows_out: list[list[str]] = []

    def row(metric: str, cells: list[str]) -> None:
        rows_out.append([metric, *cells])

    row("样本数", [str(s["n"]) for s in stats])
    row("status=ok", [str(s["ok"]) for s in stats])
    row("status=error", [str(s["err"]) for s in stats])
    row("错误率", [f"{s['err'] / s['n']:.1%}" if s["n"] else "n/a" for s in stats])
    if dry_run:
        row("自检判分通过（含 reference 的 ok 行）", [f"{s['rough_hits']}/{s['ref_den']}" for s in stats])
        row("成功参考样本 / 全部参考样本", [f"{s['ref_den']}/{s['ref_total']}" for s in stats])
    else:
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
        help="可多次传入，与主文件并列对比（Markdown 表）",
    )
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

    match_mode = getattr(args, "match_mode", "substring")
    stats_list = [summarize(_load_rows(p), match_mode=match_mode) for p in paths]

    chunks: list[str] = []
    if args.markdown:
        chunks.append(_format_markdown_table(labels, stats_list))
    else:
        for label, st in zip(labels, stats_list):
            chunks.append(_format_text_section(label, st))
        if len(stats_list) > 1:
            chunks.append("--- Markdown（便于粘贴进笔记/报告）---\n")
            chunks.append(_format_markdown_table(labels, stats_list))

    report = "".join(chunks)
    if output_path is not None:
        output_path.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
