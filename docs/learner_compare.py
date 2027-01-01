"""按题目 ID 比较两个或多个评测日志，首个日志为基线。只依赖标准库。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import chain
import json
import math
from pathlib import Path

from learner_scoring import answer_text


def load_results(path: Path) -> list[dict]:
    """让读者可以直接定位错误文件和行号，保留空行之前的真实行号。"""
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("status") not in ("ok", "error"):
                    raise ValueError("结果应为含 status=ok 或 error 的 JSON 对象")
            except ValueError as exc:
                raise ValueError(f"{path} 第 {n} 行：{exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} 没有评测记录")
    return rows


def is_dry_run(rows: Iterable[dict]) -> bool:
    """旧日志没有自检标记。显式写出的标记必须是布尔值。"""
    modes = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("JSONL 每行应为一个对象")
        dry_run, mock = row.get("dry_run", False), row.get("mock", False)
        if not isinstance(dry_run, bool) or not isinstance(mock, bool):
            raise ValueError("dry_run 和 mock 必须为布尔值")
        modes.add(dry_run or mock)
    if len(modes) > 1:
        raise ValueError("不能混合汇总 dry-run/mock 自检与模型评测结果，请分开比较")
    return True in modes


def _index(name: str, rows: list[dict]) -> dict:
    if not rows:
        raise ValueError(f"{name} 没有评测记录")
    index = {}
    for n, row in enumerate(rows, 1):
        key = row.get("id")
        if type(key) not in (int, str) or not str(key).strip():
            raise ValueError(f"{name} 第 {n} 条缺少有效 id，比较时请为每题提供唯一字符串或整数")
        if key in index:
            raise ValueError(f"{name} 出现重复 id {key!r}")
        if row.get("status") not in ("ok", "error"):
            raise ValueError(f"{name} 的 {key!r} 缺少有效 status")
        tags = row.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError(f"{name} 的 {key!r} 的 tags 应为字符串列表")
        limit = row.get("max_tokens")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{name} 的 {key!r} 的 max_tokens 应为正整数")
        temp = row.get("temperature")
        if temp is not None and (type(temp) not in (int, float) or not math.isfinite(temp)):
            raise ValueError(f"{name} 的 {key!r} 的 temperature 应为有限数值")
        index[key] = row
    return index


def _check_alignment(base: dict, other: dict, name: str) -> None:
    if base.keys() != other.keys():
        missing = [key for key in base if key not in other]
        extra = [key for key in other if key not in base]
        raise ValueError(
            f"{name} 与基线的 id 集合不同，缺少 {len(missing)} 题 {missing[:3]}，"
            f"多出 {len(extra)} 题 {extra[:3]}。请使用同一评测集，失败题也需保留。"
        )
    for key, a in base.items():
        b = other[key]
        if answer_text(a.get("reference")) != answer_text(b.get("reference")):
            raise ValueError(f"{name} 的 {key!r} 与基线的 reference 不一致")
        if "tags" in a and "tags" in b:
            if set(a["tags"]) != set(b["tags"]):
                raise ValueError(f"{name} 的 {key!r} 与基线的 tags 不一致")
        # 早期 DocQA 日志未保存题面和协议。只核对双方都有的元数据。
        for field in ("question", "category", "pdf", "evidence_page", "match_mode", "dataset_version", "image_sha256"):
            if field in a and field in b and a[field] != b[field]:
                raise ValueError(f"{name} 的 {key!r} 与基线的 {field} 不一致")


def markdown_cell(value: object) -> str:
    return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def _examples(keys: list) -> str:
    examples = ", ".join(markdown_cell(k) for k in keys[:5])
    return (examples or "—") + (" …" if len(keys) > 5 else "")


def paired_markdown(
    names: list[str], runs: list[list[dict]], hit: Callable[[dict], bool], *,
    allow_budget_change: bool = False,
) -> str:
    """比较有参考答案的题，失败计未命中。另列所有请求的恢复和新增错误。"""
    if len(runs) < 2:
        return ""
    if len(names) != len(runs):
        raise ValueError("每份结果应对应一个列名")
    dry_run = is_dry_run(chain.from_iterable(runs))
    indexed = [_index(name, rows) for name, rows in zip(names, runs)]
    base = indexed[0]
    # 多组比较时基线可能是缺字段的旧日志，仍需核对其余各组之间的预算。
    budgets = {r["max_tokens"] for rows in runs for r in rows if r.get("max_tokens") is not None}
    if len(budgets) > 1 and not allow_budget_change:
        raise ValueError("max_tokens 不一致。仅在研究输出预算时使用 --allow-budget-change")
    if len(budgets) > 1:
        for field in ("model", "model_revision"):
            known = [r[field] for rows in runs for r in rows if r.get(field) is not None]
            if known and any(value != known[0] for value in known):
                raise ValueError(f"输出预算对照需固定 {field}")
    temperatures = {r["temperature"] for rows in runs for r in rows if r.get("temperature") is not None}
    if len(temperatures) > 1:
        raise ValueError("temperature 不一致，请统一采样设置")
    prompt_versions = [
        sorted({str(r["prompt_version"]) for r in rows if r.get("prompt_version") is not None})
        for rows in runs
    ]
    has_prompt_diff = any(prompt_versions) and len({tuple(v) for v in prompt_versions}) > 1
    scored = [key for key, row in base.items() if answer_text(row.get("reference"))]
    base_hits = {k for k in scored if base[k]["status"] == "ok" and hit(base[k])}
    lines = [
        f"以 {markdown_cell(names[0])} 为基线，按 id 配对（核对题号、参考答案及双方均提供的元数据；缺失字段未参与一致性校验）。失败计未命中，未标注题只统计请求状态。",
        "",
        "| 对照 | 有参考答案 | 均命中 | 均未命中 | 新增命中 | 丢失命中 | 命中率差（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    notices: list[str] = []
    if len(budgets) > 1:
        notices.append("**输出预算对照**　`max_tokens` 不同，差异包含截断风险。")
    if has_prompt_diff:
        pv_desc = "；".join(
            f"{markdown_cell(name)}: {', '.join(markdown_cell(v) for v in versions) if versions else '未记录'}"
            for name, versions in zip(names, prompt_versions)
        )
        notices.append(f"**提示词版本对照**　各组 `prompt_version` 不同（{pv_desc}），差异可能来自提示词变化。")
    if notices:
        lines[:0] = [*notices, ""]
    details = []
    for name, other in zip(names[1:], indexed[1:]):
        _check_alignment(base, other, name)
        if dry_run:
            continue
        hits = {k for k in scored if other[k]["status"] == "ok" and hit(other[k])}
        gained = [k for k in scored if k in hits and k not in base_hits]
        lost = [k for k in scored if k in base_hits and k not in hits]
        both = len(base_hits & hits)
        neither = len(scored) - len(base_hits | hits)
        delta = f"{100 * (len(gained) - len(lost)) / len(scored):+.2f}" if scored else "n/a"
        label = markdown_cell(name)
        lines.append(
            f"| {label} | {len(scored)} | {both} | {neither} | {len(gained)} | {len(lost)} | {delta} |"
        )
        recovered = [k for k in base if base[k]["status"] == "error" and other[k]["status"] == "ok"]
        failed = [k for k in base if base[k]["status"] == "ok" and other[k]["status"] == "error"]
        details.append(
            f"- {label} 的变动样例（每类最多 5 条）　新增命中 {_examples(gained)}，"
            f"丢失命中 {_examples(lost)}，请求恢复 {len(recovered)} 条（{_examples(recovered)}），"
            f"新增错误 {len(failed)} 条（{_examples(failed)}）。"
        )
    return "" if dry_run else "\n".join(["", *lines, "", *details, ""])
