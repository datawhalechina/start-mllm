"""第六章与 DocQA 共用的粗粒度判分。仅适用于短答案，不能代替语义评审。"""

from __future__ import annotations

from decimal import Decimal
import json
import re


# 否定词后可能有冒号、引号、Markdown 标记或货币符号。避免把“南非”末字当成否定词。
_NEGATION = (
    r"(?:不是|不为|不等于|(?<![东南西北中])非|(?<![a-z])not|!=)"
    r"""[\s:："'`*（(“‘「『]*(?:[$¥￥]\s*)?"""
)
_DECIMAL = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_NUMBER = re.compile(rf"(?P<negated>{_NEGATION})?(?P<value>{_DECIMAL})", re.I)
_ALTERNATIVE = re.compile(
    r"""[\s*`"']*(?:元|美元|圆)?[\s*`"']*(?:或者|或|\bor\b)[\s*`"']*(?:[$¥￥]\s*)?""",
    re.I,
)
_CONCLUSION = re.compile(r"(?:最终)?答案(?:[是为][：:]?|[：:])|结论[：:]|(?:因此|所以)[，,]?")


def answer_text(value: object) -> str:
    """JSONL 可以直接写数值或对象。数字 0 也是有效的参考答案。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if type(value) in (int, float, dict):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    raise ValueError("答案应为字符串、数值或 JSON 对象")


def _answer_segment(text: str) -> tuple[str, bool]:
    """显式结论优先。没有标记时，最后一行可能只是对数值的注解。"""
    markers = list(_CONCLUSION.finditer(text))
    if markers:
        return text[markers[-1].end():].strip(), True
    return text.splitlines()[-1].strip(), False


def _numeric_hit(text: str, reference: str) -> bool:
    if not re.fullmatch(_DECIMAL, reference):
        return False
    target = Decimal(reference.replace(",", ""))
    matches = list(_NUMBER.finditer(text))
    for left, right in zip(matches, matches[1:]):
        if _ALTERNATIVE.fullmatch(text[left.end():right.start()]):
            a = Decimal(left["value"].replace(",", ""))
            b = Decimal(right["value"].replace(",", ""))
            # 显式给出两个不同候选值，或前项带否定连词（如“不是 13 或 12”），均判为未命中。
            if a != b or left["negated"]:
                return False
    for match in reversed(matches):
        value = Decimal(match["value"].replace(",", ""))
        if match["negated"]:
            if value == target:
                return False
            continue
        return abs(value - target) <= Decimal("0.01")
    return False


def _json_object(text: str) -> dict | None:
    """允许代码围栏和说明文字，多个相互冲突的对象不择优判分。"""
    fences = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, flags=re.I)
    if len(fences) == 1:
        candidate = fences[0]
    elif len(fences) > 1:
        return None
    else:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            return None
        candidate = text[start:end + 1]
    try:
        obj = json.loads(candidate, parse_float=Decimal)
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def _field_matches(value: object, reference: object) -> bool:
    if not isinstance(reference, (str, int, Decimal)) or isinstance(reference, bool):
        return type(value) is type(reference) and value == reference
    if not isinstance(value, (str, int, Decimal)) or isinstance(value, bool):
        return False
    left, right = str(value).strip().lower(), str(reference).strip().lower()
    if left == right:
        return True
    # 允许 58.60 和 58.6 两种写法。保留编号的前导零，不把 "007" 匹配为 "7"。
    if any(not re.fullmatch(_DECIMAL, s) or re.match(r"[+-]?0\d", s) for s in (left, right)):
        return False
    return Decimal(left.replace(",", "")) == Decimal(right.replace(",", ""))


def score_prediction(prediction: object, reference: object, match_mode: str) -> bool:
    """字符串按边界匹配，数值容差 0.01，JSON 按参考顶层字段核对（嵌套对象/数组按原生相等）。"""
    pred, ref = answer_text(prediction), answer_text(reference)
    # Extra08 要求把结果放进 <answer>。输出截断时，推理过程里的候选值不能替代答案。
    if "<answer>" in pred:
        answer, closed, _ = pred.rpartition("<answer>")[2].partition("</answer>")
        pred = answer.strip() if closed else ""
    if not pred or not ref:
        return False
    if match_mode == "json_fields":
        expected, actual = _json_object(ref), _json_object(pred)
        if not expected or actual is None:
            return False
        return all(k in actual and _field_matches(actual[k], v) for k, v in expected.items())

    segment, explicit = _answer_segment(pred)
    if match_mode == "numeric":
        # “候选值 42\n最终答案：无法判断”不可回退到候选值。
        return _numeric_hit(segment if explicit else pred, ref)
    if match_mode == "substring":
        escaped = re.escape(ref)
        cleaned = re.sub(_NEGATION + escaped, " ", segment, flags=re.I)
        return re.search(rf"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])", cleaned, re.I) is not None
    raise ValueError(f"Unknown match_mode: {match_mode}")
