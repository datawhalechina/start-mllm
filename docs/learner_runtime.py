"""示例共用的响应和配置检查，不依赖 SDK。"""
import os


def first_message(response):
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("Model returned no choices.")
    message = getattr(choices[0], "message", None)
    if message is None:
        raise ValueError("Model returned no message.")
    return message


def positive_env_int(name, default, *, maximum=None):
    """未设置或空白使用默认值；其他值必须为范围内的正整数。"""
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be a positive integer.") from None
    if value <= 0 or (maximum is not None and value > maximum):
        limit = f" between 1 and {maximum}" if maximum is not None else " greater than 0"
        raise ValueError(f"{name} must be an integer{limit}.")
    return value


def stream_text(response):
    """逐块给出 (增量文本, 结束原因)，忽略角色块与用量块。"""
    has_text = False
    try:
        for event in response:
            choices = getattr(event, "choices", None)
            if not choices:
                continue
            choice = choices[0]
            text = getattr(getattr(choice, "delta", None), "content", None)
            if text is not None and not isinstance(text, str):
                raise ValueError("Invalid text delta.")
            if text:
                has_text |= bool(text.strip())
                yield text, None
            reason = getattr(choice, "finish_reason", None)
            if reason:
                if not has_text:
                    raise ValueError("Model returned no text answer.")
                if reason not in ("stop", "length"):
                    raise ValueError("Model stopped without a complete text answer.")
                yield "", reason
                return
        raise ValueError("Stream ended before finish_reason.")
    finally:
        close = getattr(response, "close", None)
        if close:
            close()
