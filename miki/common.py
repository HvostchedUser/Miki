from __future__ import annotations

import inspect
import json
from typing import Any

MAX_TOOL_OUTPUT = 50_000


def rough_text_tokens(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(ord(char) > 127 for char in text)
    return max(1, (len(text) - non_ascii) // 4 + non_ascii)


def json_default(value: Any) -> str:
    return repr(value)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=json_default)


async def maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def truncate_text(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text.encode("utf-8")) <= limit:
        return text
    marker = f"\n...[truncated to {limit} bytes]"
    available = max(0, limit - len(marker.encode("utf-8")))
    encoded = text.encode("utf-8")[:available]
    truncated = encoded.decode("utf-8", errors="ignore")
    return f"{truncated}{marker}"


def positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0 and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError:
            return None
        return parsed if parsed > 0 else None
    return None
