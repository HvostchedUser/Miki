from __future__ import annotations

import base64
import inspect
import json
import mimetypes
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .common import json_dumps, maybe_await, truncate_text

INVALID_TOOL_ARGUMENTS_KEY = "_miki_invalid_tool_call"
INVALID_TOOL_ARGUMENTS_EXCERPT = 2_000


@dataclass
class ToolResult:
    text: str
    is_error: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    func: Callable[..., Any]
    description: str = ""
    parameters: dict[str, Any] | None = None

    async def __call__(self, **kwargs: Any) -> Any:
        return await maybe_await(self.func(**kwargs))


def schema_for_type(annotation: Any) -> dict[str, Any]:
    if annotation in (int, "int"):
        return {"type": "integer"}
    if annotation in (float, "float"):
        return {"type": "number"}
    if annotation in (bool, "bool"):
        return {"type": "boolean"}
    if annotation in (list, "list"):
        return {"type": "array"}
    return {"type": "string"}


def as_tool(name: str, value: Tool | Callable[..., Any]) -> Tool:
    if isinstance(value, Tool):
        return value
    return Tool(
        name=name,
        func=value,
        description=inspect.getdoc(value) or "",
    )


def normalize_tool_result(
    value: Any, is_error: bool = False, meta: dict[str, Any] | None = None
) -> ToolResult:
    if isinstance(value, ToolResult):
        return ToolResult(
            text=truncate_text(str(value.text)),
            is_error=bool(value.is_error),
            meta=dict(value.meta),
        )
    text = value if isinstance(value, str) else json_dumps(value)
    return ToolResult(text=truncate_text(str(text)), is_error=is_error, meta=dict(meta or {}))


def tool_parameters(tool: Tool) -> dict[str, Any]:
    if tool.parameters:
        return tool.parameters
    signature = inspect.signature(tool.func)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, parameter in signature.parameters.items():
        if name in ("on_output", "tool_context"):
            continue
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        schema = schema_for_type(parameter.annotation)
        if parameter.default is not inspect.Signature.empty:
            schema["default"] = parameter.default
        else:
            required.append(name)
        properties[name] = schema
    return {"type": "object", "properties": properties, "required": required}


def accepts_on_output(func: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    if "on_output" in signature.parameters:
        return True
    return any(
        parameter.kind == parameter.VAR_KEYWORD for parameter in signature.parameters.values()
    )


def accepts_tool_context(func: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return "tool_context" in signature.parameters


def tool_schema(name: str, value: Tool | Callable[..., Any]) -> dict[str, Any]:
    tool = as_tool(name, value)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or f"Run {tool.name}.",
            "parameters": tool_parameters(tool),
        },
    }


def data_url_for_image(path: str | os.PathLike[str]) -> str:
    image_path = Path(path)
    mime_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def user_content(
    text: str,
    images: list[str] | None = None,
    detail: str | None = None,
) -> str | list[dict[str, Any]]:
    if not images:
        return text
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for image in images:
        try:
            url = data_url_for_image(image)
            image_url = {"url": url}
            if detail in ("auto", "low", "high"):
                image_url["detail"] = detail
            content.append({"type": "image_url", "image_url": image_url})
        except OSError as exc:
            content.append({"type": "text", "text": f"[Image unavailable: {image}: {exc}]"})
    return content


def raw_tool_arguments(call: dict[str, Any]) -> str:
    raw = call.get("function", {}).get("arguments") or "{}"
    return raw if isinstance(raw, str) else json_dumps(raw)


def parse_tool_arguments_strict(call: dict[str, Any]) -> dict[str, Any]:
    raw = raw_tool_arguments(call)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON tool arguments: {exc.msg} at char {exc.pos}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"invalid JSON tool arguments: expected object, got {type(parsed).__name__}"
        )
    return parsed


def parse_tool_arguments_prefix(call: dict[str, Any]) -> dict[str, Any] | None:
    raw = raw_tool_arguments(call)
    try:
        parsed, end = json.JSONDecoder().raw_decode(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if not raw[end:].strip():
        return None
    return parsed


def parse_tool_arguments(call: dict[str, Any]) -> dict[str, Any]:
    try:
        return parse_tool_arguments_strict(call)
    except ValueError:
        return {}


def sanitize_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    raw = function.get("arguments", "{}")
    raw = raw if isinstance(raw, str) else json_dumps(raw)
    sanitized = {
        "id": str(call.get("id") or ""),
        "type": str(call.get("type") or "function"),
        "function": {
            "name": str(function.get("name") or ""),
            "arguments": raw,
        },
    }
    try:
        parse_tool_arguments_strict(sanitized)
    except ValueError as exc:
        prefix = parse_tool_arguments_prefix(sanitized)
        if prefix is not None:
            sanitized["function"]["arguments"] = json_dumps(prefix)
        else:
            sanitized["function"]["arguments"] = json_dumps(
                {
                    INVALID_TOOL_ARGUMENTS_KEY: True,
                    "error": str(exc),
                    "raw_bytes": len(raw.encode("utf-8", errors="ignore")),
                    "raw_excerpt": truncate_text(raw, INVALID_TOOL_ARGUMENTS_EXCERPT),
                }
            )
    return sanitized


def invalid_tool_arguments_error(call: dict[str, Any]) -> str:
    args = parse_tool_arguments(call)
    if not args.get(INVALID_TOOL_ARGUMENTS_KEY):
        return ""
    return str(args.get("error") or "invalid JSON tool arguments")
