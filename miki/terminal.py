from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

from .events import Event, Events
from .tools import ToolResult, parse_tool_arguments

COLOR_ANSWER = "97;1"
COLOR_REASONING = "38;5;213"
COLOR_TOOL_NAME = "36;1"
COLOR_TOOL_DESC = "90"
COLOR_TOOL_KEY = "33;1"
COLOR_TOOL_ARG = "96"
COLOR_STATUS_OK = "32;1"
COLOR_STATUS_BAD = "31;1"
COLOR_HOOK = "33;1"
COLOR_SYNTHETIC = "38;5;214"
COLOR_CONTEXT = "38;5;111"
COLOR_COMPACT = "38;5;178"
COLOR_COMPACT_PROMPT = "38;5;244"
COLOR_COMPACT_TEXT = "38;5;229"
COLOR_STDERR = "31"
SHELL_COMMAND_KEYS = {"command"}
CONTEXT_PREFIX = "Apply the following guidance to the current request. Do not mention this guidance in the response."
LEGACY_CONTEXT_PREFIX = "Additional Code extension context for the next assistant response. Do not answer this note directly."
CONTEXT_PREFIXES = (CONTEXT_PREFIX, LEGACY_CONTEXT_PREFIX)
TOOL_KEY_LINE_RE = re.compile(r"^(\s*(?:-\s*)?[A-Za-z_][A-Za-z0-9_-]*:)(?: (.*))?$")


def use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _format_multiline_value(value: str, indent: str) -> list[str]:
    lines = value.splitlines()
    if not lines:
        return [indent]
    return [indent + line for line in lines]


def _format_named_value(name: str, value: Any, level: int = 0) -> list[str]:
    indent = "  " * level
    if name in SHELL_COMMAND_KEYS and level == 0 and isinstance(value, str):
        return [f"{name}:", f"$ {value}"]
    if isinstance(value, str):
        if "\n" in value:
            return [f"{indent}{name}:", *_format_multiline_value(value, indent + "  ")]
        return [f'{indent}{name}: "{value}"']
    if isinstance(value, list):
        lines = [f"{indent}{name}:"]
        for item in value:
            lines.extend(_format_list_item(item, level))
        return lines
    if isinstance(value, dict):
        lines = [f"{indent}{name}:"]
        for key, child in value.items():
            lines.extend(_format_named_value(str(key), child, level + 1))
        return lines
    return [f"{indent}{name}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}"]


def _format_list_item(value: Any, level: int = 0) -> list[str]:
    indent = "  " * level
    if isinstance(value, dict):
        if not value:
            return [f"{indent}- {{}}"]
        lines: list[str] = []
        first = True
        for key, child in value.items():
            child_lines = _format_named_value(str(key), child, level + 1)
            if first:
                lines.append(f"{indent}- {child_lines[0].lstrip()}")
                lines.extend(child_lines[1:])
                first = False
            else:
                lines.extend(child_lines)
        return lines
    if isinstance(value, str):
        if "\n" in value:
            return [f"{indent}-", *_format_multiline_value(value, indent + "  ")]
        return [f'{indent}- "{value}"']
    if isinstance(value, list):
        lines = [f"{indent}-"]
        for item in value:
            lines.extend(_format_list_item(item, level + 1))
        return lines
    return [f"{indent}- {json.dumps(value, ensure_ascii=False, sort_keys=True)}"]


def _format_argument(name: str, value: Any) -> str:
    return "\n".join(_format_named_value(name, value)) + "\n"


def _json_string_prefix(text: str, start: int) -> tuple[str, int, bool]:
    pos = start + 1
    parts: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == '"':
            return "".join(parts), pos + 1, True
        if char != "\\":
            parts.append(char)
            pos += 1
            continue
        if pos + 1 >= len(text):
            return "".join(parts), pos, False
        esc = text[pos + 1]
        if esc in '"\\/':
            parts.append(esc)
            pos += 2
        elif esc == "b":
            parts.append("\b")
            pos += 2
        elif esc == "f":
            parts.append("\f")
            pos += 2
        elif esc == "n":
            parts.append("\n")
            pos += 2
        elif esc == "r":
            parts.append("\r")
            pos += 2
        elif esc == "t":
            parts.append("\t")
            pos += 2
        elif esc == "u":
            digits = text[pos + 2 : pos + 6]
            if len(digits) < 4 or not re.fullmatch(r"[0-9a-fA-F]{4}", digits):
                return "".join(parts), pos, False
            codepoint = int(digits, 16)
            if 0xD800 <= codepoint <= 0xDBFF:
                pair = text[pos + 6 : pos + 12]
                if len(pair) < 6:
                    return "".join(parts), pos, False
                if pair.startswith("\\u") and re.fullmatch(r"[0-9a-fA-F]{4}", pair[2:]):
                    low = int(pair[2:], 16)
                    if 0xDC00 <= low <= 0xDFFF:
                        codepoint = 0x10000 + ((codepoint - 0xD800) << 10) + low - 0xDC00
                        pos += 6
            parts.append(chr(codepoint) if not 0xD800 <= codepoint <= 0xDFFF else "\ufffd")
            pos += 6
        else:
            parts.append(esc)
            pos += 2
    return "".join(parts), pos, False


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _raw_value_prefix(text: str, start: int) -> tuple[str, int, bool]:
    pos = start
    in_string = False
    escaped = False
    stack: list[str] = []
    while pos < len(text):
        char = text[pos]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            pos += 1
            continue
        if char == '"':
            in_string = True
            pos += 1
            continue
        if char in "[{":
            stack.append("]" if char == "[" else "}")
            pos += 1
            continue
        if stack:
            if char == stack[-1]:
                stack.pop()
            pos += 1
            if not stack:
                return text[start:pos], pos, True
            continue
        if char in ",}":
            return text[start:pos].rstrip(), pos, bool(text[start:pos].strip())
        pos += 1
    return text[start:].rstrip(), len(text), False


def _render_partial_arguments(text: str) -> str:
    pos = _skip_ws(text, 0)
    if pos >= len(text):
        return ""
    if text[pos] != "{":
        return text
    pos += 1
    parts: list[str] = []
    while True:
        pos = _skip_ws(text, pos)
        if pos >= len(text) or text[pos] == "}":
            break
        if text[pos] == ",":
            pos += 1
            continue
        if text[pos] != '"':
            break
        key, pos, key_closed = _json_string_prefix(text, pos)
        if not key_closed:
            break
        pos = _skip_ws(text, pos)
        if pos >= len(text) or text[pos] != ":":
            break
        pos += 1
        pos = _skip_ws(text, pos)
        if pos >= len(text):
            break
        if text[pos] == '"':
            value, pos, value_closed = _json_string_prefix(text, pos)
            pos = _skip_ws(text, pos)
            delimiter = pos < len(text) and text[pos] in ",}"
            if key in SHELL_COMMAND_KEYS:
                rendered = f"{key}:\n$ {value}"
                if value_closed and delimiter and not rendered.endswith("\n"):
                    rendered += "\n"
            else:
                rendered = f'{key}: "{value}'
                if value_closed:
                    rendered += '"'
                if value_closed and delimiter:
                    rendered += "\n"
            parts.append(rendered)
            if not value_closed or not delimiter:
                break
            if text[pos] == "}":
                break
            pos += 1
            continue
        raw, pos, value_closed = _raw_value_prefix(text, pos)
        pos = _skip_ws(text, pos)
        delimiter = pos < len(text) and text[pos] in ",}"
        raw_stripped = raw.strip()
        if raw_stripped.startswith(("[", "{")):
            if value_closed and delimiter:
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    rendered = f"{key}: {raw}"
                    if value_closed and delimiter:
                        rendered += "\n"
                else:
                    rendered = _format_argument(key, parsed)
            else:
                rendered = f"{key}:"
        else:
            rendered = f"{key}: {raw}"
            if value_closed and delimiter:
                rendered += "\n"
        parts.append(rendered)
        if not value_closed or not delimiter:
            break
        if text[pos] == "}":
            break
        pos += 1
    return "".join(parts)


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, dict) and item.get("type") == "image_url":
                parts.append("[image]")
            else:
                parts.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
        return "\n".join(part for part in parts if part)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def context_injections(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> list[dict[str, str]]:
    events: list[dict[str, str]] = []
    for index, message in enumerate(after):
        role = str(message.get("role") or "?")
        new_text = message_text(message)
        if index >= len(before):
            if new_text:
                events.append({"role": role, "content": new_text, "change": "added"})
            continue
        old_text = message_text(before[index])
        if new_text == old_text:
            continue
        if new_text.startswith(old_text):
            added = new_text[len(old_text) :].strip()
            if added:
                events.append({"role": role, "content": added, "change": "appended"})
        elif role == "system":
            events.append(
                {"role": role, "content": "[system prompt replaced]", "change": "replaced"}
            )
        else:
            events.append({"role": role, "content": new_text, "change": "replaced"})
    return events


def _context_title_body(text: str) -> tuple[str, str]:
    stripped = text.strip()
    for prefix in CONTEXT_PREFIXES:
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :].strip()
            break
    if stripped.startswith("## "):
        first, _, rest = stripped.partition("\n")
        return first[3:].strip(), rest.strip()
    return "", stripped


@dataclass
class _ToolPreview:
    name: str = ""
    rendered: str = ""
    arguments: dict[str, Any] | None = None


class TerminalReporter:
    def __init__(self, color: bool = False):
        self.color = color
        self.needs_gap = False
        self.reasoning_open = False
        self.answer_open = False
        self.current_answer_parts: list[str] = []
        self.last_answer_text = ""
        self.tool_call_open = False
        self.tool_call_ends_newline = True
        self.streaming_tool_key = ""
        self._tool_previews: dict[str, _ToolPreview] = {}
        self.current_tool_output_streamed = False
        self.current_tool_output_ends_newline = True
        self.compact_open = False
        self.compact_stream_label = ""

    def events(self, show_hooks: bool = False) -> Events:
        kinds = {
            "text",
            "reasoning",
            "tool_start",
            "tool_call_text",
            "tool_output",
            "tool_result",
            "synthetic_user",
            "context_change",
            "compaction_start",
            "compaction_prompt",
            "compaction_reasoning",
            "compaction_text",
            "compaction_end",
            "notification",
        }
        if show_hooks:
            kinds.add("hook")
        return Events(self, kinds=kinds)

    async def __call__(self, event: Event) -> None:
        from .common import maybe_await

        method = getattr(self, "hook_event" if event.kind == "hook" else event.kind, None)
        if callable(method):
            await maybe_await(method(**event.data))

    def c(self, text: str, code: str) -> str:
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def notice(self, text: str) -> None:
        self._open_block()
        print(text, flush=True)
        self.needs_gap = True

    def text(self, text: str) -> None:
        if self.reasoning_open:
            print()
            self.reasoning_open = False
            self.answer_open = True
            self.current_answer_parts = []
        elif not self.answer_open:
            self._open_block()
            self.answer_open = True
            self.current_answer_parts = []
        print(self.c(text, COLOR_ANSWER), end="", flush=True)
        self.current_answer_parts.append(text)
        if text:
            self.needs_gap = True

    def _open_block(self) -> None:
        had_stream_block = (
            self.reasoning_open or self.answer_open or self.tool_call_open or self.compact_open
        )
        if had_stream_block:
            if self.answer_open:
                self.last_answer_text = "".join(self.current_answer_parts)
                self.current_answer_parts = []
            if not (self.tool_call_open and self.tool_call_ends_newline):
                print()
            self.reasoning_open = False
            self.answer_open = False
            self.tool_call_open = False
            self.streaming_tool_key = ""
            self.compact_open = False
            self.compact_stream_label = ""
        if self.needs_gap and not had_stream_block:
            print()
        self.needs_gap = False

    def reasoning(self, text: str) -> None:
        if not text:
            return
        if not self.reasoning_open:
            self._open_block()
            self.reasoning_open = True
            self.answer_open = False
        print(self.c(text, COLOR_REASONING), end="", flush=True)

    async def hook_event(self, info: dict[str, Any]) -> None:
        self._open_block()
        target = info.get("target", "?")
        phase = info.get("phase", "?")
        hook = info.get("hook", "?")
        reason = str(info.get("reason") or "")
        kind = str(info.get("kind") or "")
        suffix = ""
        if reason or kind:
            parts = [part for part in (reason, kind) if part]
            suffix = f" ({'/'.join(parts)})"
        print(self.c(f"hook {target}.{phase}{suffix}: {hook}", COLOR_HOOK), flush=True)
        self.needs_gap = True

    async def notification(self, info: dict[str, Any]) -> None:
        self._open_block()
        hook = str(info.get("hook") or "extension")
        print(self.c(f"extension notification · {hook}", COLOR_HOOK), flush=True)
        print(str(info.get("text") or ""), flush=True)
        self.needs_gap = True

    async def synthetic_user(self, entry: dict[str, Any]) -> None:
        self._open_block()
        kind = str(entry.get("kind") or "synthetic")
        text = str(entry.get("text") or "")
        print(self.c(f"{kind}: {text}", COLOR_SYNTHETIC), flush=True)
        self.needs_gap = True

    async def context_change(
        self, before: list[dict[str, Any]], after: list[dict[str, Any]]
    ) -> None:
        for injection in context_injections(before, after):
            await self.context_injection(injection)

    async def context_injection(self, entry: dict[str, str]) -> None:
        self._open_block()
        role = str(entry.get("role") or "?")
        title, body = _context_title_body(str(entry.get("content") or ""))
        label = f"context {role}"
        if role == "system" and title:
            print(self.c(f"{label}: {title}", COLOR_CONTEXT), flush=True)
        elif title:
            print(self.c(f"{label}: {title}", COLOR_CONTEXT), flush=True)
            if body:
                print(self.c(body, COLOR_CONTEXT), flush=True)
        else:
            print(self.c(f"{label}: {body}", COLOR_CONTEXT), flush=True)
        self.needs_gap = True

    async def compaction_start(self, info: dict[str, Any]) -> None:
        self._open_block()
        reason = info.get("reason", "?")
        old_count = info.get("old_count", "?")
        keep_count = info.get("keep_count", "?")
        estimated = info.get("estimated_tokens", "?")
        window = info.get("context_window", "?")
        print(self.c(f"compact {reason}", COLOR_COMPACT), flush=True)
        print(
            self.c(
                f"entries: compact {old_count}, keep {keep_count}; context: {estimated}/{window} tokens",
                COLOR_COMPACT_PROMPT,
            ),
            flush=True,
        )
        self.needs_gap = True

    async def compaction_prompt(self, info: dict[str, Any]) -> None:
        self._open_block()
        stage = info.get("stage", "?")
        model = info.get("model", "?")
        print(self.c(f"compact prompt {stage} - {model}", COLOR_COMPACT), flush=True)
        for message in info.get("messages") or []:
            role = str(message.get("role") or "?")
            content = message_text(message)
            print(self.c(f"{role}:", COLOR_COMPACT), flush=True)
            print(self.c(content, COLOR_COMPACT_PROMPT), flush=True)
        self.needs_gap = True

    def _open_compaction_stream(self, label: str) -> None:
        if self.compact_open and self.compact_stream_label == label:
            return
        self._open_block()
        print(self.c(f"compact {label}", COLOR_COMPACT), flush=True)
        self.compact_open = True
        self.compact_stream_label = label

    async def compaction_reasoning(self, text: str) -> None:
        if not text:
            return
        self._open_compaction_stream("reasoning")
        print(self.c(text, COLOR_REASONING), end="", flush=True)
        self.needs_gap = True

    async def compaction_text(self, text: str) -> None:
        if not text:
            return
        self._open_compaction_stream("output")
        print(self.c(text, COLOR_COMPACT_TEXT), end="", flush=True)
        self.needs_gap = True

    async def compaction_end(self, info: dict[str, Any]) -> None:
        self._open_block()
        reason = info.get("reason", "?")
        first_kept = info.get("first_kept", "?")
        summary = str(info.get("summary") or "")
        print(
            self.c(
                f"compact saved {reason}; first_kept={first_kept}; summary={len(summary.encode('utf-8'))} bytes",
                COLOR_COMPACT,
            ),
            flush=True,
        )
        self.needs_gap = True

    def _tool_header(self, name: str, description: str = "") -> str:
        header = self.c("tool ", COLOR_TOOL_KEY) + self.c(name, COLOR_TOOL_NAME)
        if description:
            header += self.c(f" - {description}", COLOR_TOOL_DESC)
        return header

    def _format_tool_arguments(self, args: dict[str, Any]) -> str:
        return "".join(_format_argument(name, value) for name, value in args.items())

    def _print_tool_arguments(self, text: str) -> None:
        if not text:
            return
        if not self.color:
            print(text, end="", flush=True)
            return
        for line in text.splitlines(keepends=True):
            body = line[:-1] if line.endswith("\n") else line
            newline = "\n" if line.endswith("\n") else ""
            match = TOOL_KEY_LINE_RE.match(body)
            if match:
                print(self.c(match.group(1), COLOR_TOOL_KEY), end="")
                value = match.group(2)
                if value is not None:
                    print(" ", end="")
                    print(self.c(value, COLOR_TOOL_ARG), end="")
            else:
                print(self.c(body, COLOR_TOOL_ARG), end="")
            print(newline, end="")
        sys.stdout.flush()

    def final_answer(self, text: str) -> None:
        visible = "".join(self.current_answer_parts) if self.answer_open else self.last_answer_text
        if not text or text == visible:
            return
        self._open_block()
        print(self.c(text, COLOR_ANSWER), flush=True)
        self.last_answer_text = text
        self.needs_gap = True

    async def tool_call_text(self, call: dict[str, Any], preview: dict[str, Any]) -> None:
        call_key = str(call.get("id") or "")
        key = str(preview.get("display_key") or call_key or f"index:{preview.get('index', 0)}")
        state = self._tool_previews.setdefault(key, _ToolPreview())
        if call_key:
            self._tool_previews[call_key] = state
        name = str(preview.get("tool_name") or call.get("function", {}).get("name") or "(unknown)")
        if not self.tool_call_open or self.streaming_tool_key != key or state.name != name:
            self._open_block()
            print(self._tool_header(name, str(preview.get("tool_description") or "")), flush=True)
            self.tool_call_open = True
            self.tool_call_ends_newline = True
            self.streaming_tool_key = key
            state.name = name
        arguments = str(preview.get("arguments") or "")
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            parsed = None
        if parsed is not None and parsed == state.arguments:
            return
        # A complete first chunk can use the normal layout. Once a prefix is
        # visible, keep its layout so later chunks only append new characters.
        rendered = (
            self._format_tool_arguments(parsed)
            if parsed is not None and not state.rendered
            else _render_partial_arguments(arguments)
        )
        state.arguments = parsed
        suffix = (
            rendered[len(state.rendered) :] if rendered.startswith(state.rendered) else rendered
        )
        if suffix:
            self._print_tool_arguments(suffix)
            self.tool_call_ends_newline = suffix.endswith("\n")
        state.rendered = rendered
        self.needs_gap = True

    async def tool_start(self, call: dict[str, Any]) -> None:
        active_preview = (
            self._tool_previews.get(self.streaming_tool_key) if self.tool_call_open else None
        )
        self._open_block()
        name = call.get("function", {}).get("name") or "(unknown)"
        args = parse_tool_arguments(call)
        self.current_tool_output_streamed = False
        self.current_tool_output_ends_newline = True
        preview = self._tool_previews.get(str(call.get("id") or ""))
        if preview is None or preview is not active_preview or preview.name != name:
            print(self._tool_header(str(name)), flush=True)
        if args and (preview is None or preview.arguments != args):
            self._print_tool_arguments(self._format_tool_arguments(args))
        if preview is not None:
            self._tool_previews = {
                key: value for key, value in self._tool_previews.items() if value is not preview
            }
        self.needs_gap = True

    async def tool_output(self, call: dict[str, Any], text: str, stream: str) -> None:
        if not text:
            return
        print(self.c(text, COLOR_STDERR) if stream == "stderr" else text, end="", flush=True)
        self.current_tool_output_streamed = True
        self.current_tool_output_ends_newline = text.endswith("\n")
        self.needs_gap = True

    async def tool_result(self, call: dict[str, Any], result: ToolResult) -> None:
        name = call.get("function", {}).get("name") or "(unknown)"
        if name == "sh":
            meta = result.meta
            status = (
                f"[timed out after {meta['timeout']:g}s]"
                if meta.get("timed_out")
                else f"[exit {meta['exit_code']}]"
                if "exit_code" in meta
                else ""
            )
            if self.current_tool_output_streamed and not self.current_tool_output_ends_newline:
                print(flush=True)
            if status:
                print(
                    self.c(status, COLOR_STATUS_OK if status == "[exit 0]" else COLOR_STATUS_BAD),
                    flush=True,
                )
            self.needs_gap = True
            return
        if result.text:
            print(result.text.rstrip(), flush=True)
        else:
            print("(empty)", flush=True)
        self.needs_gap = True

    def finish(self) -> None:
        if self.reasoning_open or self.answer_open or self.tool_call_open or self.compact_open:
            if self.answer_open:
                self.last_answer_text = "".join(self.current_answer_parts)
                self.current_answer_parts = []
            print()
            self.reasoning_open = False
            self.answer_open = False
            self.tool_call_open = False
            self.streaming_tool_key = ""
            self.compact_open = False
            self.compact_stream_label = ""
        if self.needs_gap:
            print()
        self._tool_previews.clear()
        self.needs_gap = False
        sys.stdout.flush()
