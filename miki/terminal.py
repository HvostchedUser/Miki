from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

from .core import RunObserver
from .tools import parse_tool_arguments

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
            parts.append(chr(int(digits, 16)))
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
            parts.append(f"{key}: ")
            break
        pos += 1
        pos = _skip_ws(text, pos)
        if pos >= len(text):
            parts.append(f"{key}:\n$ " if key in SHELL_COMMAND_KEYS else f"{key}: ")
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


def context_injections(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[dict[str, str]]:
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
            events.append({"role": role, "content": "[system prompt replaced]", "change": "replaced"})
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
        self.shown_tool_calls: set[str] = set()
        self.shown_tool_names: dict[str, str] = {}
        self.rendered_tool_args: dict[str, str] = {}
        self.streamed_tool_args: dict[str, dict[str, Any]] = {}
        self.current_tool_output_streamed = False
        self.current_tool_output_ends_newline = True
        self.compact_open = False
        self.compact_stream_label = ""

    def observer(self, show_hooks: bool = False) -> RunObserver:
        return RunObserver(
            on_text=self.text,
            on_reasoning=self.reasoning,
            on_tool_start=self.tool_start,
            on_tool_call_text=self.tool_call_text,
            on_tool_output=self.tool_output,
            on_tool_result=self.tool_result,
            on_synthetic_user=self.synthetic_user,
            on_context_change=self.context_change,
            on_compaction_start=self.compaction_start,
            on_compaction_prompt=self.compaction_prompt,
            on_compaction_reasoning=self.compaction_reasoning,
            on_compaction_text=self.compaction_text,
            on_compaction_end=self.compaction_end,
            on_hook=self.hook_event if show_hooks else None,
            on_notification=self.notification,
        )

    def c(self, text: str, code: str) -> str:
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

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
        had_stream_block = self.reasoning_open or self.answer_open or self.tool_call_open or self.compact_open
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

    async def hook_event(self, event: dict[str, Any]) -> None:
        self._open_block()
        target = event.get("target", "?")
        phase = event.get("phase", "?")
        hook = event.get("hook", "?")
        reason = str(event.get("reason") or "")
        kind = str(event.get("kind") or "")
        suffix = ""
        if reason or kind:
            parts = [part for part in (reason, kind) if part]
            suffix = f" ({'/'.join(parts)})"
        print(self.c(f"hook {target}.{phase}{suffix}: {hook}", COLOR_HOOK), flush=True)
        self.needs_gap = True

    async def notification(self, event: dict[str, Any]) -> None:
        self._open_block()
        hook = str(event.get("hook") or "extension")
        print(self.c(f"extension notification · {hook}", COLOR_HOOK), flush=True)
        print(str(event.get("text") or ""), flush=True)
        self.needs_gap = True

    async def synthetic_user(self, entry: dict[str, Any]) -> None:
        self._open_block()
        kind = str(entry.get("kind") or "synthetic")
        text = str(entry.get("text") or "")
        print(self.c(f"{kind}: {text}", COLOR_SYNTHETIC), flush=True)
        self.needs_gap = True

    async def context_change(self, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> None:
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

    async def compaction_start(self, event: dict[str, Any]) -> None:
        self._open_block()
        reason = event.get("reason", "?")
        old_count = event.get("old_count", "?")
        keep_count = event.get("keep_count", "?")
        estimated = event.get("estimated_tokens", "?")
        window = event.get("context_window", "?")
        print(self.c(f"compact {reason}", COLOR_COMPACT), flush=True)
        print(
            self.c(
                f"entries: compact {old_count}, keep {keep_count}; context: {estimated}/{window} tokens",
                COLOR_COMPACT_PROMPT,
            ),
            flush=True,
        )
        self.needs_gap = True

    async def compaction_prompt(self, event: dict[str, Any]) -> None:
        self._open_block()
        stage = event.get("stage", "?")
        model = event.get("model", "?")
        print(self.c(f"compact prompt {stage} - {model}", COLOR_COMPACT), flush=True)
        for message in event.get("messages") or []:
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

    async def compaction_end(self, event: dict[str, Any]) -> None:
        self._open_block()
        reason = event.get("reason", "?")
        first_kept = event.get("first_kept", "?")
        summary = str(event.get("summary") or "")
        print(
            self.c(
                f"compact saved {reason}; first_kept={first_kept}; summary={len(summary.encode('utf-8'))} bytes",
                COLOR_COMPACT,
            ),
            flush=True,
        )
        self.needs_gap = True

    def _tool_key(self, call: dict[str, Any]) -> str:
        return str(call.get("id") or "")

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

    async def tool_call_text(self, call: dict[str, Any], event: dict[str, Any]) -> None:
        name_delta = str(event.get("name_delta") or "")
        args_text = str(event.get("arguments") or "")
        args_delta = str(event.get("arguments_delta") or "")
        if not name_delta and not args_delta:
            return
        if name_delta and not args_delta and not args_text:
            return
        call_key = self._tool_key(call)
        key = str(event.get("display_key") or call_key or event.get("index") or "")
        if not self.tool_call_open or self.streaming_tool_key != key:
            self._open_block()
            name = str(event.get("tool_name") or call.get("function", {}).get("name") or "(unknown)")
            description = str(event.get("tool_description") or "")
            print(self._tool_header(name, description), flush=True)
            self.tool_call_open = True
            self.streaming_tool_key = key
            self.shown_tool_calls.add(key)
            self.shown_tool_names[key] = name
            self.tool_call_ends_newline = True
        if call_key:
            self.shown_tool_calls.add(call_key)
            self.shown_tool_names.setdefault(call_key, self.shown_tool_names.get(key, ""))
        rendered = _render_partial_arguments(args_text)
        parsed_args = None
        try:
            parsed_args = json.loads(args_text)
        except json.JSONDecodeError:
            parsed_args = None
        if isinstance(parsed_args, dict):
            self.streamed_tool_args[key] = parsed_args
            if call_key:
                self.streamed_tool_args[call_key] = parsed_args
        previous = self.rendered_tool_args.get(key, "")
        if rendered == previous:
            if call_key:
                self.rendered_tool_args[call_key] = rendered
            self.needs_gap = True
            return
        delta = rendered[len(previous) :] if rendered.startswith(previous) else rendered
        if delta:
            self._print_tool_arguments(delta)
            self.tool_call_ends_newline = delta.endswith("\n")
            self.rendered_tool_args[key] = rendered
            if call_key:
                self.rendered_tool_args[call_key] = rendered
        self.needs_gap = True

    async def tool_start(self, call: dict[str, Any]) -> None:
        self._open_block()
        name = call.get("function", {}).get("name") or "(unknown)"
        args = parse_tool_arguments(call)
        self.current_tool_output_streamed = False
        self.current_tool_output_ends_newline = True
        if self._tool_key(call) in self.shown_tool_calls:
            key = self._tool_key(call)
            shown_name = self.shown_tool_names.get(key)
            if shown_name and shown_name != name:
                print(self._tool_header(str(name)), flush=True)
                self.shown_tool_names[key] = str(name)
                self.tool_call_ends_newline = True
            if args and self.streamed_tool_args.get(key) != args:
                if not self.tool_call_ends_newline:
                    print()
                rendered = self._format_tool_arguments(args)
                self._print_tool_arguments(rendered)
                self.rendered_tool_args[key] = rendered
                self.tool_call_ends_newline = rendered.endswith("\n")
            if not self.tool_call_ends_newline:
                print()
                self.tool_call_ends_newline = True
            self.needs_gap = True
            return
        print(self._tool_header(str(name)), flush=True)
        if args:
            self._print_tool_arguments(self._format_tool_arguments(args))
        self.needs_gap = True

    async def tool_output(self, call: dict[str, Any], text: str, stream_name: str) -> None:
        if not text:
            return
        print(self.c(text, COLOR_STDERR) if stream_name == "stderr" else text, end="", flush=True)
        self.current_tool_output_streamed = True
        self.current_tool_output_ends_newline = text.endswith("\n")
        self.needs_gap = True

    def _tool_status(self, result: str) -> str:
        for line in result.splitlines():
            if line.startswith("[exit ") or line.startswith("[timed out "):
                return line
        return ""

    async def tool_result(self, call: dict[str, Any], result: str) -> None:
        name = call.get("function", {}).get("name") or "(unknown)"
        if name == "sh":
            status = self._tool_status(result)
            if self.current_tool_output_streamed and not self.current_tool_output_ends_newline:
                print(flush=True)
            if status:
                print(self.c(status, COLOR_STATUS_OK if status == "[exit 0]" else COLOR_STATUS_BAD), flush=True)
            self.needs_gap = True
            return
        if result:
            print(result.rstrip(), flush=True)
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
