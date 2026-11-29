from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

from .common import json_dumps
from .tools import ToolResult, parse_tool_arguments


def resolve_session_path(session: str | os.PathLike[str] | None) -> Path:
    if session is None:
        return Path(".miki/sessions/default.jsonl")
    path = Path(session)
    if path.suffix == ".jsonl" or path.is_absolute() or len(path.parts) > 1:
        return path
    return Path(".miki/sessions") / f"{path.name}.jsonl"


class JsonlSession:
    def __init__(self, path: str | os.PathLike[str], entries: list[dict[str, Any]] | None = None):
        self.path = Path(path)
        self._entries = entries or []
        self._max_id: int | None = None
        self._indexed_count = 0
        self._index_new_ids()

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "JsonlSession":
        session_path = Path(path)
        entries: list[dict[str, Any]] = []
        if session_path.exists():
            with session_path.open("r", encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    entry.setdefault("id", index)
                    entries.append(entry)
        return cls(session_path, entries)

    def entries(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._entries)

    def record(self, owner: str, kind: str, data: dict[str, Any]) -> dict[str, Any]:
        """Append extension data without adding it to model context."""
        if not owner or not kind:
            raise ValueError("Extension records need an owner and kind")
        # Fail before touching memory or disk if the record cannot be persisted.
        json.dumps(data, allow_nan=False)
        return self.append({"type": "record", "owner": owner, "kind": kind, "data": data})

    def records(self, owner: str, kind: str | None = None) -> list[dict[str, Any]]:
        return [
            entry
            for entry in self.entries()
            if entry.get("type") == "record"
            and entry.get("owner") == owner
            and (kind is None or entry.get("kind") == kind)
        ]

    def _index_new_ids(self) -> None:
        count = len(self._entries)
        for index in range(self._indexed_count, count):
            entry_id = self._entries[index].get("id")
            if isinstance(entry_id, int) and (self._max_id is None or entry_id > self._max_id):
                self._max_id = entry_id
        self._indexed_count = count

    def next_id(self) -> int:
        # A session subclass can persist and append entries through its own store.
        if self._indexed_count != len(self._entries):
            self._index_new_ids()
        return self._max_id + 1 if self._max_id is not None else len(self._entries)

    def append(self, entry: dict[str, Any]) -> dict[str, Any]:
        stored = copy.deepcopy(entry)
        stored.setdefault("id", self.next_id())
        stored.setdefault("time", time.time())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json_dumps(stored))
            handle.write("\n")
        self._entries.append(stored)
        self._index_new_ids()
        return copy.deepcopy(stored)

    def append_assistant(
        self,
        assistant: dict[str, Any],
        *,
        tool_calls: list[dict[str, Any]] | None = None,
        invalid_tool_calls: list[dict[str, Any]] | None = None,
        warning: str | None = None,
    ) -> None:
        # Journal only calls that the run accepted for execution.
        entry = {"type": "assistant", "text": assistant["text"], "tool_calls": tool_calls or []}
        if assistant.get("reasoning"):
            entry["reasoning"] = assistant["reasoning"]
        if "provider_state" in assistant:
            entry["provider_state"] = assistant["provider_state"]
        if invalid_tool_calls:
            entry["invalid_tool_calls"] = invalid_tool_calls
        if warning:
            entry["warning"] = warning
        self.append(entry)

    def append_tool_result(self, call: dict[str, Any], result: ToolResult) -> None:
        entry = {
            "type": "tool",
            "tool_call_id": call.get("id"),
            "name": call.get("function", {}).get("name"),
            "args": parse_tool_arguments(call),
            "result": result.text,
            "is_error": result.is_error,
        }
        if result.meta:
            entry["meta"] = result.meta
        self.append(entry)

    def latest_compact(self) -> dict[str, Any] | None:
        for entry in reversed(self._entries):
            if entry.get("type") == "compact":
                return copy.deepcopy(entry)
        return None

    def latest_summary(self) -> str:
        compact = self.latest_compact()
        if not compact:
            return ""
        summary = compact.get("summary", "")
        if isinstance(summary, str):
            return summary
        return json_dumps(summary)

    def compaction_boundary(self) -> int:
        compact = self.latest_compact()
        if not compact:
            return 0
        value = compact.get("first_kept", 0)
        return value if isinstance(value, int) else 0

    def active_entries(self) -> list[dict[str, Any]]:
        boundary = self.compaction_boundary()
        return [
            copy.deepcopy(entry)
            for entry in self._entries
            if entry.get("type") in {"user", "assistant", "tool"}
            and int(entry.get("id", 0)) >= boundary
        ]

    def enabled_extensions(self, defaults: list[str] | None = None) -> list[str]:
        enabled = list(defaults or [])
        for entry in self._entries:
            if entry.get("type") != "extension":
                continue
            path = entry.get("path")
            if not isinstance(path, str):
                continue
            if entry.get("action") == "enable" and path not in enabled:
                enabled.append(path)
            elif entry.get("action") == "disable":
                enabled = [candidate for candidate in enabled if candidate != path]
        return enabled

    def split_for_compaction(
        self, keep_last: int = 20
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        active = self.active_entries()
        if len(active) <= 1:
            return [], active
        keep_count = min(max(1, keep_last), len(active) - 1)
        start = len(active) - keep_count
        while start > 0 and active[start].get("type") == "tool":
            start -= 1
        if (
            start > 0
            and active[start - 1].get("type") == "assistant"
            and active[start - 1].get("tool_calls")
        ):
            start -= 1
        return active[:start], active[start:]


def orphan_tool_content(entry: dict[str, Any]) -> str:
    return (
        "[Tool result without matching raw assistant tool call]\n"
        f"name: {entry.get('name')}\n"
        f"args: {json_dumps(entry.get('args', {}))}\n"
        f"result:\n{entry.get('result', '')}"
    )
