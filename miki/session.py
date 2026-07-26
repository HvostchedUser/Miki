from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .common import json_dumps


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
        return list(self._entries)

    def next_id(self) -> int:
        numeric_ids = [entry.get("id") for entry in self._entries if isinstance(entry.get("id"), int)]
        return (max(numeric_ids) + 1) if numeric_ids else len(self._entries)

    def append(self, entry: dict[str, Any]) -> dict[str, Any]:
        stored = dict(entry)
        stored.setdefault("id", self.next_id())
        stored.setdefault("time", time.time())
        self._entries.append(stored)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json_dumps(stored))
            handle.write("\n")
        return stored

    def latest_compact(self) -> dict[str, Any] | None:
        for entry in reversed(self._entries):
            if entry.get("type") == "compact":
                return entry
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
            entry
            for entry in self._entries
            if entry.get("type") != "compact" and int(entry.get("id", 0)) >= boundary
        ]

    def enabled_extensions(self) -> list[str]:
        enabled: list[str] = []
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

    def split_for_compaction(self, keep_last: int = 20) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        active = self.active_entries()
        if len(active) <= 1:
            return [], active
        keep_count = min(max(1, keep_last), len(active) - 1)
        start = len(active) - keep_count
        while start > 0 and active[start].get("type") == "tool":
            start -= 1
        if start > 0 and active[start - 1].get("type") == "assistant" and active[start - 1].get("tool_calls"):
            start -= 1
        return active[:start], active[start:]


def orphan_tool_content(entry: dict[str, Any]) -> str:
    return (
        "[Tool result without matching raw assistant tool call]\n"
        f"name: {entry.get('name')}\n"
        f"args: {json_dumps(entry.get('args', {}))}\n"
        f"result:\n{entry.get('result', '')}"
    )
