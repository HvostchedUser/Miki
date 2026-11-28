"""Owned registrations with reversible replacement and explicit isolation."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable

from .tools import Tool

HOOKS = {
    "response": ("before", "after"),
    "generation": ("before", "stream", "after"),
    "tool": ("before", "after"),
    "compact": ("before", "after"),
}
HOOK_NAMES = frozenset(f"{target}.{phase}" for target, phases in HOOKS.items() for phase in phases)
KINDS = frozenset({"tool", "hook", "prompt", "system_prompt", "compactor", "runner"})


@dataclass(frozen=True)
class Registration:
    owner: str
    kind: str
    name: str
    value: Any
    operation: str = "add"
    enabled: bool = True


class Components:
    def __init__(self):
        self._records: list[Registration] = []

    def put(self, record: Registration) -> None:
        if record.kind not in KINDS or not record.owner or not record.name:
            raise ValueError("A registration needs an owner, a known kind, and a name")
        key = (record.owner, record.kind, record.name)
        for index, previous in enumerate(self._records):
            if (previous.owner, previous.kind, previous.name) == key:
                self._records[index] = record
                return
        self._records.append(record)

    def remove_owner(self, owner: str) -> None:
        self._records[:] = [record for record in self._records if record.owner != owner]

    def records(self) -> tuple[Registration, ...]:
        return tuple(self._records)

    @contextmanager
    def transaction(self):
        previous = self._records.copy()
        try:
            yield
        except BaseException:
            self._records[:] = previous
            raise

    def set_enabled(self, owner: str, kind: str, name: str, enabled: bool) -> None:
        for index, record in enumerate(self._records):
            if (record.owner, record.kind, record.name) == (owner, kind, name):
                self._records[index] = replace(record, enabled=bool(enabled))
                return
        raise KeyError((owner, kind, name))

    def selected(self, kind: str) -> dict[str, Registration]:
        records = [record for record in self._records if record.kind == kind and record.enabled]
        restrictions = [set(record.value) for record in records if record.operation == "restrict"]
        selected: dict[str, Registration] = {}
        for record in records:
            if record.operation == "restrict" or any(
                record.owner not in owners for owners in restrictions
            ):
                continue
            # Hooks from different owners compose, even if their names match.
            key = f"{record.owner}:{record.name}" if kind == "hook" else record.name
            if record.operation == "remove":
                if kind == "hook":
                    for selected_key, previous in list(selected.items()):
                        if record.name in {previous.name, selected_key}:
                            selected.pop(selected_key)
                else:
                    selected.pop(key, None)
            else:
                selected[key] = record
        return selected

    def values(self, kind: str):
        return MappingProxyType(
            {name: record.value for name, record in self.selected(kind).items()}
        )

    def describe(self) -> list[dict[str, Any]]:
        active = {id(record) for kind in KINDS for record in self.selected(kind).values()}
        return [
            {
                "owner": r.owner,
                "kind": r.kind,
                "name": r.name,
                "operation": r.operation,
                "enabled": r.enabled,
                "active": id(r) in active,
            }
            for r in self._records
        ]


class ExtensionScope:
    """Public registration API for one extension, including its cleanup."""

    def __init__(self, agent, owner: str):
        self.agent = agent
        self.owner = owner
        self._cleanups: list[Callable] = []
        self.closed = False

    @property
    def session(self):
        return self.agent.session

    @property
    def state(self) -> dict[str, Any]:
        return self.agent.state.setdefault(self.owner, {})

    def _put(self, kind, name, value, operation="add"):
        if self.closed:
            raise RuntimeError(f"Extension scope {self.owner!r} is closed")
        self.agent.components.put(Registration(self.owner, kind, name, value, operation))

    def tool(self, name: str, func: Callable, description: str = "", parameters=None) -> None:
        self._put(
            "tool", name, Tool(name, func, description or inspect.getdoc(func) or "", parameters)
        )

    def hook(self, slot: str, callback: Callable, *, name: str | None = None) -> None:
        if slot not in HOOK_NAMES:
            raise KeyError(
                f"Unknown hook {slot!r}; expected one of: {', '.join(sorted(HOOK_NAMES))}"
            )
        if name is None:
            base = getattr(callback, "__name__", type(callback).__name__)
            names = {
                r.name
                for r in self.agent.components.records()
                if r.owner == self.owner and r.kind == "hook"
            }
            name = base
            suffix = 2
            while f"{slot}/{name}" in names:
                name = f"{base}.{suffix}"
                suffix += 1
        self._put("hook", f"{slot}/{name}", (slot, callback))

    def prompt(self, name: str, text: str) -> None:
        if not name.strip():
            raise ValueError("Prompt block name cannot be empty")
        self._put("prompt", name, text.strip(), "add" if text.strip() else "remove")

    def system_prompt(self, text: str) -> None:
        self._put("system_prompt", "default", text)

    def compactor(self, callback: Callable) -> None:
        self._put("compactor", "default", callback)

    def runner(self, callback: Callable) -> None:
        self._put("runner", "default", callback)

    def remove(self, kind: str, name: str) -> None:
        """Hide a named component until this scope is removed."""
        self._put(kind, name, None, "remove")

    def isolate(self, *kinds: str) -> None:
        """Only this owner's components are eligible, including later additions."""
        for kind in kinds or ("tool", "hook", "prompt", "system_prompt"):
            self._put(kind, "@owners", (self.owner,), "restrict")

    def on_close(self, callback: Callable) -> None:
        """Register sync or async resource cleanup, run in reverse order."""
        self._cleanups.append(callback)

    def record(self, kind: str, data: dict[str, Any]) -> dict[str, Any]:
        return self.session.record(self.owner, kind, data)

    def records(self, kind: str | None = None) -> list[dict[str, Any]]:
        return self.session.records(self.owner, kind)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.agent.components.remove_owner(self.owner)
        errors = []
        for callback in reversed(self._cleanups):
            try:
                result = callback()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                errors.append(exc)
        self._cleanups.clear()
        self.agent.state.pop(self.owner, None)
        if errors:
            raise ExceptionGroup(f"Cleanup failed for {self.owner}", errors)
