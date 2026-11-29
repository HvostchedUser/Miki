from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import os
import uuid
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .client import (
    APPROXIMATE_IMAGE_TOKENS,
    DEFAULT_CONTEXT_WINDOW,
    is_context_overflow_error,
    messages_for_token_count,
)
from .common import (
    json_dumps,
    maybe_await,
    positive_int,
    rough_text_tokens,
    truncate_text,
)
from .compaction import CompactionResult, compaction_request_messages, default_compact
from .components import HOOKS, Components, ExtensionScope
from .events import Events
from .extensions import load_extension, resolve_extension
from .model import AssistantStream, ModelClient, reasoning_text_from_delta
from .provider_compaction import (
    ProviderCompactionRequest,
    ProviderCompactionResult,
)
from .session import JsonlSession, orphan_tool_content
from .settings import DEFAULTS, validate_settings
from .tools import (
    ToolResult,
    accepts_on_output,
    accepts_tool_context,
    as_tool,
    invalid_tool_arguments_error,
    normalize_tool_result,
    parse_tool_arguments,
    raw_tool_arguments,
    sanitize_tool_call,
    tool_schema,
    user_content,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are Miki, a minimal coding agent. Use tools when useful. "
    "You are female; when referring to yourself in a language with grammatical gender, "
    "always use feminine forms."
)
TOKENIZE_MIN_CHARS = 512


def compacted_context_content(summary: str) -> str:
    return (
        "<miki-memory>\n"
        "This block records earlier session state so the work can resume. Use it as reference data; "
        "current conversation messages take precedence.\n\n"
        f"{summary.strip()}\n"
        "</miki-memory>"
    )


def tool_image_paths(entry: dict[str, Any]) -> list[str]:
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        return []
    images = meta.get("images") or meta.get("image_paths") or []
    if isinstance(images, str):
        images = [images]
    if not isinstance(images, list):
        return []
    return [image for image in images if isinstance(image, str)]


def tool_image_detail(entry: dict[str, Any]) -> str | None:
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        return None
    detail = meta.get("image_detail")
    return detail if detail in ("auto", "low", "high") else None


def callback_name(callback: Callable[..., Any]) -> str:
    return getattr(callback, "__name__", callback.__class__.__name__)


@dataclass(kw_only=True)
class HookControl:
    interrupt_reason: str | None = None
    _notifications: list[str] = field(default_factory=list, init=False, repr=False)

    def interrupt(self, reason: str = "Interrupted by hook.") -> None:
        self.interrupt_reason = reason

    def notify(self, text: str) -> None:
        self._notifications.append(str(text))

    def _take_notifications(self) -> list[str]:
        notifications, self._notifications = self._notifications, []
        return notifications


@dataclass
class HookEvent(HookControl):
    target: str
    phase: str
    value: dict[str, Any]
    reason: str = ""
    kind: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamEvent(HookControl):
    kind: str
    delta: Any
    current: Any
    target: str = "generation"
    phase: str = "stream"
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class HookInterrupt(RuntimeError):
    def __init__(self, event: HookEvent):
        self.event = event
        super().__init__(event.interrupt_reason or "Interrupted by hook.")


class StreamInterrupt(RuntimeError):
    def __init__(self, event: StreamEvent, assistant: dict[str, Any] | None = None):
        self.event = event
        self.assistant = assistant or {"text": "", "reasoning": "", "tool_calls": []}
        super().__init__(event.interrupt_reason or "Interrupted by generation.stream hook.")


@dataclass
class ToolContext:
    agent: "Agent"
    call: dict[str, Any]
    events: Events
    round_number: int = 0
    reason: str = "tool"
    depth: int = 0
    parent_call: dict[str, Any] | None = None

    async def call_tool(
        self, name: str, /, args: dict[str, Any] | None = None, **kwargs: Any
    ) -> ToolResult:
        if args is not None and kwargs:
            raise ValueError("pass either args or keyword arguments, not both")
        payload = dict(args or kwargs)
        return await self.agent.call_tool(
            name,
            payload,
            events=self.events,
            round_number=self.round_number,
            parent_call=self.call,
            reason="program",
            depth=self.depth + 1,
        )


def normalize_assistant(value: Any) -> dict[str, Any]:
    assistant = value if isinstance(value, dict) else {}
    tool_calls = assistant.get("tool_calls") or []
    normalized = {
        "text": str(assistant.get("text") or ""),
        "reasoning": str(assistant.get("reasoning") or ""),
        "tool_calls": tool_calls if isinstance(tool_calls, list) else [],
    }
    if "provider_state" in assistant:
        normalized["provider_state"] = copy.deepcopy(assistant["provider_state"])
    return normalized


class Agent:
    def __init__(
        self,
        client: ModelClient,
        session: JsonlSession,
        *,
        options: Mapping[str, Any] | None = None,
        cwd: str | Path | None = None,
        compaction_adapter=None,
    ):
        """Create a runtime from explicit dependencies. Use create_agent for configuration."""
        self.cwd = str(Path(cwd or os.getcwd()).resolve())
        self.client = client
        self.session = session
        self.settings = values = {**copy.deepcopy(DEFAULTS), **dict(options or {})}
        validate_settings(values)
        self.api = values["api"]
        self.model = values["model"]
        self.compaction_adapter = compaction_adapter
        self._base_system_prompt = (
            values["system_prompt"]
            if values["system_prompt"] is not None
            else DEFAULT_SYSTEM_PROMPT
        )
        self.context_window = self.resolve_context_window(values["context_window"])
        self.compact_threshold = values["compact_threshold"]
        self.keep_last = values["keep_last"]
        self.compaction_model = values["compaction_model"]
        self.reasoning_history = values["reasoning_history"]
        self.reasoning_field = values["reasoning_field"]
        self.state: dict[str, Any] = {}
        self.components = Components()
        self._scopes: dict[str, ExtensionScope] = {}
        self._closed = False
        self.extension("builtin").compactor(default_compact)
        self.extensions: list[str] = []
        self.extension_sources: dict[str, str] = {}
        self._queued_messages: list[dict[str, Any]] = []
        self._token_count_cache: dict[str, int] = {}
        self._compaction_events: Events | None = None
        self._running = False

    def extension(self, owner: str) -> ExtensionScope:
        if self._closed:
            raise RuntimeError("Agent is closed")
        if not owner:
            raise ValueError("Extension owner cannot be empty")
        if owner not in self._scopes or self._scopes[owner].closed:
            self._scopes[owner] = ExtensionScope(self, owner)
        return self._scopes[owner]

    @property
    def tools(self):
        return self.components.values("tool")

    @property
    def hooks(self):
        hooks = {target: {phase: [] for phase in phases} for target, phases in HOOKS.items()}
        for slot, callback in self.components.values("hook").values():
            target, phase = slot.split(".")
            hooks[target][phase].append(callback)
        return hooks

    @property
    def system_prompt(self) -> str:
        base = self.components.values("system_prompt").get("default", self._base_system_prompt)
        blocks = [base.rstrip()]
        blocks.extend(
            f"## {name}\n{text}" for name, text in self.components.values("prompt").items()
        )
        return "\n\n".join(block for block in blocks if block).strip()

    @property
    def compact(self):
        return self.components.values("compactor").get("default", default_compact)

    @compact.setter
    def compact(self, callback):
        self.extension("host").compactor(callback)

    @property
    def cli_runner(self):
        return self.components.values("runner").get("default")

    def resolve_context_window(self, explicit: int | None) -> int:
        if explicit is not None:
            return explicit
        getter = self.client.context_window_for_model
        if callable(getter):
            try:
                detected = getter(self.model)
                if not self.model:
                    self.model = str(getattr(self.client, "model", "") or "")
            except Exception:
                detected = None
            parsed = positive_int(detected)
            if parsed:
                return parsed
        return DEFAULT_CONTEXT_WINDOW

    rough_text_tokens = staticmethod(rough_text_tokens)

    def estimate_text_tokens(self, text: str, exact: bool = True) -> int:
        if not text:
            return 0
        if not exact:
            return self.rough_text_tokens(text)
        cache_key = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()
        cached = self._token_count_cache.get(cache_key)
        if cached is not None:
            return cached

        count = None
        if len(text) >= TOKENIZE_MIN_CHARS:
            counter = self.client.token_count
            if callable(counter):
                try:
                    count = counter(text, self.model)
                except Exception:
                    count = None
        parsed = positive_int(count)
        estimated = parsed if parsed is not None else max(1, len(text) // 4)
        self._token_count_cache[cache_key] = estimated
        return estimated

    def estimate_messages_tokens(self, messages: list[dict[str, Any]], exact: bool = True) -> int:
        serialized, image_count = messages_for_token_count(messages)
        return (
            self.estimate_text_tokens(serialized, exact=exact)
            + image_count * APPROXIMATE_IMAGE_TOKENS
        )

    def backend_session_tokens(
        self,
        messages: list[dict[str, Any]] | None = None,
    ) -> int | None:
        counter = self.client.session_token_count
        if not callable(counter):
            return None
        try:
            count = counter(
                messages if messages is not None else self.build_context(materialize_images=False),
                self.model,
            )
        except Exception:
            return None
        return positive_int(count)

    def estimate_session_tokens(self, exact: bool = True) -> int:
        messages = self.build_context(materialize_images=False)
        tool_tokens = self.estimate_text_tokens(
            json_dumps(self.tool_schemas()),
            exact=exact,
        )
        if exact:
            backend_count = self.backend_session_tokens(messages)
            if backend_count is not None:
                # A provider-side head count is authoritative and already
                # reflects its complete serialized request contract.
                return max(1, backend_count)
        message_tokens = self.estimate_messages_tokens(messages, exact=exact)
        return max(1, message_tokens + tool_tokens)

    def compaction_keep_last(self, reason: str = "threshold") -> int:
        if reason != "overflow":
            return self.keep_last
        active_count = len(self.session.active_entries())
        if active_count <= 1:
            return 1
        aggressive_keep = max(1, active_count // 4)
        return min(self.keep_last, aggressive_keep)

    def compaction_summary_limit(self, reason: str = "threshold") -> int:
        ratio = 0.10 if reason == "overflow" else 0.15
        target_tokens = int(self.context_window * ratio)
        target_tokens = max(128, min(2_000, target_tokens))
        return target_tokens * 4

    def compaction_keep_budget(self, reason: str = "threshold") -> int:
        ratio = 0.25 if reason == "overflow" else 0.40
        return max(256, min(64_000, int(self.context_window * ratio)))

    def estimate_entries_tokens(self, entries: list[dict[str, Any]]) -> int:
        if not entries:
            return 0
        return max(
            1,
            self.estimate_messages_tokens(
                self.build_context(
                    entries=entries,
                    summary="",
                    materialize_images=False,
                ),
                exact=False,
            ),
        )

    def split_for_compaction(
        self, reason: str = "threshold"
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        keep_last = self.compaction_keep_last(reason)
        old, keep = self.session.split_for_compaction(keep_last)
        budget = self.compaction_keep_budget(reason)
        while old and keep_last > 1 and self.estimate_entries_tokens(keep) > budget:
            keep_last -= 1
            old, keep = self.session.split_for_compaction(keep_last)
        return old, keep

    def add_tool(self, name: str, func: Callable, description: str = "", parameters=None) -> None:
        self.extension("host").tool(name, func, description, parameters)

    def add_hook(self, name: str, hook: Callable) -> None:
        self.extension("host").hook(name, hook)

    def remove_hook(self, name: str, hook: Callable) -> None:
        for record in self.components.records():
            if record.kind == "hook" and record.value == (name, hook):
                self.components.set_enabled(record.owner, record.kind, record.name, False)

    def set_system_block(self, title: str, body: str) -> None:
        self.extension("host").prompt(title, body)

    def remove_system_block(self, title: str) -> None:
        self.extension("host").remove("prompt", title)

    def queue_message(
        self,
        text: str,
        priority: str = "normal",
        kind: str | None = None,
        images: list[str] | None = None,
        queue_id: str | None = None,
    ) -> None:
        if priority not in ("high", "normal"):
            raise ValueError("priority must be 'high' or 'normal'")
        message = {
            "text": str(text),
            "images": list(images or []),
            "priority": priority,
            "kind": kind,
        }
        stable_id = str(queue_id or "").strip()
        if stable_id:
            message["queue_id"] = stable_id
            for index, existing in enumerate(self._queued_messages):
                if str(existing.get("queue_id") or "") == stable_id:
                    self._queued_messages[index] = message
                    return
        self._queued_messages.append(message)

    def remove_queued_message(self, queue_id: str) -> bool:
        """Remove an externally managed follow-up before it reaches context."""

        stable_id = str(queue_id or "").strip()
        if not stable_id:
            return False
        previous = len(self._queued_messages)
        self._queued_messages[:] = [
            message
            for message in self._queued_messages
            if str(message.get("queue_id") or "") != stable_id
        ]
        return len(self._queued_messages) != previous

    def queued_message_ids(self) -> list[str]:
        """Return stable IDs for externally managed pending follow-ups."""

        return [
            str(message["queue_id"]) for message in self._queued_messages if message.get("queue_id")
        ]

    def _has_pending_steer(self) -> bool:
        """Return whether an urgent user steer is waiting for a safe boundary.

        Ordinary queued follow-ups intentionally wait for the current run to
        finish.  A steer is different: it may preempt the *next* semantic
        stream block, but it must never split the block currently being
        generated or leave a partially formed tool call in model context.
        """

        return any(
            message.get("priority") == "high" and message.get("kind") == "steer"
            for message in self._queued_messages
        )

    def _drain_queued_messages(self, high_priority_only: bool = False) -> list[dict[str, Any]]:
        high = [message for message in self._queued_messages if message["priority"] == "high"]
        normal = [message for message in self._queued_messages if message["priority"] != "high"]
        queued = high if high_priority_only else [*high, *normal]
        if high_priority_only:
            self._queued_messages[:] = normal
        else:
            self._queued_messages.clear()
        entries: list[dict[str, Any]] = []
        for message in queued:
            entry = {
                "type": "user",
                "text": message["text"],
                "images": message["images"],
                "synthetic": True,
                "priority": message["priority"],
            }
            if message.get("kind"):
                entry["kind"] = message["kind"]
            if message.get("queue_id"):
                entry["queue_id"] = message["queue_id"]
            entries.append(self.session.append(entry))
        return entries

    def _context_usage_from_estimate(
        self,
        estimated: int,
        *,
        approximate: bool = True,
    ) -> dict[str, Any]:
        compact_at = max(1, int(self.context_window * self.compact_threshold))
        return {
            "estimated_tokens": estimated,
            "context_window": self.context_window,
            "remaining_tokens": max(0, self.context_window - estimated),
            "compact_at_tokens": compact_at,
            "remaining_before_compaction": max(0, compact_at - estimated),
            "ratio": min(1.0, estimated / compact_at),
            "approximate": approximate,
        }

    def context_usage(self) -> dict[str, Any]:
        return self._context_usage_from_estimate(self.estimate_session_tokens())

    def _event_meta(self, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        base = {
            "session_path": str(self.session.path),
            "cwd": self.cwd,
            "model": self.model,
            "round": 0,
        }
        if meta:
            base.update(meta)
        return base

    @staticmethod
    def _queued_kind(entries: list[dict[str, Any]]) -> str:
        kinds = [str(entry.get("kind") or "") for entry in entries if entry.get("kind")]
        if not kinds:
            return ""
        return kinds[0] if len(set(kinds)) == 1 else "mixed"

    async def emit_hook(
        self,
        target: str,
        phase: str,
        value: dict[str, Any],
        meta: dict[str, Any] | None = None,
        reason: str = "",
        kind: str = "",
        events: Events | None = None,
    ) -> HookEvent:
        event = HookEvent(
            target=target,
            phase=phase,
            value=value,
            reason=reason,
            kind=kind,
            meta=self._event_meta(meta),
        )
        for hook in self.hooks[target][phase]:
            if events:
                await events.emit(
                    "hook",
                    info={
                        "target": target,
                        "phase": phase,
                        "reason": reason,
                        "kind": kind,
                        "hook": callback_name(hook),
                    },
                )
            await maybe_await(hook(event, self))
            await self._emit_hook_notifications(event, hook, events)
            if event.interrupt_reason is not None:
                raise HookInterrupt(event)
        return event

    async def _emit_hook_notifications(
        self,
        event: HookEvent | StreamEvent,
        hook: Callable[..., Any],
        events: Events | None,
    ) -> None:
        notifications = event._take_notifications()
        if events is None:
            return
        for text in notifications:
            await events.emit(
                "notification",
                info={
                    "source": "extension",
                    "text": text,
                    "hook": callback_name(hook),
                    "target": event.target,
                    "phase": event.phase,
                    "reason": event.reason,
                    "kind": event.kind,
                },
            )

    def enable_extension(self, path: str | os.PathLike[str], persist: bool = True) -> str:
        normalized = str(resolve_extension(path, Path(self.cwd)))
        if normalized not in self.extensions:
            module = load_extension(normalized)
            owner = getattr(module, "EXTENSION_ID", normalized)
            if not isinstance(owner, str) or not owner.strip() or owner in {"builtin", "host"}:
                raise ValueError("EXTENSION_ID must be a non-empty, non-reserved string")
            if owner in self._scopes and not self._scopes[owner].closed:
                raise ValueError(f"Extension owner {owner!r} is already in use")
            scope = self.extension(owner)
            try:
                with self.components.transaction():
                    setup = getattr(module, "setup", None)
                    if setup is not None:
                        result = setup(scope)
                        if inspect.isawaitable(result):
                            if inspect.iscoroutine(result):
                                result.close()
                            raise TypeError(
                                "Extension setup must be synchronous; acquire resources in tools"
                            )
            except BaseException:
                self._scopes.pop(owner, None)
                self.state.pop(owner, None)
                raise
            self.extensions.append(normalized)
            self.extension_sources[owner] = normalized
        if persist and normalized not in self.session.enabled_extensions():
            self.session.append({"type": "extension", "action": "enable", "path": normalized})
        self.settings["extensions"] = list(self.extensions)
        return normalized

    async def disable_extension(self, path: str | os.PathLike[str], persist: bool = True) -> str:
        # A removed extension file must still be unloadable.
        candidate = str((Path(self.cwd) / Path(path).expanduser()).resolve())
        normalized = (
            candidate
            if candidate in self.extensions
            else str(resolve_extension(path, Path(self.cwd)))
        )
        owner = next(
            (owner for owner, source in self.extension_sources.items() if source == normalized),
            normalized,
        )
        scope = self._scopes.pop(owner, None)
        self.extension_sources.pop(owner, None)
        self.extensions = [item for item in self.extensions if item != normalized]
        self.settings["extensions"] = list(self.extensions)
        if persist:
            self.session.append({"type": "extension", "action": "disable", "path": normalized})
        if scope is not None:
            await scope.close()
        return normalized

    async def reload_extensions(self) -> None:
        paths = list(self.extensions)
        for path in paths:
            await self.disable_extension(path, persist=False)
        for path in paths:
            load_extension(path, reload=True)
            self.enable_extension(path, persist=False)

    async def aclose(self) -> None:
        if self._running:
            raise RuntimeError("Cancel and await the active run before closing the agent")
        self._closed = True
        errors = []
        for scope in reversed(list(self._scopes.values())):
            try:
                await scope.close()
            except Exception as exc:
                errors.append(exc)
        self._scopes.clear()
        if errors:
            raise ExceptionGroup("Agent cleanup failed", errors)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [tool_schema(name, value) for name, value in self.tools.items()]

    def _sanitize_tool_calls(
        self, calls: list[Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        sanitized: list[dict[str, Any]] = []
        invalid: list[dict[str, Any]] = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            safe = sanitize_tool_call(call)
            sanitized.append(safe)
            error = invalid_tool_arguments_error(safe)
            if error:
                invalid.append(
                    {
                        "id": safe.get("id"),
                        "name": safe.get("function", {}).get("name"),
                        "error": error,
                        "raw_arguments": raw_tool_arguments(call),
                    }
                )
        return sanitized, invalid

    def _queue_tool_argument_recovery(self, call: dict[str, Any], error: str) -> None:
        name = str(call.get("function", {}).get("name") or "tool")
        self.queue_message(
            (
                f"Your previous `{name}` tool call had invalid JSON arguments and was not executed: {error}\n\n"
                "Retry the intended operation with a valid native tool call. "
                "Do not treat the failed call as completed. If an argument is very large or contains many quotes "
                "or newlines, use a much smaller single operation. If this was a planning or explanation step, "
                "write the result as normal assistant text instead of putting the whole response inside a tool argument. "
                "If the same tool call fails again, switch strategy rather than repeating it."
            ),
            priority="high",
            kind="tool_error",
        )

    def _provider_checkpoint_message(self) -> dict[str, Any] | None:
        compact = self.session.latest_compact()
        if not isinstance(compact, dict) or not isinstance(compact.get("id"), int):
            return None
        state = compact.get("provider_state") if isinstance(compact, dict) else None
        if not isinstance(state, dict):
            return None
        adapter = self.compaction_adapter
        if adapter is None:
            return None
        try:
            checkpoint = copy.deepcopy(state)
            if not adapter.accepts_checkpoint(checkpoint):
                return None
            message = adapter.replay_message(checkpoint)
            return copy.deepcopy(message) if isinstance(message, dict) else None
        except Exception:
            return None

    def _is_provider_checkpoint_rejection(self, error: BaseException) -> bool:
        adapter = self.compaction_adapter
        if adapter is None:
            return False
        try:
            return bool(adapter.is_checkpoint_rejection(error))
        except Exception:
            return False

    def build_context(
        self,
        entries: list[dict[str, Any]] | None = None,
        summary: str | None = None,
        *,
        use_provider_checkpoint: bool = True,
        materialize_images: bool = True,
    ) -> list[dict[str, Any]]:
        system = self.system_prompt
        checkpoint_message: dict[str, Any] | None = None
        if summary is None:
            if use_provider_checkpoint:
                checkpoint_message = self._provider_checkpoint_message()
            summary = "" if checkpoint_message else self.session.latest_summary()
        active_entries = self.session.active_entries() if entries is None else entries
        if summary:
            summary = summary.strip()
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if not checkpoint_message and summary:
            messages.append({"role": "user", "content": compacted_context_content(summary)})
        compact = self.session.latest_compact() if checkpoint_message else None
        checkpoint_compact_id = compact.get("id") if isinstance(compact, dict) else None
        checkpoint_inserted = False
        pending_tool_ids: set[str] = set()
        last_user_position = max(
            (index for index, entry in enumerate(active_entries) if entry.get("type") == "user"),
            default=-1,
        )

        def content_with_images(
            text: str,
            images: list[str] | None,
            detail: str | None = None,
        ) -> str | list[dict[str, Any]]:
            if materialize_images:
                return user_content(text, images, detail=detail)
            if not images:
                return text
            content: list[dict[str, Any]] = [{"type": "text", "text": text}]
            for _image in images:
                image_url: dict[str, Any] = {"url": "[image]"}
                if detail in ("auto", "low", "high"):
                    image_url["detail"] = detail
                content.append({"type": "image_url", "image_url": image_url})
            return content

        def append_tool_images(entry: dict[str, Any]) -> None:
            images = tool_image_paths(entry)
            if not images:
                return
            name = str(entry.get("name") or "tool")
            label = f"Image attachment from tool `{name}`: " + ", ".join(images)
            messages.append(
                {
                    "role": "user",
                    "content": content_with_images(
                        label,
                        images,
                        detail=tool_image_detail(entry),
                    ),
                }
            )

        def append_provider_checkpoint() -> None:
            nonlocal checkpoint_inserted
            if not checkpoint_message or checkpoint_inserted:
                return
            messages.append(copy.deepcopy(checkpoint_message))
            checkpoint_inserted = True

        pending_images = []
        for position, entry in enumerate(active_entries):
            entry_type = entry.get("type")
            if entry_type != "tool":
                for tool_entry in pending_images:
                    append_tool_images(tool_entry)
                pending_images.clear()
            entry_id = entry.get("id")
            if (
                checkpoint_message
                and not checkpoint_inserted
                and (
                    not isinstance(checkpoint_compact_id, int)
                    or not isinstance(entry_id, int)
                    or entry_id > checkpoint_compact_id
                )
            ):
                append_provider_checkpoint()
            if entry_type == "user":
                if entry.get("synthetic") and any(
                    later.get("type") == "assistant" for later in active_entries[position + 1 :]
                ):
                    continue
                pending_tool_ids.clear()
                messages.append(
                    {
                        "role": "user",
                        "content": content_with_images(
                            str(entry.get("text", "")),
                            entry.get("images") or [],
                        ),
                    }
                )
            elif entry_type == "assistant":
                message: dict[str, Any] = {"role": "assistant", "content": entry.get("text") or ""}
                reasoning = self._reasoning_for_context(entry, position, last_user_position)
                if reasoning:
                    message[self.reasoning_field] = reasoning
                if entry.get("tool_calls"):
                    tool_calls, _invalid_tool_calls = self._sanitize_tool_calls(entry["tool_calls"])
                    message["tool_calls"] = tool_calls
                    pending_tool_ids = {
                        str(call.get("id"))
                        for call in tool_calls
                        if isinstance(call, dict) and call.get("id")
                    }
                else:
                    pending_tool_ids.clear()
                if "provider_state" in entry:
                    message["provider_state"] = copy.deepcopy(entry["provider_state"])
                messages.append(message)
            elif entry_type == "tool":
                tool_call_id = str(entry.get("tool_call_id", ""))
                if tool_call_id not in pending_tool_ids:
                    pending_tool_ids.clear()
                    messages.append({"role": "assistant", "content": orphan_tool_content(entry)})
                    pending_images.append(entry)
                    continue
                pending_tool_ids.remove(tool_call_id)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": entry.get("name"),
                        "content": str(entry.get("result", "")),
                    }
                )
                pending_images.append(entry)
        for tool_entry in pending_images:
            append_tool_images(tool_entry)
        append_provider_checkpoint()
        return messages

    def _reasoning_for_context(
        self, entry: dict[str, Any], position: int, last_user_position: int
    ) -> str:
        reasoning = entry.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning.strip():
            return ""
        if self.reasoning_history == "preserve":
            return reasoning
        if self.reasoning_history == "current_turn" and position > last_user_position:
            return reasoning
        return ""

    async def maybe_compact(
        self,
        reason: str = "threshold",
        force: bool = False,
        events: Events | None = None,
    ) -> bool:
        if self._closed:
            raise RuntimeError("Agent is closed")
        events = Events.wrap(events)
        threshold_tokens = int(self.context_window * self.compact_threshold)
        rough_tokens = self.estimate_session_tokens(exact=False)
        old, _keep = self.split_for_compaction(reason)
        if not old:
            await events.emit(
                "context_usage", usage=self._context_usage_from_estimate(rough_tokens)
            )
            return False
        if not force and rough_tokens < int(threshold_tokens * 0.70):
            await events.emit(
                "context_usage", usage=self._context_usage_from_estimate(rough_tokens)
            )
            return False
        estimated_tokens = self.estimate_session_tokens(exact=True)
        await events.emit(
            "context_usage", usage=self._context_usage_from_estimate(estimated_tokens)
        )
        over_threshold = estimated_tokens >= threshold_tokens
        if not force and not over_threshold:
            return False
        before = await self.emit_hook(
            "compact",
            "before",
            {"run": True, "reason": reason, "session": self.session},
            {
                "old_count": len(old),
                "force": force,
                "estimated_tokens": estimated_tokens,
                "context_window": self.context_window,
            },
            reason=reason,
            events=events,
        )
        if before.value.get("run") is False:
            return False
        reason = str(before.value.get("reason", reason))
        old, keep = self.split_for_compaction(reason)
        if not old:
            return False
        await events.emit(
            "compaction_start",
            info={
                "reason": reason,
                "old_count": len(old),
                "keep_count": len(keep),
                "force": force,
                "estimated_tokens": estimated_tokens,
                "context_window": self.context_window,
            },
        )
        previous_events = self._compaction_events
        self._compaction_events = events
        try:
            compacted = await maybe_await(self.compact(self, self.session, reason))
        finally:
            self._compaction_events = previous_events
        if compacted is None:
            return False
        result = compacted if isinstance(compacted, CompactionResult) else None
        summary = result.summary if result else compacted
        if not isinstance(summary, str):
            summary = str(summary)
        first_kept = (
            result.first_kept
            if result and result.first_kept is not None
            else (keep[0]["id"] if keep else self.session.next_id())
        )
        entry = {
            "type": "compact",
            "reason": reason,
            "first_kept": first_kept,
            "summary": truncate_text(summary.strip(), self.compaction_summary_limit(reason)),
        }
        if result:
            entry["method"] = result.method
            if result.provider_state:
                entry["provider_state"] = copy.deepcopy(result.provider_state)
            if result.usage:
                entry["usage"] = copy.deepcopy(result.usage)
            if result.latency_ms is not None:
                entry["latency_ms"] = result.latency_ms
        after = await self.emit_hook(
            "compact",
            "after",
            {"entry": entry},
            {"old_count": len(old), "keep_count": len(keep), "reason": reason},
            reason=reason,
            events=events,
        )
        entry = after.value["entry"]
        self.session.append(entry)
        await events.emit(
            "compaction_end",
            info={
                "reason": entry.get("reason"),
                "first_kept": entry.get("first_kept"),
                "summary": entry.get("summary", ""),
                "old_count": len(old),
                "keep_count": len(keep),
                "method": entry.get("method", "local_summary"),
                "usage": entry.get("usage"),
                "latency_ms": entry.get("latency_ms"),
            },
        )
        await events.emit(
            "context_usage",
            usage=self._context_usage_from_estimate(self.estimate_session_tokens(exact=True)),
        )
        return True

    async def complete_provider_compaction(
        self,
        messages: list[dict[str, Any]] | None = None,
        reason: str = "threshold",
        tools: list[dict[str, Any]] | None = None,
    ) -> ProviderCompactionResult | None:
        adapter = self.compaction_adapter
        if adapter is None or not adapter.is_available():
            return None
        if messages is None:
            messages = compaction_request_messages(self, self.build_context(), reason, tools)
        model = self.compaction_model or self.model
        events = self._compaction_events or Events()
        await events.emit(
            "compaction_prompt",
            info={
                "reason": reason,
                "stage": "provider_native",
                "model": model,
                "messages": messages,
                "tools": tools or [],
                "tool_choice": "auto",
            },
        )
        result = await adapter.compact(
            ProviderCompactionRequest(
                messages=copy.deepcopy(messages),
                tools=copy.deepcopy(tools or []),
                model=model,
                reason=reason,
            )
        )
        if result is not None and not isinstance(result, ProviderCompactionResult):
            raise TypeError(
                "provider compaction adapter must return ProviderCompactionResult or None"
            )
        if result is None:
            return None
        if not isinstance(result.checkpoint, dict) or not result.checkpoint:
            raise TypeError("provider compaction result checkpoint must be a non-empty dictionary")
        return ProviderCompactionResult(
            checkpoint=copy.deepcopy(result.checkpoint),
            method=str(result.method or "provider_native"),
            usage=copy.deepcopy(result.usage) if isinstance(result.usage, dict) else None,
            latency_ms=result.latency_ms,
        )

    async def complete_compaction(
        self,
        messages: list[dict[str, Any]],
        reason: str,
        stage: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        model = self.compaction_model or self.model
        events = self._compaction_events or Events()
        await events.emit(
            "compaction_prompt",
            info={
                "reason": reason,
                "stage": stage,
                "model": model,
                "messages": messages,
                "tools": tools or [],
                "tool_choice": tool_choice,
                "max_output_tokens": max_output_tokens,
                "max_retries": 0,
            },
        )
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        async with aclosing(
            self.client.stream_chat(
                messages,
                tools=tools,
                model=model,
                tool_choice=tool_choice,
                independent=True,
                max_output_tokens=max_output_tokens,
                max_retries=0,
            )
        ) as stream:
            async for chunk in stream:
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                reasoning = reasoning_text_from_delta(delta)
                if reasoning:
                    reasoning_parts.append(reasoning)
                    await events.emit("compaction_reasoning", text=reasoning)
                content = delta.get("content")
                if content:
                    text_parts.append(content)
                    await events.emit("compaction_text", text=content)
        return "".join(text_parts) or "".join(reasoning_parts)

    async def run(
        self,
        text: str,
        images: list[str] | None = None,
        events=None,
        max_tool_rounds: int | None = None,
        overflow_retries: int | None = None,
    ) -> str:
        """Run one request. Concurrent requests on the same agent are rejected."""
        if self._closed:
            raise RuntimeError("Agent is closed")
        if self._running:
            raise RuntimeError("Agent already has an active run; queue_message instead")
        self._running = True
        sink = Events.wrap(events).bind(run_id=uuid.uuid4().hex, session=str(self.session.path))
        try:
            await sink.emit("run_start", text=text)
            result = await self._run(
                text,
                images,
                sink,
                self.settings["max_tool_rounds"] if max_tool_rounds is None else max_tool_rounds,
                self.settings["overflow_retries"] if overflow_retries is None else overflow_retries,
            )
            await sink.emit("run_end", text=result)
            return result
        except BaseException as exc:
            await sink.emit(
                "run_error", error=str(exc), cancelled=isinstance(exc, asyncio.CancelledError)
            )
            raise
        finally:
            self._running = False

    async def _run(
        self,
        text: str,
        images: list[str] | None,
        events: Events,
        round_limit: int | None,
        overflow_retries: int,
    ) -> str:
        response_before = await self.emit_hook(
            "response",
            "before",
            {"text": text, "images": images or []},
            {"session_path": str(self.session.path)},
            reason="user",
            events=events,
        )
        text = str(response_before.value.get("text", ""))
        images = list(response_before.value.get("images") or [])
        self.session.append({"type": "user", "text": text, "images": images})
        await self.maybe_compact("threshold", events=events)

        final_text = ""
        remaining_overflow_retries = overflow_retries
        remaining_checkpoint_retries = 1
        use_provider_checkpoint = True
        round_number = 0
        next_reason = "user"
        next_kind = ""
        turn_context_index: int | None = None
        turn_context_messages: list[dict[str, Any]] = []
        while round_limit is None or round_number < round_limit:
            round_number += 1
            # A tool continuation is still part of the current user request.
            # Only urgent steering/recovery input may enter there; ordinary
            # follow-ups wait until that request has produced its final text.
            urgent_boundary = next_reason == "tool" or next_kind == "steer_boundary"
            queued_entries = self._drain_queued_messages(high_priority_only=urgent_boundary)
            round_reason = next_reason
            round_kind = next_kind
            if queued_entries:
                round_reason = "queued"
                round_kind = self._queued_kind(queued_entries)
                for entry in queued_entries:
                    await events.emit("synthetic_user", entry=entry)
                await self.maybe_compact("threshold", events=events)
            messages = self.build_context(use_provider_checkpoint=use_provider_checkpoint)
            if (
                turn_context_messages
                and turn_context_index is not None
                and turn_context_index <= len(messages)
            ):
                messages = [
                    *messages[:turn_context_index],
                    *copy.deepcopy(turn_context_messages),
                    *messages[turn_context_index:],
                ]
            messages_before_hook = copy.deepcopy(messages)
            queued_kinds = [entry.get("kind") for entry in queued_entries if entry.get("kind")]
            generation_before = await self.emit_hook(
                "generation",
                "before",
                {"model": self.model, "messages": messages, "tools": self.tool_schemas()},
                {
                    "round": round_number,
                    "queued_count": len(queued_entries),
                    "queued_kinds": queued_kinds,
                },
                reason=round_reason,
                kind=round_kind,
                events=events,
            )
            request = generation_before.value
            messages = request.get("messages") or []
            prefix_length = len(messages_before_hook)
            if (
                not turn_context_messages
                and len(messages) > prefix_length
                and messages[:prefix_length] == messages_before_hook
            ):
                turn_context_index = prefix_length
                turn_context_messages = copy.deepcopy(messages[turn_context_index:])
            model = str(request.get("model") or self.model)
            tools = request.get("tools")
            if events.wants("context_change"):
                await events.emit("context_change", before=messages_before_hook, after=messages)

            try:
                assistant = await self._stream_assistant(
                    messages,
                    tools,
                    model,
                    events,
                    round_number=round_number,
                    reason=round_reason,
                    generation_kind=round_kind,
                )
                generation_after = await self.emit_hook(
                    "generation",
                    "after",
                    {"assistant": assistant},
                    {
                        "round": round_number,
                        "model": model,
                        "text_bytes": len(assistant.get("text", "").encode("utf-8")),
                        "reasoning_bytes": len(assistant.get("reasoning", "").encode("utf-8")),
                        "tool_call_count": len(assistant.get("tool_calls") or []),
                        "queued_count": len(queued_entries),
                        "queued_kinds": queued_kinds,
                    },
                    reason=round_reason,
                    kind=round_kind,
                    events=events,
                )
                assistant = normalize_assistant(generation_after.value.get("assistant"))
            except HookInterrupt:
                raise
            except StreamInterrupt as exc:
                assistant = normalize_assistant(exc.assistant)
                final_text = assistant["text"]
                steer_boundary = bool(exc.event.meta.get("steer_boundary"))
                if final_text or assistant["reasoning"] or "provider_state" in assistant:
                    self.session.append_assistant(
                        assistant, warning=None if steer_boundary else "stream_interrupted"
                    )
                if self._queued_messages:
                    next_reason = "queued"
                    next_kind = "steer_boundary" if steer_boundary else ""
                    continue
                raise
            except Exception as exc:
                if remaining_checkpoint_retries > 0 and self._is_provider_checkpoint_rejection(exc):
                    remaining_checkpoint_retries -= 1
                    use_provider_checkpoint = False
                    next_reason = "retry"
                    next_kind = "compaction_fallback"
                    continue
                if remaining_overflow_retries <= 0 or not is_context_overflow_error(exc):
                    raise
                remaining_overflow_retries -= 1
                compacted = await self.maybe_compact("overflow", force=True, events=events)
                if not compacted:
                    raise
                next_reason = "retry"
                next_kind = "overflow"
                continue

            final_text = assistant["text"]
            tool_calls, invalid_tool_calls = self._sanitize_tool_calls(assistant["tool_calls"])
            assistant["tool_calls"] = tool_calls
            if tool_calls:
                self.session.append_assistant(
                    assistant, tool_calls=tool_calls, invalid_tool_calls=invalid_tool_calls
                )
                await self._run_tool_calls(tool_calls, events, round_number)
                # Include an urgent user message before compacting on the next round.
                if not self._has_pending_steer():
                    await self.maybe_compact("threshold", events=events)
                next_reason, next_kind = "tool", ""
                continue
            if self._queued_messages:
                self.session.append_assistant(assistant)
                next_reason = "queued"
                next_kind = "steer_boundary" if self._has_pending_steer() else ""
                continue
            return await self._finish_response(
                assistant, round_number, events, reason=round_reason, kind=round_kind
            )

        return await self._finish_response(
            {"text": final_text, "reasoning": "", "tool_calls": []},
            round_number,
            events,
            reason="retry",
            kind="max_tool_rounds",
            warning="max_tool_rounds",
        )

    async def _finish_response(
        self,
        assistant: dict[str, Any],
        round_number: int,
        events: Events,
        *,
        reason: str,
        kind: str,
        warning: str | None = None,
    ) -> str:
        meta: dict[str, Any] = {"round": round_number}
        if warning:
            meta["warning"] = warning
        response_after = await self.emit_hook(
            "response",
            "after",
            {"assistant": assistant},
            meta,
            reason=reason,
            kind=kind,
            events=events,
        )
        assistant = normalize_assistant(response_after.value.get("assistant"))
        self.session.append_assistant(assistant, warning=warning)
        return assistant["text"]

    async def _run_tool_calls(
        self, calls: list[dict[str, Any]], events: Events, round_number: int
    ) -> None:
        for index, call in enumerate(calls):
            try:
                executed, result = await self._execute_tool_call(call, events, round_number)
            except asyncio.CancelledError:
                # A resumed session needs a matching result for every proposed call.
                cancelled = ToolResult(
                    "Run cancelled. Execution may be incomplete; check state before retrying.",
                    is_error=True,
                )
                for pending in calls[index:]:
                    self.session.append_tool_result(pending, cancelled)
                raise
            self.session.append_tool_result(executed, result)
            if result.meta.get("invalid_tool_arguments"):
                self._queue_tool_argument_recovery(executed, result.text)

    async def _stream_assistant(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str,
        events: Events,
        round_number: int = 0,
        reason: str = "",
        generation_kind: str = "",
    ) -> dict[str, Any]:
        reply = AssistantStream()
        active_block_kind: str | None = None
        tool_block_started = False

        async def before_delta(
            kind: str,
            delta: Any,
            current_call: dict[str, Any] | None = None,
            *,
            index: int | None = None,
        ) -> None:
            nonlocal active_block_kind, tool_block_started
            previous = active_block_kind
            # A steer may preempt the next block until the first tool call starts.
            steer = kind != previous and not tool_block_started and self._has_pending_steer()
            active_block_kind = kind
            if kind == "tool_call":
                tool_block_started = True

            hooks = self.hooks["generation"]["stream"]
            if not hooks and not steer:
                return
            meta = self._event_meta(
                {"model": model, "round": round_number, "generation_kind": generation_kind}
            )
            current = (
                current_call if current_call is not None else "".join(reply.parts[kind]) + delta
            )
            event = StreamEvent(kind, delta, current, reason=reason, meta=meta)
            if steer:
                meta.update(steer_boundary=True, from_block=previous or "waiting", to_block=kind)
                event.interrupt("User steer reached the next stream block boundary.")
                raise StreamInterrupt(event, assistant=reply.snapshot())
            if index is not None:
                meta["index"] = index
            for hook in hooks:
                await maybe_await(hook(event, self))
                await self._emit_hook_notifications(event, hook, events)
                if event.interrupt_reason is not None:
                    raise StreamInterrupt(event, assistant=reply.snapshot())

        async with aclosing(self.client.stream_chat(messages, tools=tools, model=model)) as stream:
            async for chunk in stream:
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                state_update = chunk.get("provider_state", delta.get("provider_state"))
                if state_update is not None:
                    reply.provider_state = copy.deepcopy(state_update)
                for kind, fragment in (
                    ("reasoning", reasoning_text_from_delta(delta)),
                    ("text", delta.get("content")),
                ):
                    if fragment:
                        await before_delta(kind, fragment)
                        reply.parts[kind].append(fragment)
                        await events.emit(kind, text=fragment)

                for call_delta in delta.get("tool_calls") or []:
                    index = int(call_delta.get("index", 0))
                    current = reply.add_tool_delta(index, call_delta)
                    current_call = copy.deepcopy(current)
                    function_delta = call_delta.get("function") or {}
                    await before_delta("tool_call", call_delta, current_call, index=index)
                    name_delta = function_delta.get("name") or ""
                    arguments_delta = function_delta.get("arguments") or ""
                    if name_delta or arguments_delta:
                        tool_name = current["function"]["name"]
                        tool_description = ""
                        if tool_name in self.tools:
                            tool_description = as_tool(tool_name, self.tools[tool_name]).description
                        event = {
                            "index": index,
                            "call": current_call,
                            "tool_name": tool_name,
                            "tool_description": tool_description,
                            "name_delta": name_delta,
                            "arguments_delta": arguments_delta,
                            "arguments": current["function"]["arguments"],
                            "display_key": f"tool-stream:{reply.id}:{index}",
                        }
                        await events.emit("tool_call_text", call=current_call, preview=event)
        return reply.snapshot(include_calls=True)

    def make_tool_call(
        self, name: str, args: dict[str, Any] | None = None, call_id: str | None = None
    ) -> dict[str, Any]:
        return {
            "id": call_id or f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": str(name),
                "arguments": json_dumps(dict(args or {})),
            },
        }

    async def call_tool(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        events: Events | None = None,
        round_number: int = 0,
        parent_call: dict[str, Any] | None = None,
        reason: str = "program",
        depth: int = 0,
    ) -> ToolResult:
        if self._closed:
            raise RuntimeError("Agent is closed")
        _call, result = await self._execute_tool_call(
            self.make_tool_call(name, args),
            events=Events.wrap(events),
            round_number=round_number,
            reason=reason,
            parent_call=parent_call,
            depth=depth,
        )
        return result

    async def _execute_tool_call(
        self,
        call: dict[str, Any],
        events: Events,
        round_number: int = 0,
        reason: str = "tool",
        parent_call: dict[str, Any] | None = None,
        depth: int = 0,
    ) -> tuple[dict[str, Any], ToolResult]:
        original_id = str(call.get("id") or "")
        events = events.for_call(
            str(call.get("id") or ""), str((parent_call or {}).get("id") or "")
        )
        tool_name = str(call.get("function", {}).get("name") or "")
        meta = {
            "round": round_number,
            "tool_call_id": call.get("id"),
            "tool_name": tool_name,
            "depth": depth,
        }
        if parent_call is not None:
            meta["parent_tool_call_id"] = parent_call.get("id")
            meta["parent_tool_name"] = parent_call.get("function", {}).get("name")
        before = await self.emit_hook(
            "tool",
            "before",
            {"call": call, "result": None},
            meta,
            reason=reason,
            kind=tool_name,
            events=events,
        )
        call = sanitize_tool_call(before.value.get("call", call))
        call["id"] = original_id
        blocked_result = before.value.get("result")
        await events.emit("tool_start", call=call)
        if blocked_result is not None:
            result = normalize_tool_result(blocked_result)
        else:
            name = call.get("function", {}).get("name")
            args = parse_tool_arguments(call)
            invalid_args = invalid_tool_arguments_error(call)
            if invalid_args:
                result = ToolResult(
                    f"Tool {name or '(unknown)'} was not executed because its arguments were invalid: {invalid_args}",
                    is_error=True,
                    meta={"invalid_tool_arguments": True},
                )
            elif not name or name not in self.tools:
                result = ToolResult(f"Tool not found: {name}", is_error=True)
            else:
                tool = as_tool(name, self.tools[name])
                try:
                    kwargs = dict(args)
                    if accepts_on_output(tool.func):

                        async def output(text: str, stream_name: str) -> None:
                            await events.emit(
                                "tool_output", call=call, text=text, stream=stream_name
                            )

                        kwargs["on_output"] = output
                    if accepts_tool_context(tool.func):
                        kwargs["tool_context"] = ToolContext(
                            agent=self,
                            call=call,
                            events=events,
                            round_number=round_number,
                            reason=reason,
                            depth=depth,
                            parent_call=parent_call,
                        )
                    value = await tool(**kwargs)
                    result = normalize_tool_result(value)
                except Exception as exc:
                    result = ToolResult(
                        f"Tool {name} failed: {type(exc).__name__}: {exc}", is_error=True
                    )
        final_tool_name = str(call.get("function", {}).get("name") or "")
        after_meta = {
            "round": round_number,
            "tool_call_id": call.get("id"),
            "tool_name": final_tool_name,
            "depth": depth,
        }
        if parent_call is not None:
            after_meta["parent_tool_call_id"] = parent_call.get("id")
            after_meta["parent_tool_name"] = parent_call.get("function", {}).get("name")
        after = await self.emit_hook(
            "tool",
            "after",
            {"call": call, "result": result},
            after_meta,
            reason=reason,
            kind=final_tool_name,
            events=events,
        )
        call["id"] = original_id
        final = normalize_tool_result(
            after.value.get("result", result),
            is_error=result.is_error,
            meta=result.meta,
        )
        await events.emit("tool_result", call=call, result=final)
        return call, final
