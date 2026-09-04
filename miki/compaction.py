from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from .common import json_dumps, truncate_text
from .session import JsonlSession

COMPACTION_TEXT_FIELD_LIMIT = 8_000
COMPACTION_TOOL_RESULT_LIMIT = 4_000
COMPACTION_TOOL_ARGUMENT_LIMIT = 1_500
COMPACTION_ENTRY_LIMIT = 12_000


@dataclass
class CompactionResult:
    """A compaction journal record with optional opaque provider state."""

    summary: str
    first_kept: int | None = None
    provider_state: dict[str, Any] | None = None
    method: str = "local_summary"
    usage: dict[str, Any] | None = None
    latency_ms: int | None = None


def summary_fits(summary: str, limit: int) -> bool:
    return len(summary.encode("utf-8")) <= limit


def compaction_instruction(reason: str, target_tokens: int, keep_count: int, retry: bool = False) -> str:
    retry_note = (
        "Retry: the previous memory draft was missing or over budget. Produce a shorter replacement "
        "and make sure the final response contains text.\n\n"
        if retry
        else ""
    )
    return (
        "Condense the supplied session prefix into durable working memory for a future model turn.\n\n"
        f"Summarize only the older entries shown here. The newest {keep_count} session entries are "
        "retained separately, so do not repeat them. If a prior <miki-memory> block is present, "
        "carry forward its still-relevant facts into this replacement.\n\n"
        f"{retry_note}"
        "Write Markdown rather than a reply to the user, and do not invoke tools. Choose headings that "
        "make the work easy to resume. When relevant, capture the objective and constraints, completed "
        "work, affected files, commands and observed results, decisions, failures, and remaining work.\n\n"
        "Accuracy requirements:\n"
        "- Separate observations from assumptions.\n"
        "- Mark unfinished items explicitly.\n"
        "- Retain exact paths, commands, error text, identifiers, and critical values.\n"
        "- Prefer compact bullets and omit categories with no useful content.\n"
        "- Do not describe this memory-writing request as part of the project history.\n"
        f"- Aim for at most {target_tokens} tokens and always return non-empty text.\n\n"
        f"Trigger: {reason}\n"
        "Return only the working-memory Markdown."
    )


def compact_long_value(value: Any) -> Any:
    if isinstance(value, str):
        size = len(value.encode("utf-8", errors="ignore"))
        if size <= COMPACTION_TOOL_ARGUMENT_LIMIT:
            return value
        excerpt = truncate_text(value, COMPACTION_TOOL_ARGUMENT_LIMIT)
        return f"<large text argument: {size} bytes>\n{excerpt}"
    if isinstance(value, list):
        return [compact_long_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): compact_long_value(item) for key, item in value.items()}
    return value


def compact_tool_arguments(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return compact_long_value(arguments)
        return json_dumps(compact_long_value(parsed))
    return compact_long_value(arguments)


def compact_tool_call_for_prompt(call: Any) -> Any:
    if not isinstance(call, dict):
        return call
    compacted = dict(call)
    function = compacted.get("function")
    if isinstance(function, dict):
        compacted_function = dict(function)
        compacted_function["arguments"] = compact_tool_arguments(compacted_function.get("arguments", "{}"))
        compacted["function"] = compacted_function
    return compacted


def compact_entry_for_prompt(entry: dict[str, Any]) -> str:
    entry_type = entry.get("type", "?")
    entry_id = entry.get("id", "?")
    body = dict(entry)
    body.pop("time", None)
    # Opaque provider checkpoints are replayed through provider_state, not
    # useful as human-readable fallback memory, and can be very large.
    body.pop("provider_state", None)
    for key in ("text", "content", "reasoning"):
        if isinstance(body.get(key), str):
            body[key] = truncate_text(body[key], COMPACTION_TEXT_FIELD_LIMIT)
    if isinstance(body.get("result"), str):
        body["result"] = truncate_text(body["result"], COMPACTION_TOOL_RESULT_LIMIT)
    if "args" in body:
        body["args"] = compact_long_value(body["args"])
    if isinstance(body.get("tool_calls"), list):
        body["tool_calls"] = [compact_tool_call_for_prompt(call) for call in body["tool_calls"]]
    return truncate_text(f"[{entry_id}] {entry_type}: {json_dumps(body)}", COMPACTION_ENTRY_LIMIT)


def compact_entries_for_prompt(entries: list[dict[str, Any]]) -> str:
    lines = []
    for entry in entries:
        lines.append(compact_entry_for_prompt(entry))
    return "\n".join(lines)


def compaction_request_messages(
    agent: Any,
    messages: list[dict[str, Any]],
    reason: str,
    tools: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Trim only overflowing tool-output suffixes, leaving threshold requests exact."""

    if reason != "overflow":
        return messages
    target = max(256, int(agent.context_window * 0.85))

    def estimated_tokens(value: list[dict[str, Any]]) -> int:
        tool_tokens = agent.estimate_text_tokens(json_dumps(tools or []), exact=False)
        return agent.estimate_messages_tokens(value, exact=False) + tool_tokens

    if estimated_tokens(messages) <= target:
        return messages
    prepared = copy.deepcopy(messages)
    tool_indexes = [
        index
        for index, message in enumerate(prepared)
        if message.get("role") == "tool" and isinstance(message.get("content"), str)
    ]
    original_tool_contents = {
        index: str(prepared[index].get("content") or "") for index in tool_indexes
    }
    # Rewrite the newest outputs first. This preserves the longest possible
    # exact prefix for server caching; each replacement still keeps a bounded
    # excerpt for the compactor.
    for byte_limit in (COMPACTION_TOOL_RESULT_LIMIT, 1_000, 256, 0):
        for index in reversed(tool_indexes):
            content = original_tool_contents[index]
            content_bytes = len(content.encode("utf-8", errors="ignore"))
            if content_bytes <= byte_limit:
                continue
            excerpt = truncate_text(content, byte_limit) if byte_limit else ""
            prepared[index]["content"] = (
                f"[tool output trimmed for overflow compaction: {content_bytes} bytes]"
                + (f"\n{excerpt}" if excerpt else "")
            )
            if estimated_tokens(prepared) <= target:
                return prepared
    return prepared


async def default_compact(
    agent: Any,
    session: JsonlSession,
    reason: str = "threshold",
) -> str | CompactionResult:
    old, keep = agent.split_for_compaction(reason)
    if not old:
        return session.latest_summary()

    summary_limit = agent.compaction_summary_limit(reason)
    target_tokens = max(64, summary_limit // 4)
    tools = agent.tool_schemas()

    # A provider may supply a native checkpoint implementation. The adapter
    # owns its wire format; this default policy only decides when to prefer it
    # over portable text memory.
    if not agent.compaction_model or agent.compaction_model == agent.model:
        try:
            provider_result = await agent.complete_provider_compaction(
                compaction_request_messages(
                    agent,
                    agent.build_context(),
                    reason,
                    tools,
                ),
                reason=reason,
                tools=tools,
            )
        except Exception:
            provider_result = None
        if provider_result:
            portable_summary = fallback_summary(
                session.latest_summary(),
                old,
                RuntimeError("provider-native compaction checkpoint"),
                limit=summary_limit,
            )
            return CompactionResult(
                summary=portable_summary,
                # A bounded raw tail stays before the opaque checkpoint, while
                # entries written after compaction follow it.
                first_kept=keep[0]["id"] if keep else session.next_id(),
                provider_state=provider_result.checkpoint,
                method=provider_result.method,
                usage=provider_result.usage,
                latency_ms=provider_result.latency_ms,
            )

    # Tool schemas are part of the cached request prefix.  Keep them when the
    # compactor uses the active model, but do not pay for them on a different
    # model where that cache cannot be reused.
    if agent.compaction_model and agent.compaction_model != agent.model:
        tools = []

    last_error: Exception = RuntimeError("compaction model returned empty summary")
    attempts = (target_tokens, max(64, target_tokens // 2))
    for attempt, tokens in enumerate(attempts):
        messages = agent.build_context(entries=old)
        messages.append(
            {
                "role": "user",
                "content": compaction_instruction(reason, tokens, len(keep), retry=attempt > 0),
            }
        )
        messages = compaction_request_messages(agent, messages, reason, tools)
        try:
            candidate = (
                await agent.complete_compaction(
                    messages,
                    reason=reason,
                    stage="summary" if attempt == 0 else f"summary_retry_{attempt}",
                    tools=tools,
                    tool_choice="none",
                    max_output_tokens=tokens + min(tokens, 512),
                )
            ).strip()
        except Exception as exc:
            last_error = exc
            break
        if not candidate:
            last_error = RuntimeError("compaction model returned empty summary")
            continue
        if summary_fits(candidate, summary_limit):
            return candidate
        # A non-empty checkpoint is already useful.  Enforce the byte
        # postcondition locally instead of paying for another full-history
        # repair request.
        return truncate_text(candidate, summary_limit)
    return fallback_summary(
        session.latest_summary(),
        old,
        last_error,
        limit=summary_limit,
    )


def fallback_summary(
    previous: str,
    entries: list[dict[str, Any]],
    error: Exception,
    *,
    limit: int,
) -> str:
    del error
    visible_tail = [
        entry
        for entry in entries
        if entry.get("type") in {"user", "assistant", "tool"}
    ][-10:]
    recent_header = "## Recent Activity (newest first)"
    prior_header = "## Prior Summary"
    tasks_header = "## Open Tasks And Next Steps"
    tasks = (
        "Replay the provider checkpoint when accepted. Otherwise resume from "
        "this memory and the retained raw entries."
    )
    fixed = "\n\n".join(
        [recent_header, "", prior_header, "", tasks_header, tasks]
    )
    available = max(0, limit - len(fixed.encode("utf-8")))

    previous_text = previous.strip() if previous else "No previous summary was available."
    previous_budget = min(available, max(64, available // 3))
    bounded_previous = truncate_text(previous_text, previous_budget)
    recent_budget = max(
        0,
        available - len(bounded_previous.encode("utf-8")),
    )

    recent_lines: list[str] = []
    remaining = recent_budget
    for entry in reversed(visible_tail):
        line = compact_entry_for_prompt(entry)
        separator_bytes = 1 if recent_lines else 0
        line_bytes = len(line.encode("utf-8"))
        if line_bytes + separator_bytes <= remaining:
            recent_lines.append(line)
            remaining -= line_bytes + separator_bytes
            continue
        if remaining > separator_bytes:
            recent_lines.append(truncate_text(line, remaining - separator_bytes))
        break
    recent = "\n".join(recent_lines)
    if not recent and recent_budget:
        recent = truncate_text(
            "No recent model-visible entries were available.",
            recent_budget,
        )

    result = "\n\n".join(
        [
            recent_header,
            recent,
            prior_header,
            bounded_previous,
            tasks_header,
            tasks,
        ]
    )
    return truncate_text(result, limit)
