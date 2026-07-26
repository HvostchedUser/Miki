from __future__ import annotations

import json
from typing import Any

from .common import json_dumps, truncate_text
from .session import JsonlSession

COMPACTION_TEXT_FIELD_LIMIT = 8_000
COMPACTION_TOOL_RESULT_LIMIT = 4_000
COMPACTION_TOOL_ARGUMENT_LIMIT = 1_500
COMPACTION_ENTRY_LIMIT = 12_000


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


async def default_compact(agent: Any, session: JsonlSession, reason: str = "threshold") -> str:
    old, keep = agent.split_for_compaction(reason)
    if not old:
        return session.latest_summary()

    summary_limit = agent.compaction_summary_limit(reason)
    target_tokens = max(64, summary_limit // 4)
    tools = agent.tool_schemas()
    best_summary = ""
    last_error: Exception = RuntimeError("compaction model returned empty summary")
    attempts = (target_tokens, max(64, int(target_tokens * 0.65)), max(64, int(target_tokens * 0.45)))
    for attempt, tokens in enumerate(attempts):
        messages = agent.build_context(entries=old)
        messages.append(
            {
                "role": "user",
                "content": compaction_instruction(reason, tokens, len(keep), retry=attempt > 0),
            }
        )
        try:
            candidate = (
                await agent.complete_compaction(
                    messages,
                    reason=reason,
                    stage="summary" if attempt == 0 else f"summary_retry_{attempt}",
                    tools=tools,
                    tool_choice="none",
                )
            ).strip()
        except Exception as exc:
            last_error = exc
            continue
        if not candidate:
            last_error = RuntimeError("compaction model returned empty summary")
            continue
        if not best_summary or len(candidate.encode("utf-8")) < len(best_summary.encode("utf-8")):
            best_summary = candidate
        if summary_fits(candidate, summary_limit):
            return candidate
        last_error = RuntimeError(
            f"compaction model returned oversized summary: {len(candidate.encode('utf-8'))} bytes"
        )

    if best_summary:
        return truncate_text(best_summary, summary_limit)
    return fallback_summary(session.latest_summary(), old, last_error)


def fallback_summary(previous: str, entries: list[dict[str, Any]], error: Exception) -> str:
    del error
    visible_tail = [
        entry
        for entry in entries
        if entry.get("type") in {"user", "assistant", "tool"}
    ][-10:]
    tail = compact_entries_for_prompt(visible_tail)
    parts = [
        "## Prior Summary",
        previous.strip() if previous else "No previous summary was available.",
        "## Recent Activity",
        tail if tail else "No recent model-visible entries were available.",
        "## Open Tasks And Next Steps",
        "Continue from the newest raw session entries that remain visible after this checkpoint.",
    ]
    return "\n\n".join(parts)
