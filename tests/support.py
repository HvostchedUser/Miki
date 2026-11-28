"""Small event collector adapter for focused behavioral assertions."""

from miki import Events
from miki.common import maybe_await

FIELDS = {
    "text": ("text",),
    "reasoning": ("text",),
    "tool_start": ("call",),
    "tool_call_text": ("call", "preview"),
    "tool_output": ("call", "text", "stream"),
    "tool_result": ("call", "result"),
    "synthetic_user": ("entry",),
    "context_change": ("before", "after"),
    "context_usage": ("usage",),
    "compaction_start": ("info",),
    "compaction_prompt": ("info",),
    "compaction_reasoning": ("text",),
    "compaction_text": ("text",),
    "compaction_end": ("info",),
    "hook": ("info",),
    "notification": ("info",),
}


def observe(**callbacks):
    async def receive(event):
        callback = callbacks.get("on_" + event.kind)
        if callback:
            args = [event.data[name] for name in FIELDS[event.kind]]
            if event.kind == "tool_result":
                args[1] = args[1].text
            await maybe_await(callback(*args))
        if event.kind == "tool_result" and callbacks.get("on_tool_result_detail"):
            await maybe_await(
                callbacks["on_tool_result_detail"](event.data["call"], event.data["result"])
            )

    kinds = {name.removeprefix("on_").removesuffix("_detail") for name in callbacks}
    return Events(receive, kinds=kinds)
