"""The provider client contract. Each stateful client belongs to one session."""

from __future__ import annotations

from typing import Any

from .common import json_dumps


def reasoning_text_from_delta(delta: dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning", "thinking", "reasoning_text"):
        value = delta.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            return value
        return json_dumps(value)
    return ""


class ModelClient:
    """Override stream_chat; optional metadata methods have portable defaults.

    Streams use Chat Completions-shaped deltas. With independent=True a request
    must neither read nor advance the client's remote conversation state.
    Provider state is an opaque, JSON-serializable value in stream chunks.
    """

    model: str = ""

    def configure_session(self, session: str) -> None:
        pass

    def list_models(self) -> list[dict[str, Any]]:
        return []

    def context_window_for_model(self, model=None) -> int | None:
        return None

    def token_count(self, text: str, model=None) -> int | None:
        return None

    def session_token_count(self, messages, model=None) -> int | None:
        return None

    async def stream_chat(
        self,
        messages,
        tools=None,
        model=None,
        tool_choice=None,
        *,
        independent=False,
        max_output_tokens=None,
        max_retries=None,
    ):
        raise NotImplementedError
        yield  # Make the contract an async iterator even without an implementation.

    async def complete_text(
        self,
        messages,
        model=None,
        tools=None,
        tool_choice=None,
        *,
        max_output_tokens=None,
        max_retries=None,
    ) -> str:
        from contextlib import aclosing

        text, reasoning = [], []
        async with aclosing(
            self.stream_chat(
                messages,
                tools=tools,
                model=model,
                tool_choice=tool_choice,
                independent=True,
                max_output_tokens=max_output_tokens,
                max_retries=max_retries,
            )
        ) as stream:
            async for chunk in stream:
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                text.append(delta.get("content") or "")
                reasoning.append(reasoning_text_from_delta(delta))
        return "".join(text) or "".join(reasoning)
