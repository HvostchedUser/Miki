from __future__ import annotations

import asyncio
import json
import os
import tempfile
import textwrap
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import miki
from miki import (
    HookEvent,
    HookInterrupt,
    JsonlSession,
    ModelClient,
    Provider,
    ProviderCompactionResult,
    StreamEvent,
    StreamInterrupt,
    ToolContext,
    ToolResult,
    as_tool,
    create_agent,
    data_url_for_image,
    default_compact,
    parse_tool_arguments,
    register_provider,
    tool_schema,
    unregister_provider,
    user_content,
)
from miki.client import (
    DEFAULT_MODEL,
    context_window_from_model_metadata,
    vision_context_window_from_model_metadata,
)
from miki.core import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_SYSTEM_PROMPT,
    maybe_await,
)
from miki.shell import sh as default_shell
from miki.terminal import context_injections
from miki.tools import tool_parameters
from tests.support import observe


class FakeClient(ModelClient):
    def __init__(
        self,
        streams: list[list[dict[str, Any]] | Exception] | None = None,
        completion: str = "summary text",
        completions: list[str] | None = None,
        models: list[dict[str, Any]] | None = None,
        token_counter: Any = None,
    ):
        self.streams = streams or []
        self.completion = completion
        self.completions = completions or []
        self.models = models or [{"id": "fake"}]
        self.token_counter = token_counter
        self.tokenize_calls: list[str] = []
        self.complete_messages: list[list[dict[str, Any]]] = []
        self.stream_messages: list[list[dict[str, Any]]] = []
        self.stream_models: list[str | None] = []
        self.stream_tools: list[list[dict[str, Any]] | None] = []
        self.stream_tool_choices: list[str | dict[str, Any] | None] = []
        self.complete_tools: list[list[dict[str, Any]] | None] = []
        self.complete_tool_choices: list[str | dict[str, Any] | None] = []
        self.complete_output_limits: list[int | None] = []
        self.stream_output_limits: list[int | None] = []
        self.complete_retry_limits: list[int | None] = []
        self.stream_retry_limits: list[int | None] = []

    async def stream_chat(
        self,
        messages,
        tools=None,
        model=None,
        tool_choice=None,
        *,
        max_output_tokens=None,
        max_retries=None,
        independent=False,
    ):
        if independent:
            text = await self.complete_text(
                messages,
                model,
                tools,
                tool_choice,
                max_output_tokens=max_output_tokens,
                max_retries=max_retries,
            )
            yield {"choices": [{"delta": {"content": text}}]}
            return
        self.stream_messages.append(messages)
        self.stream_models.append(model)
        self.stream_tools.append(tools)
        self.stream_tool_choices.append(tool_choice)
        self.stream_output_limits.append(max_output_tokens)
        self.stream_retry_limits.append(max_retries)
        if not self.streams:
            yield {"choices": [{"delta": {"content": "done"}}]}
            return
        stream = self.streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        for chunk in stream:
            yield chunk

    async def complete_text(
        self,
        messages,
        model=None,
        tools=None,
        tool_choice=None,
        *,
        max_output_tokens=None,
        max_retries=None,
    ):
        self.complete_messages.append(messages)
        self.complete_tools.append(tools)
        self.complete_tool_choices.append(tool_choice)
        self.complete_output_limits.append(max_output_tokens)
        self.complete_retry_limits.append(max_retries)
        if self.completions:
            return self.completions.pop(0)
        return self.completion

    def list_models(self):
        return self.models

    def context_window_for_model(self, model=None):
        wanted = model or "fake"
        selected = next((item for item in self.models if item.get("id") == wanted), None)
        if selected is None and len(self.models) == 1:
            selected = self.models[0]
        return context_window_from_model_metadata(selected or {})

    def token_count(self, text, model=None):
        self.tokenize_calls.append(text)
        if self.token_counter is None:
            return None
        return self.token_counter(text)


class SessionTests(unittest.TestCase):
    def test_package_exports_minimal_framework_helpers(self):
        async def sample(value: str) -> str:
            return value

        self.assertEqual(as_tool("sample", sample).name, "sample")
        self.assertEqual(tool_schema("sample", sample)["function"]["name"], "sample")
        self.assertEqual(parse_tool_arguments({"function": {"arguments": '{"x":1}'}}), {"x": 1})
        self.assertEqual(user_content("hello"), "hello")
        self.assertTrue(callable(default_compact))
        self.assertEqual(HookEvent("tool", "before", {}).target, "tool")
        self.assertEqual(StreamEvent("text", "x", "x").kind, "text")
        hook_event = HookEvent("tool", "before", {})
        hook_event.notify("**visible only to the user**")
        self.assertEqual(hook_event._take_notifications(), ["**visible only to the user**"])
        self.assertTrue(issubclass(HookInterrupt, RuntimeError))
        self.assertTrue(issubclass(StreamInterrupt, RuntimeError))
        self.assertEqual(ToolResult("x").text, "x")
        self.assertEqual(ToolContext.__name__, "ToolContext")
        self.assertFalse(hasattr(miki, "sh"))

    def test_jsonl_session_appends_and_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            session = JsonlSession.load(path)
            session.append({"type": "user", "text": "hello"})
            loaded = JsonlSession.load(path)
            self.assertEqual(loaded.entries()[0]["id"], 0)
            self.assertEqual(loaded.entries()[0]["text"], "hello")

    def test_jsonl_session_append_uses_max_existing_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            path.write_text('{"id":10,"type":"user","text":"old"}\n', encoding="utf-8")
            session = JsonlSession.load(path)
            entry = session.append({"type": "user", "text": "new"})
            self.assertEqual(entry["id"], 11)

    def test_next_id_tracks_only_committed_integer_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            path.write_text('{"id":"legacy"}\n', encoding="utf-8")
            session = JsonlSession.load(path)
            session.append({"id": "imported"})
            self.assertEqual(session.next_id(), 2)
            session.append({"id": -3})
            self.assertEqual(session.next_id(), -2)
            session.append({"id": 10})
            session.append({"id": 4})
            with patch.object(Path, "open", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    session.append({"id": 99})
            self.assertEqual(session.append({"type": "user"})["id"], 11)
            self.assertEqual(JsonlSession.load(path).next_id(), 12)

    def test_next_id_sees_entries_appended_by_a_custom_store(self):
        class StoreSession(JsonlSession):
            def append(self, entry):
                stored = dict(entry)
                stored.setdefault("id", self.next_id())
                self._entries.append(stored)
                return stored

        session = StoreSession("unused.jsonl", [{"id": 8}])
        self.assertEqual(session.append({})["id"], 9)
        session.append({"id": 21})
        self.assertEqual(session.append({})["id"], 22)

    def test_latest_compact_controls_active_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(5):
                session.append({"type": "user", "text": str(i)})
            session.append({"type": "compact", "first_kept": 3, "summary": "earlier work"})
            self.assertEqual([entry["text"] for entry in session.active_entries()], ["3", "4"])
            self.assertEqual(session.latest_summary(), "earlier work")

    def test_split_for_compaction_keeps_at_least_one_raw_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "old"})
            session.append({"type": "assistant", "text": "new"})
            old, keep = session.split_for_compaction(keep_last=20)
            self.assertEqual([entry["text"] for entry in old], ["old"])
            self.assertEqual([entry["text"] for entry in keep], ["new"])

    def test_split_for_compaction_preserves_tool_call_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "old"})
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "echo",
                    "args": {"text": "hi"},
                    "result": "hi",
                }
            )
            session.append({"type": "assistant", "text": "done"})
            old, keep = session.split_for_compaction(keep_last=2)
            self.assertEqual([entry["type"] for entry in old], ["user"])
            self.assertEqual([entry["type"] for entry in keep], ["assistant", "tool", "assistant"])


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_bundled_image_extension_opens_images_in_a_tool_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("first.png", "second.png"):
                (root / name).write_bytes(b"\x89PNG\r\n\x1a\n")
            calls = [
                {
                    "index": index,
                    "id": f"call_{index}",
                    "function": {
                        "name": "view_image",
                        "arguments": json.dumps({"path": path}),
                    },
                }
                for index, path in enumerate(("first.png", "second.png"))
            ]
            client = FakeClient(streams=[
                [{"choices": [{"delta": {"tool_calls": calls}}]}],
                [{"choices": [{"delta": {"content": "I can see both."}}]}],
            ])
            agent = create_agent(config=False, cwd=root, client=client)
            self.addAsyncCleanup(agent.aclose)

            self.assertEqual(await agent.run("Inspect both pictures"), "I can see both.")
            self.assertIn("miki.view_image", agent.extension_sources)
            next_messages = client.stream_messages[1][-4:]
            self.assertEqual([m["role"] for m in next_messages], ["tool", "tool", "user", "user"])
            self.assertEqual(
                [message["content"] for message in next_messages[:2]],
                [f"Loading image: {root / name}" for name in ("first.png", "second.png")],
            )
            for message, name in zip(next_messages[2:], ("first.png", "second.png")):
                label, image = message["content"]
                self.assertIn(str(root / name), label["text"])
                self.assertEqual(image["image_url"]["url"], data_url_for_image(root / name))
            self.assertTrue((await agent.call_tool("view_image", {"path": "missing.png"})).is_error)

    async def test_agent_defaults_to_neutral_openai_configuration(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )
            self.assertEqual(agent.model, DEFAULT_MODEL)
            self.assertEqual(agent.context_window, DEFAULT_CONTEXT_WINDOW)
            self.assertEqual(agent.reasoning_history, "strip")
            self.assertEqual(agent.system_prompt, DEFAULT_SYSTEM_PROMPT)
            self.assertIn("always use feminine forms", agent.system_prompt)

    async def test_extension_system_blocks_preserve_default_feminine_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    agent.prompt('Coding Rules', 'Use the extension tools when useful.')\n",
                encoding="utf-8",
            )
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(),
                extensions=[str(ext)],
            )

            self.assertTrue(agent.system_prompt.startswith(DEFAULT_SYSTEM_PROMPT))
            self.assertIn("always use feminine forms", agent.system_prompt)
            self.assertIn("## Coding Rules", agent.system_prompt)

    async def test_agent_detects_context_window_from_model_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(models=[{"id": "fake", "metadata": {"max_model_len": 12345}}])
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=client,
                model="fake",
            )
            self.assertEqual(agent.context_window, 12345)

    def test_context_window_metadata_parser_handles_common_shapes(self):
        self.assertEqual(
            context_window_from_model_metadata({"id": "m", "meta": {"context": 32768}}), 32768
        )
        self.assertEqual(context_window_from_model_metadata({"context_length": "4096"}), 4096)
        self.assertEqual(context_window_from_model_metadata({"model_info": {"n_ctx": 8192}}), 8192)
        self.assertIsNone(context_window_from_model_metadata({"id": "plain"}))

    def test_vision_context_window_metadata_parser_keeps_separate_ceiling(self):
        metadata = {
            "id": "multimodal",
            "meta": {"context": 147_456, "vision_context": 98_304},
        }
        self.assertEqual(context_window_from_model_metadata(metadata), 147_456)
        self.assertEqual(
            vision_context_window_from_model_metadata(metadata),
            98_304,
        )
        self.assertIsNone(
            vision_context_window_from_model_metadata(
                {"id": "text-only", "meta": {"context": 32_768}}
            )
        )

    async def test_agent_uses_model_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset = Path(tmp) / "model.toml"
            preset.write_text(
                'model = "preset-model"\n'
                "context_window = 4321\n"
                'compaction_model = "compact-model"\n'
                'reasoning_history = "preserve"\n'
                "[extra_body.chat_template_kwargs]\n"
                "preserve_thinking = true\n",
                encoding="utf-8",
            )
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), preset=preset
            )
            self.assertEqual(agent.model, "preset-model")
            self.assertEqual(agent.context_window, 4321)
            self.assertEqual(agent.compaction_model, "compact-model")
            self.assertEqual(agent.reasoning_history, "preserve")
            self.assertEqual(
                agent.client.extra_body["chat_template_kwargs"], {"preserve_thinking": True}
            )

    async def test_reasoning_history_can_be_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hi"})
            session.append({"type": "assistant", "text": "answer", "reasoning": "private"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(),
                reasoning_history="strip",
            )
            messages = agent.build_context()
            self.assertNotIn("reasoning_content", messages[-1])

    async def test_reasoning_history_can_be_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hi"})
            session.append({"type": "assistant", "text": "answer", "reasoning": "private"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(),
                reasoning_history="preserve",
                reasoning_field="reasoning",
            )
            messages = agent.build_context()
            self.assertEqual(messages[-1]["reasoning"], "private")

    async def test_reasoning_history_current_turn_only_keeps_after_latest_user(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "old"})
            session.append(
                {"type": "assistant", "text": "old answer", "reasoning": "old reasoning"}
            )
            session.append({"type": "user", "text": "new"})
            session.append({"type": "assistant", "text": "", "reasoning": "new reasoning"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(),
                reasoning_history="current_turn",
            )
            messages = agent.build_context()
            assistant_messages = [message for message in messages if message["role"] == "assistant"]
            self.assertNotIn("reasoning_content", assistant_messages[0])
            self.assertEqual(assistant_messages[1]["reasoning_content"], "new reasoning")

    async def test_agent_context_usage_tokenizes_large_chunks_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "x" * 900})
            client = FakeClient(token_counter=lambda text: 123)
            agent = create_agent(config=False, session=session, client=client, context_window=1_000)

            agent.add_tool("large_schema", lambda: "", description="x" * 700)
            self.assertEqual(agent.context_usage()["estimated_tokens"], 246)
            self.assertEqual(agent.context_usage()["estimated_tokens"], 246)
            self.assertEqual(len(client.tokenize_calls), 2)

    async def test_agent_token_estimate_counts_inline_images_without_tokenizing_base64(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(token_counter=lambda text: max(1, len(text) // 4))
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=client,
                context_window=32_768,
            )
            short = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "x" * 900},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                    ],
                }
            ]
            large = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "x" * 900},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + "A" * 1_000_000},
                        },
                    ],
                }
            ]

            self.assertEqual(
                agent.estimate_messages_tokens(short),
                agent.estimate_messages_tokens(large),
            )
            self.assertLess(len(client.tokenize_calls[-1]), 2_000)
            self.assertNotIn("data:image", client.tokenize_calls[-1])

    async def test_agent_token_estimate_does_not_materialize_image_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "user",
                    "text": "inspect",
                    "images": [str(Path(tmp) / "large-photo.jpg")],
                }
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            with patch(
                "miki.core.user_content",
                side_effect=AssertionError("image data was materialized"),
            ):
                estimate = agent.estimate_session_tokens(exact=False)

            self.assertGreaterEqual(estimate, 1_024)
            content = agent.build_context(materialize_images=False)[-1]["content"]
            self.assertEqual(content[1]["image_url"]["url"], "[image]")

    async def test_maybe_compact_reports_context_usage_below_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hello"})
            agent = create_agent(
                config=False, session=session, client=FakeClient(), context_window=1_000
            )
            updates: list[dict[str, Any]] = []

            compacted = await agent.maybe_compact(events=observe(on_context_usage=updates.append))

            self.assertFalse(compacted)
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0]["context_window"], 1_000)
            self.assertEqual(updates[0]["compact_at_tokens"], 900)
            self.assertEqual(
                updates[0]["remaining_before_compaction"],
                900 - updates[0]["estimated_tokens"],
            )

    async def test_agent_estimates_model_visible_context_not_raw_log_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            long_content = "x" * 8_000
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {"path": "big.txt", "content": long_content}
                                ),
                            },
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "write",
                    "args": {"path": "big.txt", "content": long_content},
                    "result": "Created big.txt",
                }
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            estimated = agent.estimate_session_tokens(exact=False)
            visible_estimate = agent.estimate_messages_tokens(agent.build_context(), exact=False)
            tool_estimate = agent.estimate_text_tokens(
                json.dumps(
                    agent.tool_schemas(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=repr,
                ),
                exact=False,
            )
            raw_log_estimate = agent.estimate_text_tokens(
                json.dumps(session.active_entries()), exact=False
            )

            self.assertEqual(estimated, visible_estimate + tool_estimate)
            self.assertLess(estimated, raw_log_estimate)

    async def test_agent_estimates_tokens_when_tokenizer_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(token_counter=None)
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )
            text = "x" * 900

            self.assertEqual(agent.estimate_text_tokens(text), 225)
            self.assertEqual(agent.estimate_text_tokens(text), 225)
            self.assertEqual(client.tokenize_calls, [text])

    async def test_call_tool_reuses_tool_hooks_observer_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )
            hook_events: list[tuple[str, str, str, int]] = []
            starts: list[str] = []
            results: list[str] = []

            async def child(value: str):
                return f"child:{value}"

            async def parent(tool_context=None):
                nested = await tool_context.call_tool("child", value="ok")
                return ToolResult(f"parent:{nested.text}", meta={"nested": nested.text})

            def hook(event, _agent):
                hook_events.append(
                    (
                        event.target,
                        event.phase,
                        event.kind,
                        int(event.meta.get("depth", -1)),
                    )
                )

            agent.add_tool("child", child)
            agent.add_tool("parent", parent)
            agent.add_hook("tool.before", hook)
            agent.add_hook("tool.after", hook)
            observer = observe(
                on_tool_start=lambda call: starts.append(call["function"]["name"]),
                on_tool_result=lambda call, result: results.append(
                    f"{call['function']['name']}={result}"
                ),
            )

            result = await agent.call_tool("parent", events=observer)

            self.assertEqual(result.text, "parent:child:ok")
            self.assertEqual(result.meta, {"nested": "child:ok"})
            self.assertEqual(starts, ["parent", "child"])
            self.assertEqual(results, ["child=child:ok", "parent=parent:child:ok"])
            self.assertIn(("tool", "before", "parent", 0), hook_events)
            self.assertIn(("tool", "after", "parent", 0), hook_events)
            self.assertIn(("tool", "before", "child", 1), hook_events)
            self.assertIn(("tool", "after", "child", 1), hook_events)
            self.assertEqual(agent.session.entries(), [])

    async def test_build_context_uses_summary_and_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "old"})
            session.append({"type": "compact", "first_kept": 1, "summary": "old summary"})
            session.append({"type": "user", "text": "new"})
            agent = create_agent(config=False, session=session, client=FakeClient())
            messages = agent.build_context()
            self.assertNotIn("old summary", messages[0]["content"])
            self.assertEqual(messages[1]["role"], "user")
            self.assertIn("<miki-memory>", messages[1]["content"])
            self.assertIn("old summary", messages[1]["content"])
            self.assertFalse(any(message.get("content") == "old" for message in messages[2:]))
            self.assertTrue(any(message.get("content") == "new" for message in messages[2:]))

    async def test_unusable_provider_checkpoint_falls_back_to_portable_summary(self):
        class BrokenAdapter:
            def accepts_checkpoint(self, _state):
                raise RuntimeError("checkpoint validation failed")

        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "retained"})
            session.append(
                {
                    "type": "compact",
                    "first_kept": 0,
                    "summary": "portable recovery memory",
                    "provider_state": {"opaque": "must-not-leak"},
                }
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            without_adapter = json.dumps(agent.build_context(), ensure_ascii=False)
            self.assertIn("portable recovery memory", without_adapter)
            self.assertNotIn("must-not-leak", without_adapter)

            agent.compaction_adapter = BrokenAdapter()
            broken_adapter = json.dumps(agent.build_context(), ensure_ascii=False)
            self.assertIn("portable recovery memory", broken_adapter)
            self.assertNotIn("must-not-leak", broken_adapter)

    async def test_compaction_boundary_keeps_valid_tool_call_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "old"})
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "echo",
                    "args": {"text": "hi"},
                    "result": "hi",
                }
            )
            session.append({"type": "assistant", "text": "done"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(completion="old summary"),
                keep_last=2,
            )

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            compact = session.latest_compact()
            self.assertEqual(compact["first_kept"], 1)
            messages = agent.build_context()
            self.assertEqual(
                [message["role"] for message in messages[2:]], ["assistant", "tool", "assistant"]
            )
            self.assertEqual(messages[2]["tool_calls"][0]["id"], "call_1")
            self.assertEqual(messages[3]["tool_call_id"], "call_1")

    async def test_build_context_preserves_valid_tool_message_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "echo",
                    "args": {"text": "hi"},
                    "result": "hi",
                }
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            messages = agent.build_context()
            self.assertEqual([message["role"] for message in messages[1:]], ["assistant", "tool"])
            self.assertEqual(messages[2]["tool_call_id"], "call_1")

    async def test_build_context_sanitizes_malformed_historical_tool_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": '{"path":"x","content":"unterminated',
                            },
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "write",
                    "args": {},
                    "result": "failed",
                }
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            messages = agent.build_context()
            self.assertEqual([message["role"] for message in messages[1:]], ["assistant", "tool"])
            safe_args = json.loads(messages[1]["tool_calls"][0]["function"]["arguments"])
            self.assertTrue(safe_args["_miki_invalid_tool_call"])
            self.assertIn("unterminated", safe_args["raw_excerpt"])
            self.assertEqual(messages[2]["tool_call_id"], "call_1")

    async def test_build_context_converts_orphan_tool_to_assistant_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "echo",
                    "args": {"text": "hi"},
                    "result": "hi",
                }
            )
            session.append(
                {"type": "compact", "first_kept": 1, "summary": "assistant tool call summarized"}
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            messages = agent.build_context()
            self.assertEqual(messages[2]["role"], "assistant")
            self.assertIn(
                "Tool result without matching raw assistant tool call", messages[2]["content"]
            )
            self.assertIn("hi", messages[2]["content"])

    async def test_build_context_encodes_images_as_data_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "inspect", "images": [str(image)]})
            agent = create_agent(config=False, session=session, client=FakeClient())
            content = agent.build_context()[1]["content"]
            self.assertEqual(content[0], {"type": "text", "text": "inspect"})
            self.assertEqual(content[1]["type"], "image_url")
            self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(content[1]["image_url"]["url"], data_url_for_image(image))
            detailed = user_content("inspect", [str(image)], detail="high")
            self.assertEqual(detailed[1]["image_url"]["detail"], "high")

    async def test_build_context_projects_tool_images_to_next_model_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "view_image",
                                "arguments": f'{{"path":"{image}"}}',
                            },
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "view_image",
                    "args": {"path": str(image)},
                    "result": f"Loading image: {image}",
                    "meta": {"images": [str(image)], "image_detail": "high"},
                }
            )
            agent = create_agent(config=False, session=session, client=FakeClient())

            messages = agent.build_context()
            self.assertEqual(
                [message["role"] for message in messages[1:]], ["assistant", "tool", "user"]
            )
            self.assertEqual(messages[2]["tool_call_id"], "call_1")
            content = messages[3]["content"]
            self.assertIn("Image attachment from tool `view_image`", content[0]["text"])
            self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(content[1]["image_url"]["detail"], "high")

    async def test_extension_can_mutate_tools_and_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                textwrap.dedent(
                    "\n"
                    "                    def setup(agent):\n"
                    '                        agent.remove("tool", "sh")\n'
                    "                        async def hello(name: str):\n"
                    '                            return "hello " + name\n'
                    '                        agent.tool("hello", hello)\n'
                    "                        def hook(event, agent):\n"
                    '                            event.value["messages"].append({"role": "system", "content": "hooked"})\n'
                    '                        agent.hook("generation.before", hook)\n'
                    "                    "
                ),
                encoding="utf-8",
            )
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(),
                extensions=[str(ext)],
            )
            self.assertNotIn("sh", agent.tools)
            self.assertIn("hello", agent.tools)
            messages = agent.build_context()
            event = HookEvent(
                "generation", "before", {"messages": messages, "model": agent.model, "tools": []}
            )
            for hook in agent.hooks["generation"]["before"]:
                await maybe_await(hook(event, agent))
            messages = event.value["messages"]
            self.assertEqual(messages[-1]["content"], "hooked")

    async def test_default_shell_tool_comes_from_default_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )
            self.assertIn("sh", agent.tools)
            tool = as_tool("sh", agent.tools["sh"])
            self.assertEqual(tool.func.__module__, "miki.shell")
            schema = tool_parameters(tool)
            self.assertIn("command", schema["properties"])
            self.assertNotIn("on_output", schema["properties"])

    async def test_default_shell_starts_from_agent_launch_cwd(self):
        original = os.getcwd()
        with (
            tempfile.TemporaryDirectory() as launch_tmp,
            tempfile.TemporaryDirectory() as other_tmp,
        ):
            try:
                os.chdir(launch_tmp)
                agent = create_agent(
                    config=False,
                    session=JsonlSession.load(Path(launch_tmp) / "s.jsonl"),
                    client=FakeClient(),
                )
                os.chdir(other_tmp)
                result = await as_tool("sh", agent.tools["sh"])(command="pwd")
            finally:
                os.chdir(original)
        self.assertIn(str(Path(launch_tmp).resolve()), result.text)
        self.assertNotIn(str(Path(other_tmp).resolve()), result.text)

    async def test_default_shell_normalizes_timeout_and_reaps_every_error_path(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            completed = await default_shell("printf ready", timeout="1")
            timed_out = await default_shell("sleep 1", timeout="0.01")
            with self.assertRaisesRegex(ValueError, "positive number of seconds"):
                await default_shell("printf never-started", timeout="not-a-number")
        self.assertIn("ready", completed.text)
        self.assertIn("timed out after 0.01s", timed_out.text)
        self.assertFalse(
            [warning for warning in caught if issubclass(warning.category, RuntimeWarning)],
            caught,
        )

    @unittest.skipIf(os.name == "nt", "POSIX process groups are not available")
    async def test_default_shell_timeout_reaps_descendant_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            result = await default_shell(
                f"sleep 30 & echo $! > {pid_file}; wait",
                timeout=0.05,
            )
            self.assertIn("timed out", result.text)
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    async def test_agent_has_session_runtime_state_and_context_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hello"})
            agent = create_agent(
                config=False, session=session, client=FakeClient(), context_window=1000
            )
            agent.state.setdefault("little", {})["read_files"] = set()
            usage = agent.context_usage()
            self.assertIn("little", agent.state)
            self.assertEqual(agent.compact_threshold, 0.90)
            self.assertGreaterEqual(usage["estimated_tokens"], 1)
            self.assertEqual(usage["context_window"], 1000)
            self.assertEqual(usage["remaining_tokens"], 1000 - usage["estimated_tokens"])

    async def test_queue_message_appends_synthetic_user_and_continues_run(self):
        streams = [
            [{"choices": [{"delta": {"content": "bad answer"}}]}],
            [{"choices": [{"delta": {"content": "fixed answer"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )

            def steer(event, agent):
                if not agent.state.get("steered"):
                    agent.state["steered"] = True
                    agent.queue_message(
                        "Please fix the previous answer.", priority="high", kind="steer"
                    )

            synthetic: list[dict[str, Any]] = []
            agent.add_hook("generation.after", steer)
            observer = observe(on_synthetic_user=synthetic.append)
            self.assertEqual(
                await agent.run("go", events=observer, max_tool_rounds=2), "fixed answer"
            )
            entries = agent.session.entries()
            self.assertEqual(
                [entry["type"] for entry in entries], ["user", "assistant", "user", "assistant"]
            )
            self.assertEqual(entries[2]["text"], "Please fix the previous answer.")
            self.assertTrue(entries[2]["synthetic"])
            self.assertEqual(entries[2]["kind"], "steer")
            self.assertEqual(entries[2]["priority"], "high")
            self.assertEqual(synthetic, [entries[2]])
            self.assertEqual(
                agent.client.stream_messages[1][-1]["content"], "Please fix the previous answer."
            )

    async def test_queue_message_keeps_high_priority_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )
            agent.queue_message("normal", kind="followup")
            agent.queue_message("urgent", priority="high", kind="steer")
            drained = agent._drain_queued_messages()
            self.assertEqual([entry["text"] for entry in drained], ["urgent", "normal"])
            synthetic = [entry for entry in agent.session.entries() if entry.get("synthetic")]
            self.assertEqual([entry["text"] for entry in synthetic], ["urgent", "normal"])
            self.assertEqual([entry["priority"] for entry in synthetic], ["high", "normal"])

    async def test_external_queue_message_can_be_edited_and_removed_by_stable_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )
            agent.queue_message(
                "first draft",
                images=["one.png"],
                kind="steer",
                priority="high",
                queue_id="queue-1",
            )
            agent.queue_message(
                "edited draft",
                images=["two.png"],
                kind="steer",
                priority="high",
                queue_id="queue-1",
            )
            agent.queue_message("remove me", queue_id="queue-2")

            self.assertEqual(agent.queued_message_ids(), ["queue-1", "queue-2"])
            self.assertTrue(agent.remove_queued_message("queue-2"))
            self.assertFalse(agent.remove_queued_message("queue-2"))
            self.assertEqual(agent.queued_message_ids(), ["queue-1"])

            [entry] = agent._drain_queued_messages()
            self.assertEqual(entry["text"], "edited draft")
            self.assertEqual(entry["images"], ["two.png"])
            self.assertEqual(entry["queue_id"], "queue-1")
            self.assertEqual(entry["kind"], "steer")
            self.assertEqual(entry["priority"], "high")

    async def test_synthetic_user_context_is_one_shot_after_assistant_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "real task", "images": []})
            session.append(
                {
                    "type": "user",
                    "text": "one-shot steer",
                    "images": [],
                    "synthetic": True,
                    "kind": "steer",
                }
            )
            session.append({"type": "assistant", "text": "ack", "tool_calls": []})

            messages = create_agent(
                config=False, session=session, client=FakeClient()
            ).build_context()
            user_text = "\n".join(
                str(message.get("content", "")) for message in messages if message["role"] == "user"
            )
            self.assertIn("real task", user_text)
            self.assertNotIn("one-shot steer", user_text)

            fresh = JsonlSession.load(Path(tmp) / "fresh.jsonl")
            fresh.append({"type": "user", "text": "real task", "images": []})
            fresh.append(
                {
                    "type": "user",
                    "text": "pending steer",
                    "images": [],
                    "synthetic": True,
                    "kind": "steer",
                }
            )
            pending = create_agent(config=False, session=fresh, client=FakeClient()).build_context()
            pending_user_text = "\n".join(
                str(message.get("content", "")) for message in pending if message["role"] == "user"
            )
            self.assertIn("pending steer", pending_user_text)

    async def test_generation_stream_hook_can_interrupt_and_queue_message(self):
        streams = [
            [
                {"choices": [{"delta": {"reasoning_content": "too much"}}]},
                {"choices": [{"delta": {"content": "ignored"}}]},
            ],
            [{"choices": [{"delta": {"content": "continued"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )

            def guard(event, agent):
                if event.kind == "reasoning":
                    agent.queue_message("Stop thinking and continue.", priority="high")
                    event.interrupt("thinking budget")

            agent.add_hook("generation.stream", guard)
            self.assertEqual(await agent.run("go", max_tool_rounds=2), "continued")
            entries = agent.session.entries()
            self.assertEqual([entry["type"] for entry in entries], ["user", "user", "assistant"])
            self.assertTrue(entries[1]["synthetic"])
            self.assertEqual(entries[1]["text"], "Stop thinking and continue.")
            self.assertNotIn("ignored", entries[-1]["text"])

    async def test_generation_stream_hook_interrupt_without_queue_aborts_run(self):
        stream = [
            {"choices": [{"delta": {"content": "first"}}]},
            {
                "choices": [{"delta": {"reasoning_content": "plan", "content": " second"}}],
                "provider_state": {"cursor": 2},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream]),
            )

            def guard(event, agent):
                if event.current == "first second":
                    event.interrupt("stop here")

            agent.add_hook("generation.stream", guard)
            with self.assertRaisesRegex(StreamInterrupt, "stop here"):
                await agent.run("go")
            entry = JsonlSession.load(agent.session.path).entries()[-1]
            self.assertEqual(entry["text"], "first")
            self.assertEqual(entry["reasoning"], "plan")
            self.assertEqual(entry["provider_state"], {"cursor": 2})
            self.assertEqual(entry["warning"], "stream_interrupted")
            self.assertEqual(entry["tool_calls"], [])

    async def test_pending_steer_preempts_reasoning_to_tool_before_tool_execution(self):
        streams = [
            [
                {"choices": [{"delta": {"reasoning_content": "plan "}}]},
                {"choices": [{"delta": {"reasoning_content": "the change"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_blocked",
                                        "type": "function",
                                        "function": {
                                            "name": "echo",
                                            "arguments": '{"text":"must not run"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ],
            [{"choices": [{"delta": {"content": "changed course"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )
            executed: list[str] = []
            observed: list[tuple[str, str]] = []

            async def echo(text: str) -> str:
                executed.append(text)
                return text

            def reasoning(value: str) -> None:
                observed.append(("reasoning", value))
                if value == "plan ":
                    agent.queue_message("steer now", priority="high", kind="steer")

            agent.add_tool("echo", echo)
            observer = observe(
                on_reasoning=reasoning,
                on_text=lambda value: observed.append(("text", value)),
                on_tool_call_text=lambda call, event: observed.append(
                    ("tool_call", event["arguments_delta"])
                ),
                on_tool_start=lambda call: observed.append(
                    ("tool_start", call["function"]["name"])
                ),
                on_tool_result=lambda call, result: observed.append(("tool_result", result)),
                on_synthetic_user=lambda entry: observed.append(("synthetic_user", entry["text"])),
            )

            self.assertEqual(
                await agent.run("go", events=observer, max_tool_rounds=3), "changed course"
            )
            self.assertEqual(executed, [])
            self.assertEqual(
                observed,
                [
                    ("reasoning", "plan "),
                    ("reasoning", "the change"),
                    ("synthetic_user", "steer now"),
                    ("text", "changed course"),
                ],
            )
            entries = agent.session.entries()
            self.assertEqual(
                [
                    (
                        entry["type"],
                        entry.get("text", ""),
                        entry.get("reasoning", ""),
                        entry.get("kind", ""),
                    )
                    for entry in entries
                ],
                [
                    ("user", "go", "", ""),
                    ("assistant", "", "plan the change", ""),
                    ("user", "steer now", "", "steer"),
                    ("assistant", "changed course", "", ""),
                ],
            )
            self.assertNotIn("warning", entries[1])
            self.assertFalse(any(entry["type"] == "tool" for entry in entries))

    async def test_pending_steer_preempts_reasoning_to_text_before_next_block(self):
        streams = [
            [
                {"choices": [{"delta": {"reasoning_content": "first "}}]},
                {"choices": [{"delta": {"reasoning_content": "second"}}]},
                {"choices": [{"delta": {"content": "old answer must not appear"}}]},
            ],
            [{"choices": [{"delta": {"content": "new answer"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )
            observed: list[tuple[str, str]] = []

            def reasoning(value: str) -> None:
                observed.append(("reasoning", value))
                if value == "first ":
                    agent.queue_message("answer differently", priority="high", kind="steer")

            observer = observe(
                on_reasoning=reasoning,
                on_text=lambda value: observed.append(("text", value)),
                on_synthetic_user=lambda entry: observed.append(("synthetic_user", entry["text"])),
            )

            self.assertEqual(
                await agent.run("go", events=observer, max_tool_rounds=3), "new answer"
            )
            self.assertEqual(
                observed,
                [
                    ("reasoning", "first "),
                    ("reasoning", "second"),
                    ("synthetic_user", "answer differently"),
                    ("text", "new answer"),
                ],
            )
            entries = agent.session.entries()
            self.assertEqual(
                [entry["type"] for entry in entries], ["user", "assistant", "user", "assistant"]
            )
            self.assertEqual(entries[1].get("reasoning"), "first second")
            self.assertEqual(entries[1].get("text"), "")
            self.assertNotIn("warning", entries[1])
            self.assertEqual(entries[2].get("kind"), "steer")
            self.assertEqual(entries[3].get("text"), "new answer")

    async def test_pending_steer_preserves_text_deltas_until_tool_boundary(self):
        streams = [
            [
                {"choices": [{"delta": {"content": "draft "}}]},
                {"choices": [{"delta": {"content": "continues"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_blocked",
                                        "type": "function",
                                        "function": {"name": "echo", "arguments": '{"text":"no"}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
            ],
            [{"choices": [{"delta": {"content": "replacement"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )
            executed: list[str] = []
            observed: list[tuple[str, str]] = []

            async def echo(text: str) -> str:
                executed.append(text)
                return text

            def text_event(value: str) -> None:
                observed.append(("text", value))
                if value == "draft ":
                    agent.queue_message("replace it", priority="high", kind="steer")

            agent.add_tool("echo", echo)
            observer = observe(
                on_text=text_event,
                on_tool_start=lambda call: observed.append(
                    ("tool_start", call["function"]["name"])
                ),
                on_synthetic_user=lambda entry: observed.append(("synthetic_user", entry["text"])),
            )

            self.assertEqual(
                await agent.run("go", events=observer, max_tool_rounds=3), "replacement"
            )
            self.assertEqual(executed, [])
            self.assertEqual(
                observed,
                [
                    ("text", "draft "),
                    ("text", "continues"),
                    ("synthetic_user", "replace it"),
                    ("text", "replacement"),
                ],
            )
            entries = agent.session.entries()
            self.assertEqual(
                [entry["type"] for entry in entries], ["user", "assistant", "user", "assistant"]
            )
            self.assertEqual(entries[1].get("text"), "draft continues")
            self.assertNotIn("warning", entries[1])
            self.assertFalse(any(entry["type"] == "tool" for entry in entries))

    async def test_pending_steer_queued_during_tool_waits_for_result_then_inserts(self):
        streams = [
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_echo",
                                        "type": "function",
                                        "function": {
                                            "name": "echo",
                                            "arguments": '{"text":"work"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ],
            [
                {"choices": [{"delta": {"reasoning_content": "reconsider "}}]},
                {"choices": [{"delta": {"content": "done"}}]},
            ],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )
            executed: list[str] = []
            observed: list[tuple[str, str]] = []

            async def echo(text: str) -> str:
                executed.append(text)
                agent.queue_message("steer after result", priority="high", kind="steer")
                return f"result:{text}"

            agent.add_tool("echo", echo)
            observer = observe(
                on_tool_start=lambda call: observed.append(
                    ("tool_start", call["function"]["name"])
                ),
                on_tool_result=lambda call, result: observed.append(("tool_result", result)),
                on_synthetic_user=lambda entry: observed.append(("synthetic_user", entry["text"])),
                on_reasoning=lambda value: observed.append(("reasoning", value)),
                on_text=lambda value: observed.append(("text", value)),
            )

            self.assertEqual(await agent.run("go", events=observer, max_tool_rounds=3), "done")
            self.assertEqual(executed, ["work"])
            self.assertEqual(
                observed,
                [
                    ("tool_start", "echo"),
                    ("tool_result", "result:work"),
                    ("synthetic_user", "steer after result"),
                    ("reasoning", "reconsider "),
                    ("text", "done"),
                ],
            )
            entries = agent.session.entries()
            self.assertEqual(
                [entry["type"] for entry in entries],
                ["user", "assistant", "tool", "user", "assistant"],
            )
            self.assertEqual(entries[2].get("result"), "result:work")
            self.assertEqual(entries[3].get("text"), "steer after result")
            self.assertEqual(entries[3].get("kind"), "steer")

    async def test_pending_steer_never_splits_started_tool_json(self):
        streams = [
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_echo",
                                        "type": "function",
                                        "function": {
                                            "name": "echo",
                                            "arguments": '{"text":"',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
                # Providers can interleave a content delta between argument
                # chunks. Once call JSON starts it must still be completed
                # before an urgent steer enters the model context.
                {"choices": [{"delta": {"content": "Working…"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": 'work"}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ],
            [{"choices": [{"delta": {"content": "steered answer"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )
            executed: list[str] = []
            observed_arguments: list[str] = []

            async def echo(text: str) -> str:
                executed.append(text)
                return f"result:{text}"

            def tool_delta(call, event):
                observed_arguments.append(event["arguments_delta"])
                if len(observed_arguments) == 1:
                    agent.queue_message("steer after complete call", priority="high", kind="steer")

            agent.add_tool("echo", echo)
            observer = observe(on_tool_call_text=tool_delta)

            self.assertEqual(
                await agent.run("go", events=observer, max_tool_rounds=3),
                "steered answer",
            )
            self.assertEqual(observed_arguments, ['{"text":"', 'work"}'])
            self.assertEqual(executed, ["work"])
            entries = agent.session.entries()
            tool_index = next(
                index for index, entry in enumerate(entries) if entry["type"] == "tool"
            )
            steer_index = next(
                index
                for index, entry in enumerate(entries)
                if entry["type"] == "user" and entry.get("kind") == "steer"
            )
            self.assertLess(tool_index, steer_index)

    async def test_normal_followup_waits_for_completed_answer_across_tool_round(self):
        streams = [
            [
                {"choices": [{"delta": {"reasoning_content": "use a tool"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_echo",
                                        "type": "function",
                                        "function": {
                                            "name": "echo",
                                            "arguments": '{"text":"work"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ],
            [{"choices": [{"delta": {"content": "original complete"}}]}],
            [{"choices": [{"delta": {"content": "followup complete"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(streams)
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )
            executed: list[str] = []
            observed: list[tuple[str, str]] = []

            async def echo(text: str) -> str:
                executed.append(text)
                return f"result:{text}"

            def reasoning(value: str) -> None:
                observed.append(("reasoning", value))
                agent.queue_message("next request", kind="followup")

            agent.add_tool("echo", echo)
            observer = observe(
                on_reasoning=reasoning,
                on_tool_start=lambda call: observed.append(
                    ("tool_start", call["function"]["name"])
                ),
                on_tool_result=lambda call, result: observed.append(("tool_result", result)),
                on_synthetic_user=lambda entry: observed.append(("synthetic_user", entry["text"])),
                on_text=lambda value: observed.append(("text", value)),
            )

            self.assertEqual(
                await agent.run("go", events=observer, max_tool_rounds=4), "followup complete"
            )
            self.assertEqual(executed, ["work"])
            self.assertEqual(
                observed,
                [
                    ("reasoning", "use a tool"),
                    ("tool_start", "echo"),
                    ("tool_result", "result:work"),
                    ("text", "original complete"),
                    ("synthetic_user", "next request"),
                    ("text", "followup complete"),
                ],
            )
            entries = agent.session.entries()
            self.assertEqual(
                [entry["type"] for entry in entries],
                ["user", "assistant", "tool", "assistant", "user", "assistant"],
            )
            self.assertEqual(entries[3].get("text"), "original complete")
            self.assertEqual(entries[4].get("text"), "next request")
            self.assertEqual(entries[4].get("kind"), "followup")
            second_request_users = [
                message for message in client.stream_messages[1] if message["role"] == "user"
            ]
            third_request_users = [
                message for message in client.stream_messages[2] if message["role"] == "user"
            ]
            self.assertNotIn(
                "next request", [message.get("content") for message in second_request_users]
            )
            self.assertIn(
                "next request", [message.get("content") for message in third_request_users]
            )

    async def test_tool_call_streams_argument_deltas(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "preview", "arguments": '{"script":"ab'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": 'c"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            chunks: list[str] = []
            names: list[str] = []
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def preview(script: str) -> str:
                return f"ran {script}"

            def on_tool_call(call, event):
                chunks.append(event["arguments_delta"])
                names.append(event["tool_name"])

            agent.add_tool("preview", preview)
            self.assertEqual(
                await agent.run("go", events=observe(on_tool_call_text=on_tool_call)), "done"
            )
            self.assertEqual(chunks, ['{"script":"ab', 'c"}'])
            self.assertEqual(names, ["preview", "preview"])

    async def test_generation_before_hook_can_replace_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )
            agent.add_hook(
                "generation.before", lambda event, agent: event.value.update({"messages": []})
            )

            self.assertEqual(await agent.run("go"), "done")
            self.assertEqual(client.stream_messages[0], [])

    async def test_generation_before_context_injections_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )

            def hook(event, agent):
                event.value["messages"][0]["content"] += "\n\n## Extra System\nhidden rule"
                event.value["messages"].append({"role": "user", "content": "injected продолжи"})

            injections: list[dict[str, str]] = []
            agent.add_hook("generation.before", hook)
            observer = observe(
                on_context_change=lambda before, after: injections.extend(
                    context_injections(before, after)
                )
            )
            self.assertEqual(
                await agent.run("go", events=observer),
                "done",
            )
            self.assertEqual(injections[0]["role"], "system")
            self.assertIn("Extra System", injections[0]["content"])
            self.assertEqual(
                injections[1], {"role": "user", "content": "injected продолжи", "change": "added"}
            )
            self.assertEqual(client.stream_messages[0][-1]["content"], "injected продолжи")

    async def test_generation_before_hook_can_change_model_and_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )

            def hook(event, agent):
                event.value["model"] = "hook-model"
                event.value["tools"] = []

            agent.add_hook("generation.before", hook)
            self.assertEqual(await agent.run("go"), "done")
            self.assertEqual(client.stream_models[0], "hook-model")
            self.assertEqual(client.stream_tools[0], [])

    async def test_generation_after_hook_can_patch_assistant_before_save(self):
        stream = [{"choices": [{"delta": {"content": "original"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream]),
            )

            def hook(event, agent):
                event.value["assistant"]["text"] = "patched"

            agent.add_hook("generation.after", hook)
            self.assertEqual(await agent.run("go"), "patched")
            assistant_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "assistant"
            ][0]
            self.assertEqual(assistant_entry["text"], "patched")

    async def test_response_hooks_can_patch_input_and_final_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )

            def before(event, agent):
                event.value["text"] = "rewritten input"

            def after(event, agent):
                event.value["assistant"]["text"] = "rewritten answer"

            agent.add_hook("response.before", before)
            agent.add_hook("response.after", after)
            self.assertEqual(await agent.run("go"), "rewritten answer")
            entries = agent.session.entries()
            self.assertEqual(entries[0]["text"], "rewritten input")
            self.assertEqual(entries[-1]["text"], "rewritten answer")

    async def test_hook_can_interrupt_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )

            def hook(event, agent):
                event.interrupt("no generation")

            agent.add_hook("generation.before", hook)
            with self.assertRaisesRegex(HookInterrupt, "no generation"):
                await agent.run("go")

    async def test_on_hook_reports_hook_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient()
            )

            def add_context(event, agent):
                event.value["messages"].append({"role": "system", "content": "extra"})

            agent.add_hook("generation.before", add_context)
            notices: list[dict[str, Any]] = []
            self.assertEqual(await agent.run("go", events=observe(on_hook=notices.append)), "done")
            self.assertEqual(
                notices,
                [
                    {
                        "target": "generation",
                        "phase": "before",
                        "reason": "user",
                        "kind": "",
                        "hook": "add_context",
                    }
                ],
            )

    async def test_hook_notify_reaches_observer_but_never_model_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )

            def before_generation(event, agent):
                event.notify("## Index ready\n\n- 42 files")

            def during_generation(event, agent):
                if event.kind == "text":
                    event.notify("Stream checkpoint")

            agent.add_hook("generation.before", before_generation)
            agent.add_hook("generation.stream", during_generation)
            notifications: list[dict[str, Any]] = []
            self.assertEqual(
                await agent.run("go", events=observe(on_notification=notifications.append)),
                "done",
            )
            self.assertEqual(
                notifications,
                [
                    {
                        "source": "extension",
                        "text": "## Index ready\n\n- 42 files",
                        "hook": "before_generation",
                        "target": "generation",
                        "phase": "before",
                        "reason": "user",
                        "kind": "",
                    },
                    {
                        "source": "extension",
                        "text": "Stream checkpoint",
                        "hook": "during_generation",
                        "target": "generation",
                        "phase": "stream",
                        "reason": "user",
                        "kind": "text",
                    },
                ],
            )
            model_payload = json.dumps(client.stream_messages, ensure_ascii=False)
            self.assertNotIn("Index ready", model_payload)
            self.assertNotIn("Stream checkpoint", model_payload)
            self.assertNotIn("Index ready", json.dumps(agent.session.entries(), ensure_ascii=False))

    async def test_tool_call_loop_executes_extension_tool(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "final answer"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.add_tool("echo", echo)
            result = await agent.run("go")
            self.assertEqual(result, "final answer")
            entries = agent.session.entries()
            self.assertTrue(
                any(
                    entry.get("type") == "tool" and entry.get("result") == "echo:hi"
                    for entry in entries
                )
            )

    async def test_cancelled_tool_batch_journals_one_result_per_call(self):
        calls = [
            {
                "index": i,
                "id": f"call_{i}",
                "function": {"name": "work", "arguments": json.dumps({"step": i})},
            }
            for i in (0, 1, 2)
        ]
        stream = [{"choices": [{"delta": {"tool_calls": calls}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(config=False, cwd=tmp, client=FakeClient([stream]))
            self.addAsyncCleanup(agent.aclose)
            started = []

            def work(step: int):
                started.append(step)
                if step == 1:
                    raise asyncio.CancelledError()
                return ToolResult("done", meta={"step": step})

            agent.add_tool("work", work)
            with self.assertRaises(asyncio.CancelledError):
                await agent.run("go")

            self.assertEqual(started, [0, 1])
            journal = JsonlSession.load(agent.session.path)
            results = [entry for entry in journal.entries() if entry["type"] == "tool"]
            self.assertEqual(
                [entry["tool_call_id"] for entry in results], ["call_0", "call_1", "call_2"]
            )
            self.assertEqual([entry["is_error"] for entry in results], [False, True, True])
            self.assertEqual(results[0]["meta"], {"step": 0})
            self.assertEqual([entry["args"]["step"] for entry in results], [0, 1, 2])

    async def test_default_run_has_no_tool_round_limit(self):
        streams = []
        for index in range(10):
            streams.append(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": f"call_{index}",
                                            "type": "function",
                                            "function": {
                                                "name": "echo",
                                                "arguments": f'{{"text":"{index}"}}',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            )
        streams.append([{"choices": [{"delta": {"content": "finished"}}]}])
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient(streams),
            )

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.add_tool("echo", echo)
            self.assertEqual(await agent.run("go"), "finished")
            tool_entries = [
                entry for entry in agent.session.entries() if entry.get("type") == "tool"
            ]
            self.assertEqual(len(tool_entries), 10)

    async def test_tool_call_stream_accepts_split_name_and_arguments(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "ec", "arguments": '{"text":"'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"name": "ho", "arguments": 'split"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.add_tool("echo", echo)
            result = await agent.run("go")
            self.assertEqual(result, "done")
            entries = agent.session.entries()
            tool_entries = [entry for entry in entries if entry.get("type") == "tool"]
            self.assertEqual(tool_entries[0]["name"], "echo")
            self.assertEqual(tool_entries[0]["args"], {"text": "split"})
            self.assertEqual(tool_entries[0]["result"], "echo:split")

    async def test_shell_tool_call_text_streams_raw_arguments(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "sh", "arguments": '{"command":"printf '},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": 'hello\\nworld"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            chunks: list[str] = []
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )
            observer = observe(
                on_tool_call_text=lambda call, event: chunks.append(event["arguments_delta"])
            )
            result = await agent.run("go", events=observer)
            self.assertEqual(result, "done")
            self.assertEqual(chunks, ['{"command":"printf ', 'hello\\nworld"}'])

    async def test_tool_call_stream_synthesizes_missing_ids(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "type": "function",
                                    "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            agent = create_agent(
                config=False, session=session, client=FakeClient([stream1, stream2])
            )

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.add_tool("echo", echo)
            self.assertEqual(await agent.run("go"), "done")
            assistant_entry = [
                entry
                for entry in session.entries()
                if entry.get("type") == "assistant" and entry.get("tool_calls")
            ][0]
            tool_entry = [entry for entry in session.entries() if entry.get("type") == "tool"][0]
            call_id = assistant_entry["tool_calls"][0]["id"]
            self.assertRegex(call_id, r"^call_[0-9a-f]{32}_0$")
            self.assertEqual(tool_entry["tool_call_id"], call_id)

            rebuilt = agent.build_context()
            tool_message = [message for message in rebuilt if message["role"] == "tool"][0]
            self.assertEqual(tool_message["tool_call_id"], call_id)

    async def test_reasoning_stream_uses_callback_and_not_final_text(self):
        stream = [
            {"choices": [{"delta": {"reasoning_content": "think "}}]},
            {"choices": [{"delta": {"reasoning": "more "}}]},
            {"choices": [{"delta": {"thinking": "done"}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            reasoning_chunks = []
            text_chunks = []
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream]),
            )

            observer = observe(on_text=text_chunks.append, on_reasoning=reasoning_chunks.append)
            result = await agent.run("go", events=observer)
            self.assertEqual(reasoning_chunks, ["think ", "more ", "done"])
            self.assertEqual(text_chunks, ["answer"])
            self.assertEqual(result, "answer")
            assistant_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "assistant"
            ][0]
            self.assertEqual(assistant_entry["text"], "answer")
            self.assertEqual(assistant_entry["reasoning"], "think more done")
            assistant_message = [
                message for message in agent.build_context() if message["role"] == "assistant"
            ][0]
            self.assertEqual(assistant_message["content"], "answer")
            self.assertNotIn("reasoning", assistant_message)

    async def test_tool_before_hook_can_modify_call_and_log_matches_execution(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "echo",
                                        "arguments": '{"text":"original"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def echo(text: str) -> str:
                return f"echo:{text}"

            def rewrite_call(event, agent):
                call = event.value["call"]
                updated = dict(call)
                updated["function"] = dict(call["function"])
                updated["function"]["arguments"] = '{"text":"rewritten"}'
                event.value["call"] = updated

            def check_tool_result(event, agent):
                self.assertEqual(parse_tool_arguments(event.value["call"]), {"text": "rewritten"})
                event.value["result"].text += ":after"

            agent.add_tool("echo", echo)
            agent.add_hook("tool.before", rewrite_call)
            agent.add_hook("tool.after", check_tool_result)
            self.assertEqual(await agent.run("go"), "done")

            tool_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "tool"
            ][0]
            self.assertEqual(tool_entry["args"], {"text": "rewritten"})
            self.assertEqual(tool_entry["result"], "echo:rewritten:after")
            self.assertFalse(tool_entry["is_error"])

    async def test_tool_can_return_structured_tool_result(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "fail", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def fail() -> ToolResult:
                return ToolResult("failed cleanly", is_error=True, meta={"code": "E_TEST"})

            agent.add_tool("fail", fail)
            results = []
            details = []
            observer = observe(
                on_tool_result=lambda call, result: results.append(result),
                on_tool_result_detail=lambda call, result: details.append(result),
            )
            self.assertEqual(await agent.run("go", events=observer), "done")
            self.assertEqual(results, ["failed cleanly"])
            self.assertEqual(len(details), 1)
            self.assertIsInstance(details[0], ToolResult)
            self.assertEqual(details[0].text, "failed cleanly")
            self.assertTrue(details[0].is_error)
            self.assertEqual(details[0].meta, {"code": "E_TEST"})
            tool_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "tool"
            ][0]
            self.assertEqual(tool_entry["result"], "failed cleanly")
            self.assertTrue(tool_entry["is_error"])
            self.assertEqual(tool_entry["meta"], {"code": "E_TEST"})

    async def test_malformed_streamed_tool_arguments_are_not_executed_or_saved_raw(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write",
                                        "arguments": '{"path":"x","content":"unterminated',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "recovered"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient([stream1, stream2])
            agent = create_agent(
                config=False, session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client
            )
            calls: list[dict[str, Any]] = []

            async def write(path: str, content: str) -> str:
                calls.append({"path": path, "content": content})
                return "written"

            agent.add_tool("write", write)

            self.assertEqual(await agent.run("go"), "recovered")
            self.assertEqual(calls, [])
            assistant_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "assistant"
            ][0]
            safe_args = json.loads(assistant_entry["tool_calls"][0]["function"]["arguments"])
            self.assertTrue(safe_args["_miki_invalid_tool_call"])
            self.assertEqual(
                assistant_entry["invalid_tool_calls"][0]["raw_arguments"],
                '{"path":"x","content":"unterminated',
            )
            tool_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "tool"
            ][0]
            self.assertTrue(tool_entry["is_error"])
            self.assertTrue(tool_entry["meta"]["invalid_tool_arguments"])
            self.assertIn("was not executed", tool_entry["result"])

            assistant_messages = [
                message for message in client.stream_messages[1] if message["role"] == "assistant"
            ]
            json.loads(assistant_messages[0]["tool_calls"][0]["function"]["arguments"])

    async def test_tool_callbacks_see_rewritten_call_and_final_result(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "echo",
                                        "arguments": '{"text":"original"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )
            starts = []
            results = []

            async def echo(text: str) -> str:
                return f"echo:{text}"

            def rewrite_call(event, agent):
                call = event.value["call"]
                updated = dict(call)
                updated["function"] = dict(call["function"])
                updated["function"]["arguments"] = '{"text":"rewritten"}'
                event.value["call"] = updated

            agent.add_tool("echo", echo)
            agent.add_hook("tool.before", rewrite_call)
            agent.add_hook(
                "tool.after",
                lambda event, agent: event.value.update(
                    {"result": event.value["result"].text + ":after"}
                ),
            )
            observer = observe(
                on_tool_start=lambda call: starts.append(parse_tool_arguments(call)),
                on_tool_result=lambda call, result: results.append(
                    (parse_tool_arguments(call), result)
                ),
            )
            await agent.run(
                "go",
                events=observer,
            )
            self.assertEqual(starts, [{"text": "rewritten"}])
            self.assertEqual(results, [({"text": "rewritten"}, "echo:rewritten:after")])

    async def test_shell_tool_output_streams_before_final_result(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "sh",
                                        "arguments": '{"command":"printf first; sleep 0.05; printf second"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )
            events = []
            observer = observe(
                on_tool_output=lambda call, text, stream_name: events.append(
                    ("output", stream_name, text)
                ),
                on_tool_result=lambda call, result: events.append(("result", result)),
            )

            await agent.run(
                "go",
                events=observer,
            )

            self.assertLess(
                next(index for index, event in enumerate(events) if event[0] == "output"),
                next(index for index, event in enumerate(events) if event[0] == "result"),
            )
            self.assertIn("first", "".join(event[2] for event in events if event[0] == "output"))
            self.assertIn("second", "".join(event[2] for event in events if event[0] == "output"))
            self.assertIn("first", events[-1][1])
            self.assertIn("second", events[-1][1])

    async def test_tool_before_hook_can_block_call(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "explode", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def explode() -> str:
                raise AssertionError("blocked tool should not execute")

            agent.add_tool("explode", explode)
            agent.add_hook(
                "tool.before",
                lambda event, agent: event.value.update({"result": "blocked by hook"}),
            )
            self.assertEqual(await agent.run("go"), "done")

            tool_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "tool"
            ][0]
            self.assertEqual(tool_entry["name"], "explode")
            self.assertEqual(tool_entry["result"], "blocked by hook")

    async def test_tool_after_hook_can_set_empty_string(self):
        stream1 = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "echo", "arguments": '{"text":"hi"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream2 = [{"choices": [{"delta": {"content": "done"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = create_agent(
                config=False,
                session=JsonlSession.load(Path(tmp) / "s.jsonl"),
                client=FakeClient([stream1, stream2]),
            )

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.add_tool("echo", echo)
            agent.add_hook("tool.after", lambda event, agent: event.value.update({"result": ""}))
            self.assertEqual(await agent.run("go"), "done")

            tool_entry = [
                entry for entry in agent.session.entries() if entry.get("type") == "tool"
            ][0]
            self.assertEqual(tool_entry["result"], "")

    async def test_compaction_returns_string_summary_entry_and_hooks_can_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(6):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(completion="compact summary"),
                keep_last=2,
            )

            async def patch_compact(event, agent):
                event.value["entry"]["summary"] += "\npatched"

            agent.add_hook("compact.after", patch_compact)
            compacted = await agent.maybe_compact("manual", force=True)
            self.assertTrue(compacted)
            compact = session.latest_compact()
            self.assertIsInstance(compact["summary"], str)
            self.assertIn("patched", compact["summary"])
            self.assertEqual(compact["first_kept"], 4)

    async def test_compact_before_hook_can_skip_compaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(completion="compact summary"),
                keep_last=1,
            )

            def skip(event, agent):
                event.value["run"] = False

            agent.add_hook("compact.before", skip)
            self.assertFalse(await agent.maybe_compact("manual", force=True))
            self.assertIsNone(session.latest_compact())

    async def test_compact_after_hook_can_set_empty_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(completion="compact summary"),
                keep_last=1,
            )

            def clear_summary(event, agent):
                updated = dict(event.value["entry"])
                updated["summary"] = ""
                event.value["entry"] = updated

            agent.add_hook("compact.after", clear_summary)
            self.assertTrue(await agent.maybe_compact("manual", force=True))
            self.assertEqual(session.latest_compact()["summary"], "")

    async def test_custom_compactor_returns_only_summary_string(self):
        class UnexpectedAdapter:
            def is_available(self):
                raise AssertionError("custom compactor must bypass provider adapter")

        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = create_agent(config=False, session=session, client=FakeClient(), keep_last=1)
            agent.compaction_adapter = UnexpectedAdapter()

            async def custom_compact(agent, session, reason):
                self.assertEqual(reason, "manual")
                self.assertEqual(
                    [entry["text"] for entry in session.active_entries()],
                    [f"entry {i}" for i in range(4)],
                )
                return "custom summary"

            agent.compact = custom_compact
            self.assertTrue(await agent.maybe_compact("manual", force=True))
            compact = session.latest_compact()
            self.assertEqual(compact["summary"], "custom summary")
            self.assertEqual(compact["reason"], "manual")
            self.assertEqual(compact["first_kept"], 3)

    async def test_default_compactor_uses_prefix_preserving_memory_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "oldest goal"})
            session.append(
                {"type": "compact", "first_kept": 1, "summary": "Previous durable summary"}
            )
            session.append({"type": "user", "text": "new fact"})
            session.append({"type": "assistant", "text": "recent state"})
            client = FakeClient(completion="Goal\nKeep working")
            agent = create_agent(config=False, session=session, client=client, keep_last=1)
            old, keep = agent.split_for_compaction("manual")
            expected_prefix = agent.build_context(entries=old)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            messages = client.complete_messages[0]
            instruction = messages[-1]["content"]
            self.assertEqual(messages[:-1], expected_prefix)
            self.assertEqual([entry.get("text") for entry in old], ["new fact"])
            self.assertEqual([entry.get("text") for entry in keep], ["recent state"])
            self.assertEqual(messages[0]["content"], agent.system_prompt)
            self.assertIn("Previous durable summary", messages[1]["content"])
            self.assertIn("new fact", messages[2]["content"])
            self.assertNotIn("recent state", json.dumps(messages, ensure_ascii=False))
            self.assertIn(
                "Condense the supplied session prefix into durable working memory", instruction
            )
            self.assertIn("remaining work", instruction)
            self.assertIn("newest 1 session entries", instruction)
            self.assertEqual(client.complete_tool_choices[0], "none")
            self.assertTrue(client.complete_tools[0])

    async def test_default_compactor_falls_back_on_empty_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "compact", "first_kept": 0, "summary": "previous summary"})
            session.append(
                {
                    "type": "code_goal",
                    "action": "account",
                    "goal": {"objective": "internal goal state"},
                }
            )
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completion="")
            agent = create_agent(config=False, session=session, client=client, keep_last=1)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertIn("## Prior Summary", summary)
            self.assertIn("previous summary", summary)
            self.assertIn("## Recent Activity", summary)
            self.assertNotIn("Compaction fallback summary", summary)
            self.assertNotIn("compaction model returned empty summary", summary)
            self.assertNotIn("code_goal", summary)
            self.assertEqual(len(client.complete_messages), 2)

    async def test_default_compactor_retries_empty_summary_before_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completions=["", "summary after retry"])
            agent = create_agent(config=False, session=session, client=client, keep_last=1)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            self.assertEqual(session.latest_compact()["summary"], "summary after retry")
            self.assertEqual(len(client.complete_messages), 2)
            self.assertIn("retry", client.complete_messages[1][-1]["content"].lower())

    async def test_default_compactor_fallback_compacts_large_tool_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            long_content = "x" * 8_000
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {"path": "big.txt", "content": long_content}
                                ),
                            },
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "write",
                    "args": {"path": "big.txt", "content": long_content},
                    "result": "Created big.txt",
                }
            )
            session.append({"type": "user", "text": "recent"})
            agent = create_agent(
                config=False, session=session, client=FakeClient(completion=""), keep_last=1
            )

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertIn("large text argument: 8000 bytes", summary)
            self.assertNotIn("x" * 2_000, summary)
            original_tool = [entry for entry in session.entries() if entry.get("type") == "tool"][0]
            self.assertEqual(original_tool["args"]["content"], long_content)

    async def test_fallback_memory_keeps_newest_recovery_details_under_tight_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "older-" + ("x" * 20_000)})
            session.append({"type": "assistant", "text": "NEWEST-CRITICAL-DETAIL"})
            session.append({"type": "user", "text": "retained tail"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(completion=""),
                keep_last=1,
                context_window=1_000,
            )

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertIn("NEWEST-CRITICAL-DETAIL", summary)
            self.assertIn("## Prior Summary", summary)
            self.assertLessEqual(
                len(summary.encode("utf-8")),
                agent.compaction_summary_limit("manual"),
            )

    async def test_compaction_can_use_reasoning_stream_when_content_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})

            class ReasoningClient(FakeClient):
                async def stream_chat(self, messages, **kwargs):
                    self.assert_independent = kwargs["independent"]
                    yield {"choices": [{"delta": {"reasoning_content": "summary from reasoning"}}]}

            client = ReasoningClient()
            agent = create_agent(config=False, session=session, client=client, keep_last=1)
            observer = observe(on_compaction_reasoning=lambda text: None)

            self.assertTrue(await agent.maybe_compact("manual", force=True, events=observer))
            self.assertEqual(session.latest_compact()["summary"], "summary from reasoning")

    async def test_default_compactor_preserves_model_visible_tool_output_in_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            long_result = "start-" + ("x" * 10_000) + "-tail"
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append(
                {
                    "type": "assistant",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "sh", "arguments": '{"command":"big"}'},
                        }
                    ],
                }
            )
            session.append(
                {
                    "type": "tool",
                    "tool_call_id": "call_1",
                    "name": "sh",
                    "args": {"command": "big"},
                    "result": long_result,
                }
            )
            session.append({"type": "user", "text": "recent"})
            client = FakeClient(completion="summary")
            agent = create_agent(config=False, session=session, client=client, keep_last=1)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            prompt = json.dumps(client.complete_messages[0], ensure_ascii=False)
            self.assertIn("start-", prompt)
            self.assertIn("-tail", prompt)
            self.assertNotIn("truncated to 4000 bytes", prompt)
            original_tool = [entry for entry in session.entries() if entry.get("type") == "tool"][0]
            self.assertEqual(original_tool["result"], long_result)

    async def test_default_compactor_truncates_oversized_summary_without_repair_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completions=["x" * 3_000, "short repaired summary"])
            agent = create_agent(
                config=False, session=session, client=client, keep_last=1, context_window=1_000
            )

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            compact = session.latest_compact()
            self.assertNotEqual(compact["summary"], "short repaired summary")
            self.assertLessEqual(
                len(compact["summary"].encode("utf-8")),
                agent.compaction_summary_limit("manual"),
            )
            self.assertIn("truncated", compact["summary"])
            self.assertEqual(len(client.complete_messages), 1)
            self.assertEqual(client.complete_tool_choices, ["none"])

    async def test_default_compactor_caps_generated_output_and_omits_uncached_tools_for_other_model(
        self,
    ):
        class UnexpectedAdapter:
            def __init__(self):
                self.calls = 0

            def is_available(self):
                return True

            async def compact(self, _request):
                self.calls += 1
                raise AssertionError("different-model compaction must stay portable")

        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completion="bounded summary")
            agent = create_agent(
                config=False,
                session=session,
                client=client,
                keep_last=1,
                context_window=4_000,
                compaction_model="compact-model",
            )
            adapter = UnexpectedAdapter()
            agent.compaction_adapter = adapter
            agent.add_tool("noop", lambda: None)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            self.assertEqual(adapter.calls, 0)
            self.assertEqual(client.complete_tools, [[]])
            self.assertEqual(client.complete_tool_choices, ["none"])
            self.assertEqual(client.complete_output_limits, [1_112])
            self.assertEqual(client.complete_retry_limits, [0])

    async def test_client_native_method_names_are_not_implicitly_discovered(self):
        class LegacyNamedClient(FakeClient):
            def native_compaction_enabled(self):
                raise AssertionError("legacy capability probe must not run")

            def accepts_compaction_state(self, _state):
                raise AssertionError("legacy checkpoint probe must not run")

            async def compact_context(self, *_args, **_kwargs):
                raise AssertionError("legacy native compaction must not run")

        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for index in range(4):
                session.append({"type": "user", "text": f"entry {index}"})
            client = LegacyNamedClient(completion="portable summary")
            agent = create_agent(config=False, session=session, client=client, keep_last=1)

            self.assertIsNone(agent.compaction_adapter)
            self.assertTrue(await agent.maybe_compact("manual", force=True))
            self.assertEqual(len(client.complete_messages), 1)
            self.assertNotIn("provider_state", session.latest_compact())

    async def test_portable_compaction_only_reads_images_in_the_summary_request(self):
        unavailable = Mock()
        unavailable.is_available.return_value = False
        for adapter in (None, unavailable):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as tmp:
                client = FakeClient()
                agent = create_agent(config=False, cwd=tmp, client=client, keep_last=1)
                self.addAsyncCleanup(agent.aclose)
                agent.compaction_adapter = adapter
                for name in ("old.png", "recent.png"):
                    path = Path(tmp) / name
                    path.write_bytes(b"image fixture")
                    agent.session.append({"type": "user", "text": name, "images": [str(path)]})
                with patch("miki.tools.data_url_for_image", wraps=data_url_for_image) as encode:
                    self.assertTrue(await agent.maybe_compact("manual", force=True))
                encode.assert_called_once_with(str(Path(tmp) / "old.png"))
                self.assertEqual(len(client.complete_messages), 1)
        unavailable.is_available.assert_called_once_with()
        unavailable.compact.assert_not_called()

    async def test_provider_adapter_failure_uses_bounded_text_fallback(self):
        class FailingAdapter:
            def __init__(self, client):
                self.client = client
                self.calls = 0

            def is_available(self):
                return True

            async def compact(self, _request):
                self.calls += 1
                raise RuntimeError("native service unavailable")

            def accepts_checkpoint(self, _state):
                return False

            def replay_message(self, _state):
                raise AssertionError("no checkpoint should be replayed")

            def is_checkpoint_rejection(self, _error):
                return False

        provider = Provider(
            "test-failing-compaction",
            "Test failing compaction",
            FakeClient,
            compaction_adapter_factory=FailingAdapter,
        )
        register_provider(provider)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session = JsonlSession.load(Path(tmp) / "s.jsonl")
                for index in range(4):
                    session.append({"type": "user", "text": f"entry {index}"})
                client = FakeClient(completion="portable summary")
                agent = create_agent(
                    config=False,
                    api=provider.id,
                    session=session,
                    client=client,
                    keep_last=1,
                )

                self.assertTrue(await agent.maybe_compact("manual", force=True))
                self.assertEqual(agent.compaction_adapter.calls, 1)
                self.assertEqual(len(client.complete_messages), 1)
                self.assertNotIn("provider_state", session.latest_compact())
        finally:
            unregister_provider(provider.id)

    async def test_default_compactor_uses_native_checkpoint_without_text_generation(self):
        class NativeClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.compact_messages: list[list[dict[str, Any]]] = []
                self.compact_tools: list[list[dict[str, Any]] | None] = []
                self.compact_reasons: list[str] = []
                self.compact_models: list[str] = []

        class NativeAdapter:
            def __init__(self, client):
                self.client = client

            def is_available(self):
                return True

            def accepts_checkpoint(self, state):
                return state.get("checkpoint_kind") == "test-opaque"

            def replay_message(self, state):
                return {
                    "role": "assistant",
                    "content": "",
                    "provider_state": state,
                }

            def is_checkpoint_rejection(self, _error):
                return False

            async def compact(self, request):
                self.client.compact_messages.append(request.messages)
                self.client.compact_tools.append(request.tools)
                self.client.compact_reasons.append(request.reason)
                self.client.compact_models.append(request.model)
                return ProviderCompactionResult(
                    checkpoint={
                        "checkpoint_kind": "test-opaque",
                        "payload": "opaque-checkpoint",
                    },
                    method="test_native",
                    usage={
                        "input_tokens": 900,
                        "output_tokens": 20,
                        "total_tokens": 920,
                    },
                    latency_ms=7,
                )

        provider = Provider(
            "test-native-compaction",
            "Test native compaction",
            NativeClient,
            compaction_adapter_factory=NativeAdapter,
        )
        register_provider(provider)

        try:
            with tempfile.TemporaryDirectory() as tmp:
                session = JsonlSession.load(Path(tmp) / "s.jsonl")
                session.append({"type": "user", "text": "original objective"})
                session.append(
                    {
                        "type": "assistant",
                        "text": "work so far",
                        "provider_state": {
                            "provider": "codex",
                            "items": [
                                {
                                    "type": "reasoning",
                                    "encrypted_content": "old-opaque-reasoning",
                                }
                            ],
                        },
                    }
                )
                session.append({"type": "user", "text": "latest instruction"})
                client = NativeClient()
                agent = create_agent(
                    config=False,
                    api=provider.id,
                    session=session,
                    client=client,
                    keep_last=1,
                )
                expected_context = agent.build_context()
                expected_tools = agent.tool_schemas()

                self.assertTrue(await agent.maybe_compact("manual", force=True))
                compact = session.latest_compact()
                self.assertEqual(client.compact_messages, [expected_context])
                self.assertEqual(client.compact_tools, [expected_tools])
                self.assertEqual(client.compact_reasons, ["manual"])
                self.assertEqual(client.compact_models, [agent.model])
                self.assertEqual(client.complete_messages, [])
                self.assertEqual(compact["method"], "test_native")
                self.assertEqual(compact["first_kept"], 2)
                self.assertEqual(compact["usage"]["output_tokens"], 20)
                self.assertEqual(compact["latency_ms"], 7)
                self.assertEqual(
                    [entry["text"] for entry in session.active_entries()],
                    ["latest instruction"],
                )
                self.assertIn("original objective", compact["summary"])
                self.assertNotIn("old-opaque-reasoning", compact["summary"])

                context = agent.build_context()
                self.assertEqual(
                    [message["role"] for message in context],
                    ["system", "user", "assistant"],
                )
                self.assertEqual(context[1]["content"], "latest instruction")
                self.assertEqual(
                    context[2]["provider_state"]["payload"],
                    "opaque-checkpoint",
                )
                self.assertNotIn("<miki-memory>", json.dumps(context, ensure_ascii=False))

                reloaded = JsonlSession.load(session.path)
                reloaded.append({"type": "assistant", "text": "post-checkpoint answer"})
                reloaded.append({"type": "user", "text": "second turn"})
                reloaded_context = create_agent(
                    config=False,
                    api=provider.id,
                    session=reloaded,
                    client=client,
                ).build_context()
                self.assertEqual(
                    [message["role"] for message in reloaded_context],
                    ["system", "user", "assistant", "assistant", "user"],
                )
                self.assertEqual(reloaded_context[1]["content"], "latest instruction")
                self.assertEqual(
                    reloaded_context[2]["provider_state"]["checkpoint_kind"],
                    "test-opaque",
                )
                self.assertEqual(reloaded_context[3]["content"], "post-checkpoint answer")
                self.assertEqual(reloaded_context[4]["content"], "second turn")
        finally:
            unregister_provider(provider.id)

    async def test_invalid_native_checkpoint_retries_once_from_portable_summary(self):
        class RejectedCheckpoint(RuntimeError):
            pass

        class RejectingCheckpointClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.checkpoint_available = True

            async def stream_chat(self, messages, tools=None, model=None, tool_choice=None):
                del tools, model, tool_choice
                self.stream_messages.append(messages)
                if self.checkpoint_available:
                    self.checkpoint_available = False
                    raise RejectedCheckpoint("invalid compaction checkpoint")
                yield {"choices": [{"delta": {"content": "recovered"}}]}

        class RejectingAdapter:
            def __init__(self, client):
                self.client = client
                self.classifier_calls = 0

            def is_available(self):
                return True

            async def compact(self, _request):
                return None

            def accepts_checkpoint(self, state):
                return (
                    self.client.checkpoint_available
                    and state.get("checkpoint_kind") == "test-rejected"
                )

            def replay_message(self, state):
                return {
                    "role": "assistant",
                    "content": "",
                    "provider_state": state,
                }

            def is_checkpoint_rejection(self, error):
                self.classifier_calls += 1
                return isinstance(error, RejectedCheckpoint)

        provider = Provider(
            "test-rejected-checkpoint",
            "Test rejected checkpoint",
            RejectingCheckpointClient,
            compaction_adapter_factory=RejectingAdapter,
        )
        register_provider(provider)

        try:
            with tempfile.TemporaryDirectory() as tmp:
                session = JsonlSession.load(Path(tmp) / "s.jsonl")
                session.append({"type": "user", "text": "retained request"})
                session.append(
                    {
                        "type": "compact",
                        "first_kept": 0,
                        "summary": "portable memory",
                        "provider_state": {
                            "checkpoint_kind": "test-rejected",
                            "payload": "expired",
                        },
                    }
                )
                client = RejectingCheckpointClient()
                agent = create_agent(
                    config=False,
                    api=provider.id,
                    session=session,
                    client=client,
                    context_window=16_000,
                )

                self.assertEqual(await agent.run("new request"), "recovered")
                self.assertEqual(len(client.stream_messages), 2)
                self.assertEqual(agent.compaction_adapter.classifier_calls, 1)
                self.assertEqual(
                    [message["role"] for message in client.stream_messages[0]],
                    ["system", "user", "assistant", "user"],
                )
                self.assertEqual(client.stream_messages[0][1]["content"], "retained request")
                self.assertIn("provider_state", client.stream_messages[0][2])
                self.assertEqual(client.stream_messages[0][3]["content"], "new request")
                self.assertEqual(
                    [message["role"] for message in client.stream_messages[1]],
                    ["system", "user", "user", "user"],
                )
                retry_json = json.dumps(client.stream_messages[1], ensure_ascii=False)
                self.assertNotIn("provider_state", retry_json)
                self.assertIn("<miki-memory>", retry_json)
                self.assertIn("portable memory", retry_json)
        finally:
            unregister_provider(provider.id)

    async def test_overflow_native_compaction_trims_tool_output_copy_only(self):
        class NativeClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.compact_messages: list[list[dict[str, Any]]] = []

        class NativeAdapter:
            def __init__(self, client):
                self.client = client

            def is_available(self):
                return True

            def accepts_checkpoint(self, _state):
                return True

            def replay_message(self, state):
                return {
                    "role": "assistant",
                    "content": "",
                    "provider_state": state,
                }

            def is_checkpoint_rejection(self, _error):
                return False

            async def compact(self, request):
                self.client.compact_messages.append(request.messages)
                return ProviderCompactionResult(checkpoint={"checkpoint_kind": "overflow-test"})

        provider = Provider(
            "test-overflow-compaction",
            "Test overflow compaction",
            NativeClient,
            compaction_adapter_factory=NativeAdapter,
        )
        register_provider(provider)

        try:
            with tempfile.TemporaryDirectory() as tmp:
                long_result = "begin-" + ("x" * 20_000) + "-end"
                session = JsonlSession.load(Path(tmp) / "s.jsonl")
                session.append({"type": "user", "text": "do work"})
                session.append(
                    {
                        "type": "assistant",
                        "text": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "sh", "arguments": "{}"},
                            }
                        ],
                    }
                )
                session.append(
                    {
                        "type": "tool",
                        "tool_call_id": "call_1",
                        "name": "sh",
                        "args": {},
                        "result": long_result,
                    }
                )
                session.append({"type": "user", "text": "continue"})
                client = NativeClient()
                agent = create_agent(
                    config=False,
                    api=provider.id,
                    session=session,
                    client=client,
                    context_window=1_000,
                    keep_last=1,
                )

                self.assertTrue(await agent.maybe_compact("overflow", force=True))
                request_json = json.dumps(client.compact_messages[0], ensure_ascii=False)
                self.assertIn("tool output trimmed for overflow compaction", request_json)
                self.assertNotIn("x" * 5_000, request_json)
                stored_tool = next(
                    entry for entry in session.entries() if entry.get("type") == "tool"
                )
                self.assertEqual(stored_tool["result"], long_result)
        finally:
            unregister_provider(provider.id)

    async def test_custom_compactor_summary_is_truncated_to_context_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = create_agent(
                config=False,
                session=session,
                client=FakeClient(),
                keep_last=1,
                context_window=1_000,
            )

            async def custom_compact(agent, session, reason):
                return "x" * 3_000

            agent.compact = custom_compact
            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertLessEqual(
                len(summary.encode("utf-8")), agent.compaction_summary_limit("manual")
            )
            self.assertIn("truncated", summary)

    async def test_context_overflow_compacts_and_retries_same_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(8):
                session.append({"type": "user", "text": f"older {i}"})
            client = FakeClient(
                streams=[
                    RuntimeError("context_length_exceeded: prompt too long"),
                    [{"choices": [{"delta": {"content": "after retry"}}]}],
                ],
                completion="overflow summary",
            )
            agent = create_agent(config=False, session=session, client=client, keep_last=6)
            result = await agent.run("current")
            self.assertEqual(result, "after retry")
            entries = session.entries()
            self.assertEqual([entry["type"] for entry in entries].count("user"), 9)
            compact = session.latest_compact()
            self.assertEqual(compact["reason"], "overflow")
            self.assertEqual(compact["summary"], "overflow summary")
            self.assertLess(compact["first_kept"], len(entries))


if __name__ == "__main__":
    unittest.main()
