from __future__ import annotations

import json
import miki
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from miki import (
    Agent,
    HookEvent,
    HookInterrupt,
    JsonlSession,
    ModelPreset,
    RunObserver,
    StreamEvent,
    StreamInterrupt,
    Tool,
    ToolContext,
    ToolResult,
    as_tool,
    data_url_for_image,
    default_compact,
    load_model_preset,
    parse_tool_arguments,
    tool_schema,
    user_content,
)
from miki.core import DEFAULT_CONTEXT_WINDOW, DEFAULT_MODEL, context_window_from_model_metadata, maybe_await, tool_parameters
from miki.terminal import context_injections


class FakeClient:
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

    async def stream_chat(self, messages, tools=None, model=None, tool_choice=None):
        self.stream_messages.append(messages)
        self.stream_models.append(model)
        self.stream_tools.append(tools)
        self.stream_tool_choices.append(tool_choice)
        if not self.streams:
            yield {"choices": [{"delta": {"content": "done"}}]}
            return
        stream = self.streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        for chunk in stream:
            yield chunk

    async def complete_text(self, messages, model=None, tools=None, tool_choice=None):
        self.complete_messages.append(messages)
        self.complete_tools.append(tools)
        self.complete_tool_choices.append(tool_choice)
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
            session.append({"type": "tool", "tool_call_id": "call_1", "name": "echo", "args": {"text": "hi"}, "result": "hi"})
            session.append({"type": "assistant", "text": "done"})
            old, keep = session.split_for_compaction(keep_last=2)
            self.assertEqual([entry["type"] for entry in old], ["user"])
            self.assertEqual([entry["type"] for entry in keep], ["assistant", "tool", "assistant"])


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_defaults_to_full_context_vision_profile(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())
            self.assertEqual(agent.model, DEFAULT_MODEL)
            self.assertEqual(agent.context_window, DEFAULT_CONTEXT_WINDOW)
            self.assertEqual(agent.reasoning_history, "current_turn")

    async def test_agent_detects_context_window_from_model_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(models=[{"id": "fake", "metadata": {"max_model_len": 12345}}])
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client, model="fake")
            self.assertEqual(agent.context_window, 12345)

    def test_context_window_metadata_parser_handles_common_shapes(self):
        self.assertEqual(context_window_from_model_metadata({"id": "m", "meta": {"context": 32768}}), 32768)
        self.assertEqual(context_window_from_model_metadata({"context_length": "4096"}), 4096)
        self.assertEqual(context_window_from_model_metadata({"model_info": {"n_ctx": 8192}}), 8192)
        self.assertIsNone(context_window_from_model_metadata({"id": "plain"}))

    async def test_agent_uses_model_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset = Path(tmp) / "model.toml"
            preset.write_text(
                'model = "preset-model"\n'
                "context_window = 4321\n"
                'compaction_model = "compact-model"\n'
                'reasoning_history = "preserve"\n'
                '[extra_body.chat_template_kwargs]\n'
                "preserve_thinking = true\n",
                encoding="utf-8",
            )
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), model_preset=preset)
            self.assertEqual(agent.model, "preset-model")
            self.assertEqual(agent.context_window, 4321)
            self.assertEqual(agent.compaction_model, "compact-model")
            self.assertEqual(agent.reasoning_history, "preserve")
            self.assertEqual(agent.client.extra_body["chat_template_kwargs"], {"preserve_thinking": True})

    def test_loads_bundled_model_preset(self):
        preset = load_model_preset("gemma4-26b-a4b-qat")
        self.assertEqual(preset.model, DEFAULT_MODEL)
        self.assertEqual(preset.reasoning_history, "current_turn")

    async def test_reasoning_history_is_preserved_by_qwen_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hi"})
            session.append({"type": "assistant", "text": "answer", "reasoning": "private"})
            messages = Agent(session=session, client=FakeClient(), model_preset="qwen36-35b-a3b").build_context()
            self.assertEqual(messages[-1]["reasoning_content"], "private")

    async def test_reasoning_history_can_be_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hi"})
            session.append({"type": "assistant", "text": "answer", "reasoning": "private"})
            agent = Agent(
                session=session,
                client=FakeClient(),
                model_preset=ModelPreset(reasoning_history="strip"),
            )
            messages = agent.build_context()
            self.assertNotIn("reasoning_content", messages[-1])

    async def test_reasoning_history_can_be_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hi"})
            session.append({"type": "assistant", "text": "answer", "reasoning": "private"})
            agent = Agent(
                session=session,
                client=FakeClient(),
                model_preset=ModelPreset(reasoning_history="preserve", reasoning_field="reasoning"),
            )
            messages = agent.build_context()
            self.assertEqual(messages[-1]["reasoning"], "private")

    async def test_reasoning_history_current_turn_only_keeps_after_latest_user(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "old"})
            session.append({"type": "assistant", "text": "old answer", "reasoning": "old reasoning"})
            session.append({"type": "user", "text": "new"})
            session.append({"type": "assistant", "text": "", "reasoning": "new reasoning"})
            agent = Agent(
                session=session,
                client=FakeClient(),
                model_preset=ModelPreset(reasoning_history="current_turn"),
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
            agent = Agent(session=session, client=client, context_window=1_000)

            self.assertEqual(agent.context_usage()["estimated_tokens"], 123)
            self.assertEqual(agent.context_usage()["estimated_tokens"], 123)
            self.assertEqual(len(client.tokenize_calls), 1)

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
                                "arguments": json.dumps({"path": "big.txt", "content": long_content}),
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
            agent = Agent(session=session, client=FakeClient())

            estimated = agent.estimate_session_tokens(exact=False)
            visible_estimate = agent.estimate_messages_tokens(agent.build_context(), exact=False)
            raw_log_estimate = agent.estimate_text_tokens(json.dumps(session.active_entries()), exact=False)

            self.assertEqual(estimated, visible_estimate)
            self.assertLess(estimated, raw_log_estimate)

    async def test_agent_estimates_tokens_when_tokenizer_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(token_counter=None)
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client)
            text = "x" * 900

            self.assertEqual(agent.estimate_text_tokens(text), 225)
            self.assertEqual(agent.estimate_text_tokens(text), 225)
            self.assertEqual(client.tokenize_calls, [text])

    async def test_call_tool_reuses_tool_hooks_observer_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())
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
            observer = RunObserver(
                on_tool_start=lambda call: starts.append(call["function"]["name"]),
                on_tool_result=lambda call, result: results.append(f"{call['function']['name']}={result}"),
            )

            result = await agent.call_tool("parent", observer=observer)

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
            agent = Agent(session=session, client=FakeClient())
            messages = agent.build_context()
            self.assertNotIn("old summary", messages[0]["content"])
            self.assertEqual(messages[1]["role"], "user")
            self.assertIn("<miki-memory>", messages[1]["content"])
            self.assertIn("old summary", messages[1]["content"])
            self.assertFalse(any(message.get("content") == "old" for message in messages[2:]))
            self.assertTrue(any(message.get("content") == "new" for message in messages[2:]))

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
            session.append({"type": "tool", "tool_call_id": "call_1", "name": "echo", "args": {"text": "hi"}, "result": "hi"})
            session.append({"type": "assistant", "text": "done"})
            agent = Agent(session=session, client=FakeClient(completion="old summary"), keep_last=2)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            compact = session.latest_compact()
            self.assertEqual(compact["first_kept"], 1)
            messages = agent.build_context()
            self.assertEqual([message["role"] for message in messages[2:]], ["assistant", "tool", "assistant"])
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
            session.append({"type": "tool", "tool_call_id": "call_1", "name": "echo", "args": {"text": "hi"}, "result": "hi"})
            agent = Agent(session=session, client=FakeClient())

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
                            "function": {"name": "write", "arguments": '{"path":"x","content":"unterminated'},
                        }
                    ],
                }
            )
            session.append({"type": "tool", "tool_call_id": "call_1", "name": "write", "args": {}, "result": "failed"})
            agent = Agent(session=session, client=FakeClient())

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
            session.append({"type": "tool", "tool_call_id": "call_1", "name": "echo", "args": {"text": "hi"}, "result": "hi"})
            session.append({"type": "compact", "first_kept": 1, "summary": "assistant tool call summarized"})
            agent = Agent(session=session, client=FakeClient())

            messages = agent.build_context()
            self.assertEqual(messages[2]["role"], "assistant")
            self.assertIn("Tool result without matching raw assistant tool call", messages[2]["content"])
            self.assertIn("hi", messages[2]["content"])

    async def test_build_context_encodes_images_as_data_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "inspect", "images": [str(image)]})
            agent = Agent(session=session, client=FakeClient())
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
                            "function": {"name": "view_image", "arguments": f'{{"path":"{image}"}}'},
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
                    "result": f"Attached image for visual inspection: {image}",
                    "meta": {"images": [str(image)], "image_detail": "high"},
                }
            )
            agent = Agent(session=session, client=FakeClient())

            messages = agent.build_context()
            self.assertEqual([message["role"] for message in messages[1:]], ["assistant", "tool", "user"])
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
                    """
                    def setup(agent):
                        del agent.tools["sh"]
                        async def hello(name: str):
                            return "hello " + name
                        agent.tools["hello"] = hello
                        def hook(event, agent):
                            event.value["messages"].append({"role": "system", "content": "hooked"})
                        agent.hooks["generation"]["before"].append(hook)
                    """
                ),
                encoding="utf-8",
            )
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient(), extensions=[str(ext)])
            self.assertNotIn("sh", agent.tools)
            self.assertIn("hello", agent.tools)
            messages = agent.build_context()
            event = HookEvent("generation", "before", {"messages": messages, "model": agent.model, "tools": []})
            for hook in agent.hooks["generation"]["before"]:
                await maybe_await(hook(event, agent))
            messages = event.value["messages"]
            self.assertEqual(messages[-1]["content"], "hooked")

    async def test_default_shell_tool_comes_from_default_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())
            self.assertIn("sh", agent.tools)
            tool = as_tool("sh", agent.tools["sh"])
            self.assertEqual(tool.func.__module__, "miki.default_extensions.shell")
            schema = tool_parameters(tool)
            self.assertIn("command", schema["properties"])
            self.assertNotIn("on_output", schema["properties"])

    async def test_default_shell_starts_from_agent_launch_cwd(self):
        original = os.getcwd()
        with tempfile.TemporaryDirectory() as launch_tmp, tempfile.TemporaryDirectory() as other_tmp:
            try:
                os.chdir(launch_tmp)
                agent = Agent(session=JsonlSession.load(Path(launch_tmp) / "s.jsonl"), client=FakeClient())
                os.chdir(other_tmp)
                result = await as_tool("sh", agent.tools["sh"])(command="pwd")
            finally:
                os.chdir(original)
        self.assertIn(str(Path(launch_tmp).resolve()), result)
        self.assertNotIn(str(Path(other_tmp).resolve()), result)

    async def test_agent_has_session_runtime_state_and_context_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "hello"})
            agent = Agent(session=session, client=FakeClient(), context_window=1000)
            agent.state.setdefault("little", {})["read_files"] = set()
            usage = agent.context_usage()
            self.assertIn("little", agent.state)
            self.assertGreaterEqual(usage["estimated_tokens"], 1)
            self.assertEqual(usage["context_window"], 1000)
            self.assertEqual(usage["remaining_tokens"], 1000 - usage["estimated_tokens"])

    async def test_queue_message_appends_synthetic_user_and_continues_run(self):
        streams = [
            [{"choices": [{"delta": {"content": "bad answer"}}]}],
            [{"choices": [{"delta": {"content": "fixed answer"}}]}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient(streams))

            def steer(event, agent):
                if not agent.state.get("steered"):
                    agent.state["steered"] = True
                    agent.queue_message("Please fix the previous answer.", priority="high", kind="steer")

            synthetic: list[dict[str, Any]] = []
            agent.add_hook("generation.after", steer)
            observer = RunObserver(on_synthetic_user=synthetic.append)
            self.assertEqual(await agent.run("go", observer=observer, max_tool_rounds=2), "fixed answer")
            entries = agent.session.entries()
            self.assertEqual([entry["type"] for entry in entries], ["user", "assistant", "user", "assistant"])
            self.assertEqual(entries[2]["text"], "Please fix the previous answer.")
            self.assertTrue(entries[2]["synthetic"])
            self.assertEqual(entries[2]["kind"], "steer")
            self.assertEqual(entries[2]["priority"], "high")
            self.assertEqual(synthetic, [entries[2]])
            self.assertEqual(agent.client.stream_messages[1][-1]["content"], "Please fix the previous answer.")

    async def test_queue_message_keeps_high_priority_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())
            agent.queue_message("normal", kind="followup")
            agent.queue_message("urgent", priority="high", kind="steer")
            drained = agent._drain_queued_messages()
            self.assertEqual([entry["text"] for entry in drained], ["urgent", "normal"])
            synthetic = [entry for entry in agent.session.entries() if entry.get("synthetic")]
            self.assertEqual([entry["text"] for entry in synthetic], ["urgent", "normal"])
            self.assertEqual([entry["priority"] for entry in synthetic], ["high", "normal"])

    async def test_synthetic_user_context_is_one_shot_after_assistant_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "user", "text": "real task", "images": []})
            session.append({"type": "user", "text": "one-shot steer", "images": [], "synthetic": True, "kind": "steer"})
            session.append({"type": "assistant", "text": "ack", "tool_calls": []})

            messages = Agent(session=session, client=FakeClient()).build_context()
            user_text = "\n".join(str(message.get("content", "")) for message in messages if message["role"] == "user")
            self.assertIn("real task", user_text)
            self.assertNotIn("one-shot steer", user_text)

            fresh = JsonlSession.load(Path(tmp) / "fresh.jsonl")
            fresh.append({"type": "user", "text": "real task", "images": []})
            fresh.append({"type": "user", "text": "pending steer", "images": [], "synthetic": True, "kind": "steer"})
            pending = Agent(session=fresh, client=FakeClient()).build_context()
            pending_user_text = "\n".join(str(message.get("content", "")) for message in pending if message["role"] == "user")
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient(streams))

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
        stream = [{"choices": [{"delta": {"content": "stop"}}]}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream]))

            def guard(event, agent):
                event.interrupt("no stream")

            agent.add_hook("generation.stream", guard)
            with self.assertRaisesRegex(StreamInterrupt, "no stream"):
                await agent.run("go")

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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

            async def preview(script: str) -> str:
                return f"ran {script}"

            def on_tool_call(call, event):
                chunks.append(event["arguments_delta"])
                names.append(event["tool_name"])

            agent.add_tool("preview", preview)
            self.assertEqual(await agent.run("go", observer=RunObserver(on_tool_call_text=on_tool_call)), "done")
            self.assertEqual(chunks, ['{"script":"ab', 'c"}'])
            self.assertEqual(names, ["preview", "preview"])

    async def test_generation_before_hook_can_replace_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client)
            agent.hooks["generation"]["before"].append(lambda event, agent: event.value.update({"messages": []}))

            self.assertEqual(await agent.run("go"), "done")
            self.assertEqual(client.stream_messages[0], [])

    async def test_generation_before_context_injections_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client)

            def hook(event, agent):
                event.value["messages"][0]["content"] += "\n\n## Extra System\nhidden rule"
                event.value["messages"].append({"role": "user", "content": "injected продолжи"})

            injections: list[dict[str, str]] = []
            agent.add_hook("generation.before", hook)
            observer = RunObserver(
                on_context_change=lambda before, after: injections.extend(context_injections(before, after))
            )
            self.assertEqual(
                await agent.run("go", observer=observer),
                "done",
            )
            self.assertEqual(injections[0]["role"], "system")
            self.assertIn("Extra System", injections[0]["content"])
            self.assertEqual(injections[1], {"role": "user", "content": "injected продолжи", "change": "added"})
            self.assertEqual(client.stream_messages[0][-1]["content"], "injected продолжи")

    async def test_generation_before_hook_can_change_model_and_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client)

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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream]))

            def hook(event, agent):
                event.value["assistant"]["text"] = "patched"

            agent.add_hook("generation.after", hook)
            self.assertEqual(await agent.run("go"), "patched")
            assistant_entry = [entry for entry in agent.session.entries() if entry.get("type") == "assistant"][0]
            self.assertEqual(assistant_entry["text"], "patched")

    async def test_response_hooks_can_patch_input_and_final_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())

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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())

            def hook(event, agent):
                event.interrupt("no generation")

            agent.add_hook("generation.before", hook)
            with self.assertRaisesRegex(HookInterrupt, "no generation"):
                await agent.run("go")

    async def test_on_hook_reports_hook_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient())

            def add_context(event, agent):
                event.value["messages"].append({"role": "system", "content": "extra"})

            agent.add_hook("generation.before", add_context)
            notices: list[dict[str, Any]] = []
            self.assertEqual(await agent.run("go", observer=RunObserver(on_hook=notices.append)), "done")
            self.assertEqual(
                notices,
                [{"target": "generation", "phase": "before", "reason": "user", "kind": "", "hook": "add_context"}],
            )

    async def test_agent_can_load_extension_tool_and_replay_session_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                textwrap.dedent(
                    """
                    def setup(agent):
                        async def added():
                            return "added"
                        agent.tools["added"] = added
                    """
                ),
                encoding="utf-8",
            )
            session_path = Path(tmp) / "s.jsonl"
            agent = Agent(session=JsonlSession.load(session_path), client=FakeClient())
            loader = as_tool("load_extension", agent.tools["load_extension"])
            result = await loader(path=str(ext))
            self.assertIn("Loaded extension", result)
            self.assertIn("added", agent.tools)
            self.assertEqual(len([entry for entry in agent.session.entries() if entry.get("type") == "extension"]), 1)

            reloaded = Agent(session=JsonlSession.load(session_path), client=FakeClient())
            self.assertIn("added", reloaded.tools)

    async def test_agent_can_disable_persisted_extension_for_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                textwrap.dedent(
                    """
                    def setup(agent):
                        async def added():
                            return "added"
                        agent.tools["added"] = added
                    """
                ),
                encoding="utf-8",
            )
            session_path = Path(tmp) / "s.jsonl"
            agent = Agent(session=JsonlSession.load(session_path), client=FakeClient())
            await as_tool("load_extension", agent.tools["load_extension"])(path=str(ext))
            self.assertIn("added", agent.tools)

            result = await as_tool("disable_extension", agent.tools["disable_extension"])(path=str(ext))
            self.assertIn("Disabled extension", result)
            self.assertNotIn("added", agent.tools)
            self.assertIn("load_extension", agent.tools)
            self.assertIn("disable_extension", agent.tools)
            self.assertEqual(
                [entry.get("action") for entry in agent.session.entries() if entry.get("type") == "extension"],
                ["enable", "disable"],
            )

            reloaded = Agent(session=JsonlSession.load(session_path), client=FakeClient())
            self.assertNotIn("added", reloaded.tools)

    async def test_reload_extensions_replays_without_duplicate_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                textwrap.dedent(
                    """
                    def setup(agent):
                        def hook(event, agent):
                            event.value["messages"].append({"role": "system", "content": "hooked"})
                        agent.hooks["generation"]["before"].append(hook)
                    """
                ),
                encoding="utf-8",
            )
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient(), extensions=[str(ext)])
            self.assertEqual(len(agent.hooks["generation"]["before"]), 1)
            await as_tool("reload_extensions", agent.tools["reload_extensions"])()
            self.assertEqual(len(agent.hooks["generation"]["before"]), 1)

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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.tools["echo"] = echo
            result = await agent.run("go")
            self.assertEqual(result, "final answer")
            entries = agent.session.entries()
            self.assertTrue(any(entry.get("type") == "tool" and entry.get("result") == "echo:hi" for entry in entries))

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
                                            "function": {"name": "echo", "arguments": f'{{"text":"{index}"}}'},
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient(streams))

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.tools["echo"] = echo
            self.assertEqual(await agent.run("go"), "finished")
            tool_entries = [entry for entry in agent.session.entries() if entry.get("type") == "tool"]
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.tools["echo"] = echo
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))
            observer = RunObserver(on_tool_call_text=lambda call, event: chunks.append(event["arguments_delta"]))
            result = await agent.run("go", observer=observer)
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
            agent = Agent(session=session, client=FakeClient([stream1, stream2]))

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.tools["echo"] = echo
            self.assertEqual(await agent.run("go"), "done")
            assistant_entry = [entry for entry in session.entries() if entry.get("type") == "assistant" and entry.get("tool_calls")][0]
            tool_entry = [entry for entry in session.entries() if entry.get("type") == "tool"][0]
            self.assertEqual(assistant_entry["tool_calls"][0]["id"], "call_0")
            self.assertEqual(tool_entry["tool_call_id"], "call_0")

            rebuilt = agent.build_context()
            tool_message = [message for message in rebuilt if message["role"] == "tool"][0]
            self.assertEqual(tool_message["tool_call_id"], "call_0")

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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream]))

            observer = RunObserver(on_text=text_chunks.append, on_reasoning=reasoning_chunks.append)
            result = await agent.run("go", observer=observer)
            self.assertEqual(reasoning_chunks, ["think ", "more ", "done"])
            self.assertEqual(text_chunks, ["answer"])
            self.assertEqual(result, "answer")
            assistant_entry = [entry for entry in agent.session.entries() if entry.get("type") == "assistant"][0]
            self.assertEqual(assistant_entry["text"], "answer")
            self.assertEqual(assistant_entry["reasoning"], "think more done")
            assistant_message = [message for message in agent.build_context() if message["role"] == "assistant"][0]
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
                                    "function": {"name": "echo", "arguments": '{"text":"original"}'},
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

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
                event.value["result"] += ":after"

            agent.tools["echo"] = echo
            agent.hooks["tool"]["before"].append(rewrite_call)
            agent.hooks["tool"]["after"].append(check_tool_result)
            self.assertEqual(await agent.run("go"), "done")

            tool_entry = [entry for entry in agent.session.entries() if entry.get("type") == "tool"][0]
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

            async def fail() -> ToolResult:
                return ToolResult("failed cleanly", is_error=True, meta={"code": "E_TEST"})

            agent.add_tool("fail", fail)
            results = []
            observer = RunObserver(on_tool_result=lambda call, result: results.append(result))
            self.assertEqual(await agent.run("go", observer=observer), "done")
            self.assertEqual(results, ["failed cleanly"])
            tool_entry = [entry for entry in agent.session.entries() if entry.get("type") == "tool"][0]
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
                                    "function": {"name": "write", "arguments": '{"path":"x","content":"unterminated'},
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=client)
            calls: list[dict[str, Any]] = []

            async def write(path: str, content: str) -> str:
                calls.append({"path": path, "content": content})
                return "written"

            agent.add_tool("write", write)

            self.assertEqual(await agent.run("go"), "recovered")
            self.assertEqual(calls, [])
            assistant_entry = [entry for entry in agent.session.entries() if entry.get("type") == "assistant"][0]
            safe_args = json.loads(assistant_entry["tool_calls"][0]["function"]["arguments"])
            self.assertTrue(safe_args["_miki_invalid_tool_call"])
            self.assertEqual(assistant_entry["invalid_tool_calls"][0]["raw_arguments"], '{"path":"x","content":"unterminated')
            tool_entry = [entry for entry in agent.session.entries() if entry.get("type") == "tool"][0]
            self.assertTrue(tool_entry["is_error"])
            self.assertTrue(tool_entry["meta"]["invalid_tool_arguments"])
            self.assertIn("was not executed", tool_entry["result"])

            assistant_messages = [message for message in client.stream_messages[1] if message["role"] == "assistant"]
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
                                    "function": {"name": "echo", "arguments": '{"text":"original"}'},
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))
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

            agent.tools["echo"] = echo
            agent.hooks["tool"]["before"].append(rewrite_call)
            agent.hooks["tool"]["after"].append(lambda event, agent: event.value.update({"result": event.value["result"] + ":after"}))
            observer = RunObserver(
                on_tool_start=lambda call: starts.append(parse_tool_arguments(call)),
                on_tool_result=lambda call, result: results.append((parse_tool_arguments(call), result)),
            )
            await agent.run(
                "go",
                observer=observer,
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))
            events = []
            observer = RunObserver(
                on_tool_output=lambda call, text, stream_name: events.append(("output", stream_name, text)),
                on_tool_result=lambda call, result: events.append(("result", result)),
            )

            await agent.run(
                "go",
                observer=observer,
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

            async def explode() -> str:
                raise AssertionError("blocked tool should not execute")

            agent.tools["explode"] = explode
            agent.hooks["tool"]["before"].append(lambda event, agent: event.value.update({"result": "blocked by hook"}))
            self.assertEqual(await agent.run("go"), "done")

            tool_entry = [entry for entry in agent.session.entries() if entry.get("type") == "tool"][0]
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
            agent = Agent(session=JsonlSession.load(Path(tmp) / "s.jsonl"), client=FakeClient([stream1, stream2]))

            async def echo(text: str) -> str:
                return f"echo:{text}"

            agent.tools["echo"] = echo
            agent.hooks["tool"]["after"].append(lambda event, agent: event.value.update({"result": ""}))
            self.assertEqual(await agent.run("go"), "done")

            tool_entry = [entry for entry in agent.session.entries() if entry.get("type") == "tool"][0]
            self.assertEqual(tool_entry["result"], "")

    async def test_compaction_returns_string_summary_entry_and_hooks_can_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(6):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = Agent(session=session, client=FakeClient(completion="compact summary"), keep_last=2)

            async def patch_compact(event, agent):
                event.value["entry"]["summary"] += "\npatched"

            agent.hooks["compact"]["after"].append(patch_compact)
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
            agent = Agent(session=session, client=FakeClient(completion="compact summary"), keep_last=1)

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
            agent = Agent(session=session, client=FakeClient(completion="compact summary"), keep_last=1)

            def clear_summary(event, agent):
                updated = dict(event.value["entry"])
                updated["summary"] = ""
                event.value["entry"] = updated

            agent.hooks["compact"]["after"].append(clear_summary)
            self.assertTrue(await agent.maybe_compact("manual", force=True))
            self.assertEqual(session.latest_compact()["summary"], "")

    async def test_custom_compactor_returns_only_summary_string(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = Agent(session=session, client=FakeClient(), keep_last=1)

            async def custom_compact(agent, session, reason):
                self.assertEqual(reason, "manual")
                self.assertEqual([entry["text"] for entry in session.active_entries()], [f"entry {i}" for i in range(4)])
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
            session.append({"type": "compact", "first_kept": 1, "summary": "Previous durable summary"})
            session.append({"type": "user", "text": "new fact"})
            session.append({"type": "assistant", "text": "recent state"})
            client = FakeClient(completion="Goal\nKeep working")
            agent = Agent(session=session, client=client, keep_last=1)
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
            self.assertIn("Condense the supplied session prefix into durable working memory", instruction)
            self.assertIn("remaining work", instruction)
            self.assertIn("newest 1 session entries", instruction)
            self.assertEqual(client.complete_tool_choices[0], "none")
            self.assertTrue(client.complete_tools[0])

    async def test_default_compactor_falls_back_on_empty_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            session.append({"type": "compact", "first_kept": 0, "summary": "previous summary"})
            session.append({"type": "code_goal", "action": "account", "goal": {"objective": "internal goal state"}})
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completion="")
            agent = Agent(session=session, client=client, keep_last=1)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertIn("## Prior Summary", summary)
            self.assertIn("previous summary", summary)
            self.assertIn("## Recent Activity", summary)
            self.assertNotIn("Compaction fallback summary", summary)
            self.assertNotIn("compaction model returned empty summary", summary)
            self.assertNotIn("code_goal", summary)
            self.assertEqual(len(client.complete_messages), 3)

    async def test_default_compactor_retries_empty_summary_before_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completions=["", "summary after retry"])
            agent = Agent(session=session, client=client, keep_last=1)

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
                                "arguments": json.dumps({"path": "big.txt", "content": long_content}),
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
            agent = Agent(session=session, client=FakeClient(completion=""), keep_last=1)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertIn("large text argument: 8000 bytes", summary)
            self.assertNotIn("x" * 2_000, summary)
            original_tool = [entry for entry in session.entries() if entry.get("type") == "tool"][0]
            self.assertEqual(original_tool["args"]["content"], long_content)

    async def test_compaction_can_use_reasoning_stream_when_content_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(
                streams=[
                    [
                        {"choices": [{"delta": {"reasoning_content": "summary from reasoning"}}]},
                    ]
                ],
                completion="",
            )
            agent = Agent(session=session, client=client, keep_last=1)
            observer = RunObserver(on_compaction_reasoning=lambda text: None)

            self.assertTrue(await agent.maybe_compact("manual", force=True, observer=observer))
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
            session.append({"type": "tool", "tool_call_id": "call_1", "name": "sh", "args": {"command": "big"}, "result": long_result})
            session.append({"type": "user", "text": "recent"})
            client = FakeClient(completion="summary")
            agent = Agent(session=session, client=client, keep_last=1)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            prompt = json.dumps(client.complete_messages[0], ensure_ascii=False)
            self.assertIn("start-", prompt)
            self.assertIn("-tail", prompt)
            self.assertNotIn("truncated to 4000 bytes", prompt)
            original_tool = [entry for entry in session.entries() if entry.get("type") == "tool"][0]
            self.assertEqual(original_tool["result"], long_result)

    async def test_default_compactor_repairs_oversized_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            client = FakeClient(completions=["x" * 3_000, "short repaired summary"])
            agent = Agent(session=session, client=client, keep_last=1, context_window=1_000)

            self.assertTrue(await agent.maybe_compact("manual", force=True))
            compact = session.latest_compact()
            self.assertEqual(compact["summary"], "short repaired summary")
            self.assertEqual(len(client.complete_messages), 2)
            self.assertEqual(client.complete_messages[0][:-1], client.complete_messages[1][:-1])
            self.assertIn("retry", client.complete_messages[1][-1]["content"].lower())
            self.assertEqual(client.complete_tool_choices, ["none", "none"])

    async def test_custom_compactor_summary_is_truncated_to_context_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = JsonlSession.load(Path(tmp) / "s.jsonl")
            for i in range(4):
                session.append({"type": "user", "text": f"entry {i}"})
            agent = Agent(session=session, client=FakeClient(), keep_last=1, context_window=1_000)

            async def custom_compact(agent, session, reason):
                return "x" * 3_000

            agent.compact = custom_compact
            self.assertTrue(await agent.maybe_compact("manual", force=True))
            summary = session.latest_compact()["summary"]
            self.assertLessEqual(len(summary.encode("utf-8")), agent.compaction_summary_limit("manual"))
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
            agent = Agent(session=session, client=client, keep_last=6)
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
