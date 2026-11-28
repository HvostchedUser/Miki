import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from miki import Events, ModelClient, ToolResult, create_agent
from miki.terminal import TerminalReporter


class ToolPreviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.reporter = TerminalReporter(color=False)
        self.output = StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    async def chunk(self, arguments, *, name="echo", call_id="call_1", key="stream:0"):
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
        await self.reporter.events().emit(
            "tool_call_text",
            call=call,
            preview={
                "display_key": key,
                "tool_name": name,
                "arguments": arguments,
            },
        )
        return call

    async def test_name_is_visible_before_arguments_and_split_names_complete(self):
        await self.chunk("", name="ec")
        self.assertIn("tool ec", self.output.getvalue())
        call = await self.chunk('{"text":"hi"}', name="echo")
        self.assertIn("tool echo", self.output.getvalue())
        await self.reporter.tool_start(call)
        self.assertEqual(self.output.getvalue().count("tool echo"), 1)
        self.assertEqual(self.output.getvalue().count('text: "hi"'), 1)

    async def test_character_chunks_decode_escapes_and_unicode_without_repeats(self):
        arguments = json.dumps(
            {"text": 'line one\n"quoted" \\ Привет 🚀', "n": 123}, ensure_ascii=True
        )
        for end in range(1, len(arguments) + 1):
            call = await self.chunk(arguments[:end])
            # A split UTF-16 surrogate pair must never reach the terminal.
            self.output.getvalue().encode("utf-8")
        await self.reporter.tool_start(call)
        text = self.output.getvalue()
        self.assertEqual(text.count('line one\n"quoted" \\ Привет 🚀'), 1)
        self.assertEqual(text.count("text:"), 1)
        self.assertEqual(text.count("n: 123"), 1)
        self.assertNotIn("\\u", text)

    async def test_split_nested_values_keep_their_layout(self):
        arguments = json.dumps({"options": {"n": 1, "enabled": True}, "files": ["one", "two"]})
        for end in range(1, len(arguments) + 1):
            call = await self.chunk(arguments[:end])
        await self.reporter.tool_start(call)
        text = self.output.getvalue()
        self.assertEqual(text.count("options:"), 1)
        self.assertEqual(text.count("files:"), 1)
        self.assertIn("  n: 1\n  enabled: true", text)
        self.assertIn('- "one"\n- "two"', text)

    async def test_trailing_whitespace_after_complete_multiline_value_does_not_repeat_it(self):
        arguments = json.dumps({"content": "one\ntwo\n"})
        await self.chunk(arguments, name="write")
        call = await self.chunk(arguments + "  ", name="write")
        await self.reporter.tool_start(call)
        self.assertEqual(self.output.getvalue().count("content:\n  one\n  two\n"), 1)

    async def test_late_call_id_does_not_duplicate_preview(self):
        await self.chunk('{"text":"hel', call_id="call_0")
        call = await self.chunk('{"text":"hello"}', call_id="assigned-later")
        await self.reporter.tool_start(call)
        self.assertEqual(self.output.getvalue().count('text: "hello"'), 1)
        self.assertEqual(self.output.getvalue().count("tool echo"), 1)
        self.assertFalse(self.reporter._tool_previews)

    async def test_execution_shows_hook_rewritten_arguments(self):
        call = await self.chunk('{"text":"before"}')
        call["function"]["arguments"] = '{"text":"after"}'
        await self.reporter.tool_start(call)
        self.assertEqual(self.output.getvalue().count('text: "before"'), 1)
        self.assertEqual(self.output.getvalue().count('text: "after"'), 1)

    async def test_interleaved_calls_identify_which_tool_is_executing(self):
        first = await self.chunk('{"text":"first"}', name="one", call_id="one", key="stream:0")
        second = await self.chunk('{"text":"second"}', name="two", call_id="two", key="stream:1")
        await self.reporter.tool_start(first)
        await self.reporter.tool_result(first, ToolResult("result one"))
        await self.reporter.tool_start(second)
        await self.reporter.tool_result(second, ToolResult("result two"))
        text = self.output.getvalue()
        self.assertIn("tool one\nresult one", text)
        self.assertIn("tool two\nresult two", text)
        self.assertEqual(text.count('text: "first"'), 1)
        self.assertEqual(text.count('text: "second"'), 1)

    async def test_notice_and_finish_separate_unfinished_preview_from_next_run(self):
        await self.chunk('{"text":"unfinished')
        self.reporter.notice("Stopped.")
        self.reporter.finish()
        call = await self.chunk('{"text":"next"}')
        await self.reporter.tool_start(call)
        self.assertIn("unfinished\nStopped.", self.output.getvalue())
        self.assertEqual(self.output.getvalue().count('text: "next"'), 1)

    async def test_agent_emits_partial_preview_before_tool_executes_across_rounds(self):
        executed = []
        keys = []
        output = self.output
        test = self

        class Client(ModelClient):
            turn = 0

            async def stream_chat(self, messages, **kwargs):
                self.turn += 1
                if self.turn > 2:
                    yield {"choices": [{"delta": {"content": "done"}}]}
                    return
                text = f"round-{self.turn}"
                yield {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"name": "echo", "arguments": ""}},
                                ]
                            }
                        }
                    ]
                }
                test.assertIn("tool echo", output.getvalue())
                yield {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '{"text":"' + text}},
                                ]
                            }
                        }
                    ]
                }
                test.assertIn('text: "' + text, output.getvalue())
                test.assertNotIn(text, executed)
                yield {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"}'}},
                                ]
                            }
                        }
                    ]
                }
                test.assertNotIn(text, executed)

        async def echo(text):
            executed.append(text)
            return "ok"

        async def preview(event):
            if event.kind == "tool_call_text":
                keys.append(event.data["preview"]["display_key"])
            await self.reporter(event)

        observer = Events(preview)
        with tempfile.TemporaryDirectory() as directory:
            agent = create_agent(config=False, cwd=directory, client=Client(), context_window=4096)
            agent.add_tool("echo", echo)
            self.assertEqual(await agent.run("go", events=observer), "done")
        self.assertEqual(executed, ["round-1", "round-2"])
        self.assertEqual(len(set(keys)), 2)
        self.assertEqual(output.getvalue().count('text: "round-1"'), 1)
        self.assertEqual(output.getvalue().count('text: "round-2"'), 1)
