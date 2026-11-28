"""Behavioral examples of the extension API used by Code, Photos and front ends."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from miki import (
    Agent,
    Events,
    JsonlSession,
    ModelClient,
    ToolResult,
    create_agent,
)
from miki.compaction import CompactionResult


class Client(ModelClient):
    def __init__(self):
        self.requests = []
        self.remote_turns = 0
        self.closed_streams = 0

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
        self.requests.append((messages, independent))
        try:
            if independent:
                yield {"choices": [{"delta": {"content": "summary"}}]}
            else:
                self.remote_turns += 1
                yield {"choices": [{"delta": {"content": "answer"}}]}
        finally:
            self.closed_streams += 1


class ExtensionContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.client = Client()
        self.agent = Agent(
            self.client,
            JsonlSession(self.root / "session.jsonl"),
            options={"context_window": 4096, "keep_last": 1},
        )
        self.addAsyncCleanup(self.agent.aclose)

    async def test_owned_replacement_disable_and_unload_restore_the_previous_tool(self):
        base = self.agent.extension("base")
        base.tool("read", lambda: "base")
        extension = self.agent.extension("replacement")
        extension.tool("read", lambda: "replacement")
        self.assertEqual((await self.agent.call_tool("read")).text, "replacement")
        self.agent.components.set_enabled("replacement", "tool", "read", False)
        self.assertEqual((await self.agent.call_tool("read")).text, "base")
        self.agent.components.set_enabled("replacement", "tool", "read", True)
        description = self.agent.components.describe()
        self.assertEqual(
            [r["owner"] for r in description if r["kind"] == "tool" and r["active"]],
            ["replacement"],
        )
        await extension.close()
        self.assertEqual((await self.agent.call_tool("read")).text, "base")

    async def test_removal_is_reversible_and_tool_view_cannot_bypass_registration(self):
        self.agent.add_tool("read", lambda: "ok")
        extension = self.agent.extension("hide")
        extension.remove("tool", "read")
        self.assertNotIn("read", self.agent.tools)
        with self.assertRaises(TypeError):
            self.agent.tools["hidden"] = lambda: "bad"
        await extension.close()
        self.assertIn("read", self.agent.tools)

    async def test_photos_isolation_also_blocks_later_tools_hooks_and_prompts(self):
        calls = []
        code = self.agent.extension("code")
        code.tool("shell", lambda: calls.append("shell"))
        code.prompt("rules", "coding rules")
        photos = self.agent.extension("photos")
        photos.isolate()
        photos.tool("view", lambda: "photo")
        photos.prompt("rules", "photo rules")
        photos.hook("generation.before", lambda event, agent: calls.append("photos"))
        later = self.agent.extension("later")
        later.tool("view", lambda: "wrong override")
        later.hook("generation.before", lambda event, agent: calls.append("later"))
        later.prompt("rules", "wrong prompt")
        self.assertEqual(set(self.agent.tools), {"view"})
        self.assertEqual((await self.agent.call_tool("view")).text, "photo")
        self.assertIn("photo rules", self.agent.system_prompt)
        self.assertNotIn("wrong prompt", self.agent.system_prompt)
        self.assertEqual(await self.agent.run("view photos"), "answer")
        self.assertEqual(calls, ["photos"])
        await photos.close()
        self.assertIn("shell", self.agent.tools)
        self.assertIn("wrong prompt", self.agent.system_prompt)

    async def test_hooks_compose_in_order_with_stable_names_and_can_be_disabled(self):
        seen = []
        for owner in ("first", "second"):
            extension = self.agent.extension(owner)
            extension.hook(
                "tool.before", lambda event, agent, name=owner: seen.append(name), name="gate"
            )
        self.agent.add_tool("read", lambda: "ok")
        await self.agent.call_tool("read")
        self.assertEqual(seen, ["first", "second"])
        self.agent.components.set_enabled("first", "hook", "tool.before/gate", False)
        seen.clear()
        await self.agent.call_tool("read")
        self.assertEqual(seen, ["second"])

    async def test_nested_program_uses_hooks_structured_results_and_parent_event_ids(self):
        calls, received = [], []
        extension = self.agent.extension("code")
        extension.hook(
            "tool.before",
            lambda event, agent: calls.append(event.value["call"]["function"]["name"]),
        )

        async def program(tool_context):
            return await tool_context.call_tool("read", path="file")

        extension.tool("program", program)
        extension.tool("read", lambda path: ToolResult(path, True, {"code": "missing"}))
        sink = Events(received.append, run_id="run-1")
        result = await self.agent.call_tool("program", events=sink)
        self.assertEqual(calls, ["program", "read"])
        self.assertTrue(result.is_error)
        self.assertEqual(result.meta, {"code": "missing"})
        completed = [event for event in received if event.kind == "tool_result"]
        self.assertEqual(len(completed), 2)
        child, parent = completed
        self.assertEqual(child.parent_call_id, parent.call_id)
        self.assertEqual(child.run_id, "run-1")
        self.assertIsInstance(child.data["result"], ToolResult)

    async def test_events_are_snapshots_and_cannot_change_the_request_or_result(self):
        self.agent.add_hook("generation.before", lambda event, agent: None)
        received = []

        def observe(event):
            received.append(event)
            if event.kind == "context_change":
                event.data["after"].clear()
            if event.kind == "text":
                event.data["text"] = "tampered"

        self.assertEqual(await self.agent.run("hello", events=observe), "answer")
        self.assertEqual(self.client.requests[0][0][-1]["content"], "hello")
        self.assertEqual(self.agent.session.entries()[-1]["text"], "answer")
        self.assertEqual(received[0].kind, "run_start")
        self.assertEqual(received[-1].kind, "run_end")
        self.assertEqual(len({event.run_id for event in received}), 1)
        self.assertTrue(received[0].run_id)
        self.assertTrue(all(event.session == str(self.agent.session.path) for event in received))

    async def test_observer_errors_do_not_interrupt_execution(self):
        def broken(event):
            raise ValueError("renderer broke")

        with self.assertLogs("miki.events", level="ERROR"):
            self.assertEqual(await self.agent.run("hello", events=broken), "answer")
        self.assertEqual(self.agent.session.entries()[-1]["text"], "answer")

    async def test_compaction_is_independent_of_the_observer_and_remote_session(self):
        for use_events in (False, True):
            for text in ("old", "recent", "newest"):
                self.agent.session.append({"type": "user", "text": text})
            events = []
            self.assertTrue(
                await self.agent.maybe_compact(
                    "manual", force=True, events=events.append if use_events else None
                )
            )
            self.assertTrue(self.client.requests[-1][1])
            self.assertEqual(self.client.remote_turns, 0)
            self.assertEqual(self.agent.session.latest_summary(), "summary")
            if use_events:
                self.assertIn("compaction_text", [event.kind for event in events])
        self.assertEqual(self.client.closed_streams, 2)

    async def test_extension_records_survive_compaction_and_restart_without_entering_context(self):
        photos = self.agent.extension("photos")
        original = {"remaining": 3, "paths": ["a.jpg"]}
        photos.record("review", original)
        original["paths"].clear()
        for text in ("old", "recent", "newest"):
            self.agent.session.append({"type": "user", "text": text})
        for index in range(10):
            photos.record("progress", {"index": index})
        self.assertTrue(await self.agent.maybe_compact("manual", force=True))
        loaded = JsonlSession.load(self.agent.session.path)
        self.assertEqual(loaded.records("photos", "review")[0]["data"]["paths"], ["a.jpg"])
        self.assertEqual(len(loaded.records("photos", "progress")), 10)
        self.assertNotIn("a.jpg", json.dumps(self.agent.build_context()))
        self.assertEqual(len(loaded.active_entries()), 1)

    async def test_goals_can_persist_state_and_queue_a_continuation(self):
        goals = self.agent.extension("goals")
        goals.record("goal", {"status": "active"})

        def continue_once(event, agent):
            if goals.records("goal")[-1]["data"]["status"] == "active":
                goals.record("goal", {"status": "complete"})
                agent.queue_message("finish", priority="high", kind="goal")

        goals.hook("generation.after", continue_once)
        self.assertEqual(await self.agent.run("start"), "answer")
        self.assertEqual(self.client.remote_turns, 2)
        self.assertEqual(goals.records("goal")[-1]["data"]["status"], "complete")

    async def test_procedural_compactor_can_replace_and_restore_default_without_model_calls(self):
        for text in ("old", "recent", "newest"):
            self.agent.session.append({"type": "user", "text": text})
        memory = self.agent.extension("memory")

        def compact(agent, session, reason):
            old, keep = agent.split_for_compaction(reason)
            return CompactionResult("local memory", keep[0]["id"], method="procedural")

        memory.compactor(compact)
        await self.agent.maybe_compact("manual", force=True)
        self.assertEqual(self.client.requests, [])
        self.assertEqual(self.agent.session.latest_compact()["method"], "procedural")
        await memory.close()
        self.agent.session.append({"type": "user", "text": "next"})
        await self.agent.maybe_compact("manual", force=True)
        self.assertTrue(self.client.requests[-1][1])

    async def test_failed_setup_rolls_back_all_registrations(self):
        path = self.root / "broken.py"
        path.write_text(
            "def setup(ext):\n"
            '    ext.tool("leaked", lambda: "bad")\n'
            '    ext.prompt("bad", "leaked")\n'
            "    ext.isolate()\n"
            '    raise ValueError("setup failed")\n'
        )
        previous = self.agent.components.describe()
        with self.assertRaisesRegex(ValueError, "setup failed"):
            self.agent.enable_extension(path)
        self.assertEqual(self.agent.components.describe(), previous)
        self.assertNotIn(str(path), self.agent.extensions)
        self.assertFalse(self.agent.session.entries())

    async def test_reload_sees_source_changes_and_disable_works_after_source_is_removed(self):
        path = self.root / "extra.py"
        path.write_text('def setup(ext):\n    ext.tool("extra", lambda: "one")\n')
        self.agent.enable_extension(path)
        path.write_text('def setup(ext):\n    ext.tool("extra", lambda: "two")\n')
        await self.agent.reload_extensions()
        self.assertEqual((await self.agent.call_tool("extra")).text, "two")
        path.unlink()
        await self.agent.disable_extension(path)
        self.assertNotIn("extra", self.agent.tools)
        self.assertEqual(self.agent.session.enabled_extensions(), [])

    async def test_cleanup_is_reverse_order_and_continues_after_a_failure(self):
        scope = self.agent.extension("resource")
        calls = []
        scope.tool("resource", lambda: "ready")
        scope.on_close(lambda: calls.append("first"))

        async def failing():
            calls.append("second")
            raise ValueError("cleanup failed")

        scope.on_close(failing)
        with self.assertRaises(ExceptionGroup):
            await scope.close()
        self.assertEqual(calls, ["second", "first"])
        self.assertNotIn("resource", self.agent.tools)
        await scope.close()
        self.assertEqual(calls, ["second", "first"])

    async def test_stable_extension_id_preserves_records_when_source_moves(self):
        first = self.root / "first.py"
        first.write_text(
            'EXTENSION_ID = "durable"\ndef setup(ext):\n    ext.tool("status", lambda: str(len(ext.records("goal"))))\n'
        )
        self.agent.enable_extension(first)
        self.agent.extension("durable").record("goal", {"status": "active"})
        await self.agent.disable_extension(first)
        second = self.root / "second.py"
        first.rename(second)
        self.agent.enable_extension(second)
        self.assertEqual((await self.agent.call_tool("status")).text, "1")
        self.assertEqual(self.agent.extension_sources, {"durable": str(second)})

    async def test_named_hook_removal_is_reversible(self):
        calls = []
        first = self.agent.extension("first")
        first.hook("generation.before", lambda event, agent: calls.append("first"), name="gate")
        second = self.agent.extension("second")
        second.remove("hook", "first:generation.before/gate")
        await self.agent.run("one")
        self.assertEqual(calls, [])
        await second.close()
        await self.agent.run("two")
        self.assertEqual(calls, ["first"])

    async def test_base_prompt_replacement_is_owned_and_reversible(self):
        original = self.agent.system_prompt
        extension = self.agent.extension("identity")
        extension.system_prompt("A different base prompt.")
        extension.prompt("Rules", "Extra instructions.")
        self.assertEqual(
            self.agent.system_prompt, "A different base prompt.\n\n## Rules\nExtra instructions."
        )
        await extension.close()
        self.assertEqual(self.agent.system_prompt, original)

    async def test_tool_hooks_cannot_break_call_identity(self):
        self.agent.add_tool("read", lambda: "ok")
        self.agent.add_hook(
            "tool.before", lambda event, agent: event.value["call"].update(id="changed")
        )
        self.agent.add_hook(
            "tool.after", lambda event, agent: event.value["call"].update(id="changed-again")
        )
        events = []
        await self.agent.call_tool("read", events=events.append)
        call_ids = {
            event.call_id for event in events if event.kind in {"tool_start", "tool_result"}
        }
        self.assertEqual(len(call_ids), 1)
        self.assertNotIn("changed", call_ids)
        self.assertNotIn("changed-again", call_ids)

    async def test_nested_tool_accepts_a_name_argument(self):
        async def program(tool_context):
            return await tool_context.call_tool("read", name="note")

        self.agent.add_tool("program", program)
        self.agent.add_tool("read", lambda name: name)
        result = await self.agent.call_tool("program")
        self.assertFalse(result.is_error)
        self.assertEqual(result.text, "note")

    async def test_closed_agent_rejects_execution(self):
        await self.agent.aclose()
        for operation in (
            lambda: self.agent.run("hello"),
            lambda: self.agent.call_tool("read"),
            lambda: self.agent.maybe_compact(force=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "Agent is closed"):
                await operation()

    async def test_output_callback_is_supplied_even_without_an_observer(self):
        async def tool(on_output):
            await on_output("working", "stdout")
            return "done"

        self.agent.add_tool("work", tool)
        self.assertEqual((await self.agent.call_tool("work")).text, "done")

    async def test_concurrent_runs_are_rejected_and_cancellation_closes_the_stream(self):
        started = asyncio.Event()
        closed = asyncio.Event()

        class WaitingClient(Client):
            async def stream_chat(self, *args, **kwargs):
                try:
                    started.set()
                    await asyncio.Event().wait()
                    yield {}
                finally:
                    closed.set()

        self.agent.client = WaitingClient()
        received = []
        task = asyncio.create_task(self.agent.run("wait", events=received.append))
        await started.wait()
        with self.assertRaisesRegex(RuntimeError, "active run"):
            await self.agent.run("other")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertTrue(received[-1].data["cancelled"])
        self.agent.client = Client()
        self.assertEqual(await self.agent.run("next"), "answer")

    async def test_factory_is_a_ready_agent_and_creates_independent_clients(self):
        first = create_agent(config=False, cwd=self.root, session="one", context_window=4096)
        second = create_agent(config=False, cwd=self.root, session="two", context_window=4096)
        self.addAsyncCleanup(first.aclose)
        self.addAsyncCleanup(second.aclose)
        self.assertIn("sh", first.tools)
        self.assertIsNot(first.client, second.client)
        result = await first.call_tool("sh", {"command": "exit 7"})
        self.assertTrue(result.is_error)
        self.assertEqual(result.meta["exit_code"], 7)


if __name__ == "__main__":
    unittest.main()
