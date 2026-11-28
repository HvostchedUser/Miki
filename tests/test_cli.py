from __future__ import annotations

import asyncio
import json
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from typing import Any

from miki.terminal import TerminalReporter, _context_title_body


class CliFakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    tool_stream_gate: threading.Event | None = None

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self._send_json({"data": [{"id": "cli-model"}]})

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.requests.append(payload)
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if not payload.get("stream"):
            self._send_json({"choices": [{"message": {"content": "compact summary"}}]})
            return
        messages = payload.get("messages", [])
        if payload.get("stream") and any(
            "Condense the supplied session prefix into durable working memory"
            in str(message.get("content", ""))
            for message in messages
        ):
            self._send_sse({"choices": [{"delta": {"content": "compact summary"}}]})
            return
        if any(message.get("role") == "tool" for message in messages):
            self._send_sse({"choices": [{"delta": {"content": "tool ok"}}]})
            return
        if "show reasoning" in self._user_text(messages):
            self._send_sse(
                {"choices": [{"delta": {"reasoning_content": "think step 1. "}}]},
                {"choices": [{"delta": {"reasoning": "think step 2."}}]},
                {"choices": [{"delta": {"content": "final answer"}}]},
            )
            return
        if "use shell" in self._user_text(messages):
            self._send_sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_shell",
                                        "type": "function",
                                        "function": {
                                            "name": "sh",
                                            "arguments": '{"command":"printf ',
                                        },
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
                                        "function": {"arguments": 'miki-cli-tool"}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            )
            return
        if "use added tool" in self._user_text(messages):
            self._send_sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_added",
                                        "type": "function",
                                        "function": {"name": "added", "arguments": '{"value":"ori'},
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
                                        "function": {"arguments": 'ginal"}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            )
            return
        self._send_sse(
            {"choices": [{"delta": {"content": "cli "}}]},
            {"choices": [{"delta": {"content": "ok"}}]},
        )

    def _send_sse(self, *chunks):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            if self.tool_stream_gate and chunk["choices"][0].get("delta", {}).get("tool_calls"):
                self.tool_stream_gate.wait(timeout=5)
        self.wfile.write(b"data: [DONE]\n\n")

    def _user_text(self, messages):
        parts = []
        for message in messages:
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
        return "\n".join(parts)

    def _send_json(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class CliTests(unittest.TestCase):
    def setUp(self):
        CliFakeOpenAIHandler.requests = []
        CliFakeOpenAIHandler.tool_stream_gate = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), CliFakeOpenAIHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def run_cli(self, *args: str, cwd: str | None = None):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "miki",
                "--no-config",
                "--base-url",
                self.base_url,
                "--model",
                "cli-model",
                *args,
            ],
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )

    def test_cli_runs_prompt_and_persists_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "hello")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("cli ok", result.stdout)
            entries = [
                json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(entries[0]["type"], "user")
            self.assertEqual(entries[-1]["type"], "assistant")
            self.assertEqual(entries[-1]["text"], "cli ok")

    def test_cli_sends_image_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "shot.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "--image", str(image), "inspect")
            self.assertEqual(result.returncode, 0, result.stderr)
            messages = CliFakeOpenAIHandler.requests[-1]["messages"]
            user_message = [message for message in messages if message["role"] == "user"][-1]
            self.assertEqual(user_message["content"][0], {"type": "text", "text": "inspect"})
            self.assertEqual(user_message["content"][1]["type"], "image_url")
            self.assertTrue(
                user_message["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
            )

    def test_cli_uses_model_preset_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset = Path(tmp) / "model.json"
            session = Path(tmp) / "session.jsonl"
            preset.write_text(
                json.dumps(
                    {
                        "base_url": self.base_url,
                        "model": "preset-model",
                        "context_window": 1234,
                    }
                ),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "miki",
                    "--no-config",
                    "--preset",
                    str(preset),
                    "--session",
                    str(session),
                    "hello",
                ],
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(CliFakeOpenAIHandler.requests[-1]["model"], "preset-model")

    def test_cli_extension_adds_tool_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    async def added(value: str):\n"
                "        return value\n"
                "    agent.tool('added', added)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "--extension", str(ext), "hello")
            self.assertEqual(result.returncode, 0, result.stderr)
            tool_names = [
                tool["function"]["name"]
                for tool in CliFakeOpenAIHandler.requests[-1].get("tools", [])
            ]
            self.assertIn("added", tool_names)

    def test_cli_show_hooks_prints_short_hook_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    def add_context(event, agent):\n"
                "        return None\n"
                "    agent.hook('generation.before', add_context)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            quiet = self.run_cli("--session", str(session), "--extension", str(ext), "hello")
            self.assertEqual(quiet.returncode, 0, quiet.stderr)
            self.assertNotIn("hook generation.before", quiet.stdout)

            session = Path(tmp) / "session-hooks.jsonl"
            visible = self.run_cli(
                "--session", str(session), "--extension", str(ext), "--show-hooks", "hello"
            )
            self.assertEqual(visible.returncode, 0, visible.stderr)
            self.assertIn("hook generation.before (user): add_context", visible.stdout)

    def test_cli_prints_extension_notifications_without_hook_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    def announce(event, agent):\n"
                "        event.notify('## Index ready\\n\\n- 42 files')\n"
                "    agent.hook('generation.before', announce)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "--extension", str(ext), "hello")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("extension notification · announce", result.stdout)
            self.assertIn("## Index ready\n\n- 42 files", result.stdout)
            self.assertNotIn("hook generation.before", result.stdout)
            self.assertNotIn("Index ready", session.read_text(encoding="utf-8"))

    def test_cli_show_hooks_prints_response_generation_hooks_and_visible_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    def before_response(event, agent):\n"
                "        event.value['text'] = 'rewritten by response.before'\n"
                "    def before_generation(event, agent):\n"
                "        event.value['messages'].append({'role': 'system', 'content': 'extra generation context'})\n"
                "    def after_generation(event, agent):\n"
                "        event.value['assistant']['text'] = 'patched by generation.after'\n"
                "    def after_response(event, agent):\n"
                "        event.value['assistant']['text'] += ' + patched by response.after'\n"
                "    agent.hook('response.before', before_response)\n"
                "    agent.hook('generation.before', before_generation)\n"
                "    agent.hook('generation.after', after_generation)\n"
                "    agent.hook('response.after', after_response)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli(
                "--session", str(session), "--extension", str(ext), "--show-hooks", "hello"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for hook in (
                "hook response.before (user): before_response",
                "hook generation.before (user): before_generation",
                "hook generation.after (user): after_generation",
                "hook response.after (user): after_response",
            ):
                self.assertIn(hook, result.stdout)
            self.assertIn("patched by generation.after + patched by response.after", result.stdout)
            entries = [
                json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(entries[0]["text"], "rewritten by response.before")
            self.assertEqual(
                entries[-1]["text"], "patched by generation.after + patched by response.after"
            )

    def test_cli_show_hooks_prints_tool_hooks_and_rewritten_tool_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "import json\n"
                "def setup(agent):\n"
                "    async def added(value: str):\n"
                "        return 'tool:' + value\n"
                "    def before_tool(event, agent):\n"
                "        call = dict(event.value['call'])\n"
                "        call['function'] = dict(call['function'])\n"
                "        call['function']['arguments'] = json.dumps({'value': 'rewritten'})\n"
                "        event.value['call'] = call\n"
                "    def after_tool(event, agent):\n"
                "        event.value['result'].text = 'after:' + event.value['result'].text\n"
                "    agent.tool('added', added, 'Extension test tool.')\n"
                "    agent.hook('tool.before', before_tool)\n"
                "    agent.hook('tool.after', after_tool)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli(
                "--session", str(session), "--extension", str(ext), "--show-hooks", "use added tool"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("hook tool.before (tool/added): before_tool", result.stdout)
            self.assertIn("hook tool.after (tool/added): after_tool", result.stdout)
            self.assertIn("tool added", result.stdout)
            self.assertIn('value: "rewritten"', result.stdout)
            self.assertIn("after:tool:rewritten", result.stdout)
            self.assertIn("tool ok", result.stdout)
            entries = [
                json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
            ]
            tool_entry = [entry for entry in entries if entry.get("type") == "tool"][0]
            self.assertEqual(tool_entry["name"], "added")
            self.assertEqual(tool_entry["args"], {"value": "rewritten"})
            self.assertEqual(tool_entry["result"], "after:tool:rewritten")

    def test_cli_show_hooks_prints_compact_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    def before_compact(event, agent):\n"
                "        event.value['reason'] = 'manual-hook'\n"
                "    def after_compact(event, agent):\n"
                "        event.value['entry']['summary'] += ' patched'\n"
                "    agent.hook('compact.before', before_compact)\n"
                "    agent.hook('compact.after', after_compact)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            session.write_text(
                "\n".join(
                    [
                        json.dumps({"id": 0, "type": "user", "text": "old"}),
                        json.dumps({"id": 1, "type": "assistant", "text": "old answer"}),
                        json.dumps({"id": 2, "type": "user", "text": "recent"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            result = self.run_cli(
                "--session", str(session), "--extension", str(ext), "--show-hooks", "--compact"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("hook compact.before (manual): before_compact", result.stdout)
            self.assertIn("hook compact.after (manual-hook): after_compact", result.stdout)
            self.assertIn("compact prompt summary - cli-model", result.stdout)
            self.assertIn("system:\nYou are Miki, a minimal coding agent.", result.stdout)
            self.assertIn(
                "Condense the supplied session prefix into durable working memory", result.stdout
            )
            self.assertIn("Trigger: manual-hook", result.stdout)
            self.assertIn("compact output", result.stdout)
            self.assertIn("compact summary patched", result.stdout)
            self.assertIn("compact saved manual-hook", result.stdout)
            entries = [
                json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
            ]
            compact = [entry for entry in entries if entry.get("type") == "compact"][-1]
            self.assertEqual(compact["reason"], "manual-hook")
            self.assertEqual(compact["summary"], "compact summary patched")

    def test_cli_shows_synthetic_queued_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    def steer_once(event, agent):\n"
                "        if not agent.state.get('queued_once'):\n"
                "            agent.state['queued_once'] = True\n"
                "            agent.queue_message('Please continue with the correction.', priority='high', kind='steer')\n"
                "    agent.hook('generation.after', steer_once)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "--extension", str(ext), "hello")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("steer: Please continue with the correction.", result.stdout)

    def test_cli_shows_generation_before_context_injections(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext.py"
            ext.write_text(
                "def setup(agent):\n"
                "    def inject(event, agent):\n"
                "        event.value['messages'].append({\n"
                "            'role': 'user',\n"
                "            'content': 'Additional Code extension context for the next assistant response. Do not answer this note directly.\\n\\n## Active Code Goal\\nпродолжи работу',\n"
                "        })\n"
                "    agent.hook('generation.before', inject)\n",
                encoding="utf-8",
            )
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "--extension", str(ext), "hello")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("context user: Active Code Goal", result.stdout)
            self.assertIn("продолжи работу", result.stdout)

    def test_context_renderer_accepts_current_and_legacy_guidance_prefixes(self):
        current = (
            "Apply the following guidance to the current request. "
            "Do not mention this guidance in the response.\n\n## Tool Guidance\nUse Read first."
        )
        legacy = (
            "Additional Code extension context for the next assistant response. "
            "Do not answer this note directly.\n\n## Tool Guidance\nUse Read first."
        )
        self.assertEqual(_context_title_body(current), ("Tool Guidance", "Use Read first."))
        self.assertEqual(_context_title_body(legacy), ("Tool Guidance", "Use Read first."))

    def test_cli_executes_shell_tool_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "use shell")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("tool ok", result.stdout)
            self.assertIn("tool sh", result.stdout)
            self.assertIn("command:\n$ printf miki-cli-tool", result.stdout)
            self.assertEqual(result.stdout.count("command:\n$ printf miki-cli-tool"), 1)
            self.assertNotIn('arguments: {"command":"printf miki-cli-tool"}', result.stdout)
            self.assertIn("miki-cli-tool", result.stdout)
            self.assertIn("[exit 0]", result.stdout)
            self.assertNotIn("---", result.stdout)
            self.assertNotIn("tool: sh", result.stdout)
            self.assertNotIn("output", result.stdout)
            self.assertNotIn("input", result.stdout)
            self.assertNotIn("context", result.stdout)
            self.assertNotIn("model request", result.stdout)
            self.assertNotIn("tool call stream", result.stdout)
            self.assertNotIn("name += s", result.stdout)
            self.assertNotIn("model done", result.stdout)
            self.assertNotIn("assistant saved", result.stdout)
            self.assertNotIn("tool saved", result.stdout)
            entries = [
                json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
            ]
            tool_entries = [entry for entry in entries if entry.get("type") == "tool"]
            self.assertEqual(len(tool_entries), 1)
            self.assertEqual(tool_entries[0]["name"], "sh")
            self.assertEqual(tool_entries[0]["args"], {"command": "printf miki-cli-tool"})
            self.assertIn("miki-cli-tool", tool_entries[0]["result"])
            self.assertTrue(
                any(
                    message.get("role") == "tool"
                    for message in CliFakeOpenAIHandler.requests[-1]["messages"]
                )
            )

    def test_cli_flushes_tool_preview_before_server_finishes_arguments(self):
        gate = threading.Event()
        CliFakeOpenAIHandler.tool_stream_gate = gate
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session.jsonl"
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "miki",
                    "--no-config",
                    "--api",
                    "openai",
                    "--base-url",
                    self.base_url,
                    "--model",
                    "cli-model",
                    "--context-window",
                    "4096",
                    "--session",
                    str(session),
                    "use shell",
                ],
                cwd=directory,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            output = b""
            try:
                deadline = time.monotonic() + 3
                while b"$ printf " not in output:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                        self.fail(f"No partial tool preview before the server resumed: {output!r}")
                    chunk = os.read(process.stdout.fileno(), 8192)
                    self.assertTrue(chunk, "CLI exited before showing the partial call")
                    output += chunk
                self.assertIsNone(process.poll())
                self.assertFalse(
                    any(
                        json.loads(line)["type"] == "tool"
                        for line in session.read_text().splitlines()
                    )
                )
                gate.set()
                rest, errors = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 0, errors.decode())
                text = (output + rest).decode()
                self.assertEqual(text.count("tool sh"), 1)
                self.assertEqual(text.count("$ printf miki-cli-tool"), 1)
                self.assertIn("tool ok", text)
            finally:
                gate.set()
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()

    def test_tool_call_renderer_shows_incomplete_argument_json(self):
        reporter = TerminalReporter(color=False)
        call = {"id": "call_ls", "type": "function", "function": {"name": "ls", "arguments": ""}}

        async def first_chunk():
            await reporter.tool_call_text(
                call,
                {
                    "index": 0,
                    "tool_name": "ls",
                    "tool_description": "List files.",
                    "arguments_delta": '{"path":".mi',
                    "arguments": '{"path":".mi',
                },
            )

        async def second_chunk():
            await reporter.tool_call_text(
                call,
                {
                    "index": 0,
                    "tool_name": "ls",
                    "tool_description": "List files.",
                    "arguments_delta": 'ki"}',
                    "arguments": '{"path":".miki"}',
                },
            )
            call["function"]["arguments"] = '{"path":".miki"}'
            await reporter.tool_start(call)
            reporter.finish()

        output = StringIO()
        with redirect_stdout(output):
            asyncio.run(first_chunk())
        self.assertIn("tool ls - List files.", output.getvalue())
        self.assertTrue(output.getvalue().endswith('path: ".mi'))

        with redirect_stdout(output):
            asyncio.run(second_chunk())
        text = output.getvalue()
        self.assertIn("tool ls", text)
        self.assertIn('path: ".miki"', text)
        self.assertEqual(text.count("tool ls"), 1)
        self.assertEqual(text.count("path:"), 1)
        self.assertNotIn("arguments:", text)

    def test_tool_call_renderer_does_not_repeat_multiline_string_on_start(self):
        reporter = TerminalReporter(color=False)
        arguments = json.dumps(
            {
                "path": "/tmp/preload.js",
                "content": "const x = 1;\nconst y = 2;\n",
            },
            ensure_ascii=False,
        )
        call = {
            "id": "call_write",
            "type": "function",
            "function": {"name": "Write", "arguments": arguments},
        }

        async def render():
            await reporter.tool_call_text(
                call,
                {
                    "index": 0,
                    "tool_name": "Write",
                    "tool_description": "Create a new file.",
                    "arguments_delta": arguments,
                    "arguments": arguments,
                },
            )
            await reporter.tool_start(call)
            reporter.finish()

        output = StringIO()
        with redirect_stdout(output):
            asyncio.run(render())
        text = output.getvalue()
        self.assertEqual(text.count('path: "/tmp/preload.js"'), 1)
        self.assertEqual(text.count("content:\n"), 1)
        self.assertIn("  const x = 1;\n  const y = 2;\n", text)
        self.assertNotIn("\\nconst y", text)

    def test_tool_call_renderer_never_reprints_streamed_arguments_for_other_tools(self):
        reporter = TerminalReporter(color=False)
        arguments = json.dumps(
            {
                "path": "/tmp/file.txt",
                "edits": [{"oldText": "old\ntext", "newText": "new\ntext"}],
            },
            ensure_ascii=False,
        )
        call = {
            "id": "call_edit",
            "type": "function",
            "function": {"name": "Edit", "arguments": arguments},
        }

        async def render():
            await reporter.tool_call_text(
                call,
                {
                    "index": 0,
                    "tool_name": "Edit",
                    "tool_description": "Edit a file.",
                    "arguments_delta": arguments,
                    "arguments": arguments,
                },
            )
            await reporter.tool_start(call)
            reporter.finish()

        output = StringIO()
        with redirect_stdout(output):
            asyncio.run(render())
        text = output.getvalue()
        self.assertEqual(text.count('path: "/tmp/file.txt"'), 1)
        self.assertEqual(text.count("edits:\n"), 1)
        self.assertEqual(text.count("- oldText:"), 1)
        self.assertEqual(text.count("  newText:"), 1)
        self.assertIn("    old\n    text", text)
        self.assertIn("    new\n    text", text)

    def test_tool_call_colorizer_does_not_treat_json_content_as_argument_keys(self):
        reporter = TerminalReporter(color=True)
        text = 'oldText:\n  {\n    "name": "pomodoro"\n  }\n'

        output = StringIO()
        with redirect_stdout(output):
            reporter._print_tool_arguments(text)
        rendered = output.getvalue()
        self.assertIn("\x1b[33;1moldText:\x1b[0m", rendered)
        self.assertNotIn('\x1b[33;1m    "name":\x1b[0m', rendered)
        self.assertIn('\x1b[96m    "name": "pomodoro"\x1b[0m', rendered)

    def test_cli_shows_reasoning_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session.jsonl"
            result = self.run_cli("--session", str(session), "show reasoning")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("think step 1. think step 2.", result.stdout)
            self.assertIn("final answer", result.stdout)
            self.assertNotIn("---", result.stdout)
            entries = [
                json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
            ]
            assistant_entries = [entry for entry in entries if entry.get("type") == "assistant"]
            self.assertEqual(assistant_entries[-1]["text"], "final answer")
            self.assertEqual(assistant_entries[-1]["reasoning"], "think step 1. think step 2.")
            self.assertNotIn("think step", assistant_entries[-1]["text"])


if __name__ == "__main__":
    unittest.main()
