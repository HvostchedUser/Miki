from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock, patch

from miki import OpenAIClient
from miki.client import DEFAULT_BASE_URL, DEFAULT_MODEL


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    mode = "normal"
    failures_left = 0
    release_stream = threading.Event()

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        if self.mode == "bad_models_json":
            self._send_raw(b"{bad json")
            return
        if self.mode == "models_with_context":
            self._send_json({"data": [{"id": "fake-model", "meta": {"context": 12345}}]})
            return
        self._send_json({"data": [{"id": "fake-model"}]})

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.requests.append(payload)
        if self.path == "/tokenize":
            if self.mode == "tokenize":
                self._send_json({"tokens": [1, 2, 3, 4]})
                return
            self.send_error(404)
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if self.mode == "flaky_completion" and self.failures_left > 0:
            type(self).failures_left -= 1
            self.send_response(500)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"temporary"}')
            return
        if self.mode == "client_error":
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"unsupported field"}}')
            return
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            if self.mode in {"bad_stream_json", "bad_completion_json"}:
                self.wfile.write(b"data: {bad json\n\n")
                return
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n')
            if self.mode == "waiting_stream":
                self.wfile.flush()
                self.release_stream.wait(timeout=5)
                return
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if self.mode == "bad_completion_json":
            self._send_raw(b"{bad json")
            return
        self._send_json({"choices": [{"message": {"content": "complete"}}]})

    def _send_raw(self, data):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class OpenAIClientTests(unittest.TestCase):
    def setUp(self):
        FakeOpenAIHandler.requests = []
        FakeOpenAIHandler.mode = "normal"
        FakeOpenAIHandler.failures_left = 0
        FakeOpenAIHandler.release_stream = threading.Event()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.client = OpenAIClient(
            base_url=f"http://{host}:{port}/v1", api_key="test", model="fake-model", retry_delay=0
        )

    def tearDown(self):
        FakeOpenAIHandler.release_stream.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_defaults_match_bundled_profile(self):
        with patch.dict("os.environ", {}, clear=True):
            client = OpenAIClient()
        self.assertEqual(client.base_url, DEFAULT_BASE_URL)
        self.assertEqual(client.model, DEFAULT_MODEL)

    def test_list_models(self):
        self.assertEqual(self.client.list_models()[0]["id"], "fake-model")

    def test_closing_stream_unblocks_the_http_reader(self):
        FakeOpenAIHandler.mode = "waiting_stream"
        self.client.timeout = 2

        async def consume():
            stream = self.client.stream_chat([{"role": "user", "content": "hello"}])
            first = await anext(stream)
            self.assertEqual(first["choices"][0]["delta"]["content"], "hel")
            started = time.monotonic()
            await stream.aclose()
            self.assertLess(time.monotonic() - started, 1)

        asyncio.run(consume())

    def test_private_ca_is_used_for_https_requests(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"data":[{"id":"secure-model"}]}'
        ssl_context = object()
        with (
            patch(
                "miki.client.ssl.create_default_context",
                return_value=ssl_context,
            ) as create_context,
            patch(
                "miki.client.urllib.request.urlopen",
                return_value=response,
            ) as open_url,
        ):
            client = OpenAIClient(
                base_url="https://inference.example/v1",
                api_key="test",
                model="secure-model",
                ca_file="~/private-ca.crt",
            )
            self.assertEqual(client.list_models()[0]["id"], "secure-model")

        expected_ca = os.path.abspath(os.path.expanduser("~/private-ca.crt"))
        create_context.assert_called_once_with(cafile=expected_ca)
        self.assertIs(open_url.call_args.kwargs["context"], ssl_context)

    def test_context_window_for_model_reads_metadata(self):
        FakeOpenAIHandler.mode = "models_with_context"
        self.assertEqual(self.client.context_window_for_model(), 12345)

    def test_token_count_uses_root_tokenize_when_available(self):
        FakeOpenAIHandler.mode = "tokenize"
        self.assertEqual(self.client.token_count("hello"), 4)
        self.assertEqual(
            FakeOpenAIHandler.requests[-1], {"content": "hello", "model": "fake-model"}
        )

    def test_complete_text(self):
        result = asyncio.run(self.client.complete_text([{"role": "user", "content": "hi"}]))
        self.assertEqual(result, "hello")
        self.assertEqual(
            FakeOpenAIHandler.requests[-1],
            {
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )

    def test_complete_text_can_send_tool_choice(self):
        tools = [
            {
                "type": "function",
                "function": {"name": "noop", "description": "No-op.", "parameters": {}},
            }
        ]
        result = asyncio.run(
            self.client.complete_text(
                [{"role": "user", "content": "hi"}],
                tools=tools,
                tool_choice="none",
            )
        )
        self.assertEqual(result, "hello")
        self.assertEqual(FakeOpenAIHandler.requests[-1]["tools"], tools)
        self.assertEqual(FakeOpenAIHandler.requests[-1]["tool_choice"], "none")

    def test_complete_text_applies_current_output_token_limit(self):
        result = asyncio.run(
            self.client.complete_text(
                [{"role": "user", "content": "hi"}],
                max_output_tokens=321,
            )
        )
        self.assertEqual(result, "hello")
        self.assertEqual(FakeOpenAIHandler.requests[-1]["max_completion_tokens"], 321)

    def test_output_limit_tightens_configured_legacy_field(self):
        client = OpenAIClient(
            base_url=self.client.base_url,
            api_key="test",
            model="fake-model",
            extra_body={"max_tokens": 900},
            retry_delay=0,
        )
        asyncio.run(
            client.complete_text(
                [{"role": "user", "content": "hi"}],
                max_output_tokens=500,
            )
        )
        payload = FakeOpenAIHandler.requests[-1]
        self.assertEqual(payload["max_tokens"], 500)
        self.assertNotIn("max_completion_tokens", payload)

    def test_output_limit_never_loosens_configured_limit(self):
        client = OpenAIClient(
            base_url=self.client.base_url,
            api_key="test",
            model="fake-model",
            extra_body={"max_completion_tokens": 200},
            retry_delay=0,
        )
        asyncio.run(
            client.complete_text(
                [{"role": "user", "content": "hi"}],
                max_output_tokens=500,
            )
        )
        self.assertEqual(FakeOpenAIHandler.requests[-1]["max_completion_tokens"], 200)

    def test_output_limit_never_sends_legacy_and_current_fields_together(self):
        client = OpenAIClient(
            base_url=self.client.base_url,
            api_key="test",
            model="fake-model",
            extra_body={"max_tokens": 300, "max_completion_tokens": 200},
            retry_delay=0,
        )
        asyncio.run(
            client.complete_text(
                [{"role": "user", "content": "hi"}],
                max_output_tokens=500,
            )
        )
        payload = FakeOpenAIHandler.requests[-1]
        self.assertEqual(payload["max_tokens"], 200)
        self.assertNotIn("max_completion_tokens", payload)

    def test_complete_text_adds_extra_body(self):
        client = OpenAIClient(
            base_url=self.client.base_url,
            api_key="test",
            model="fake-model",
            extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
            retry_delay=0,
        )
        result = asyncio.run(client.complete_text([{"role": "user", "content": "hi"}]))
        self.assertEqual(result, "hello")
        self.assertEqual(
            FakeOpenAIHandler.requests[-1]["chat_template_kwargs"],
            {"preserve_thinking": True},
        )

    def test_stream_chat(self):
        async def collect():
            chunks = []
            async for chunk in self.client.stream_chat([{"role": "user", "content": "hi"}]):
                chunks.append(chunk["choices"][0]["delta"]["content"])
            return chunks

        self.assertEqual(asyncio.run(collect()), ["hel", "lo"])
        self.assertEqual(
            FakeOpenAIHandler.requests[-1],
            {
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )

    def test_stream_can_select_a_model_when_no_default_is_configured(self):
        self.client.model = ""

        async def collect():
            return [
                chunk
                async for chunk in self.client.stream_chat([{"role": "user", "content": "hi"}])
            ]

        self.assertTrue(asyncio.run(collect()))
        self.assertEqual(FakeOpenAIHandler.requests[-1]["model"], "fake-model")

    def test_closing_stream_stops_its_worker(self):
        stopped = threading.Event()

        def stream_once(payload, control=None):
            yield {"choices": [{"delta": {"content": "first"}}]}
            while not control.cancelled:
                stopped.wait(0.01)
            stopped.set()

        async def consume():
            stream = self.client.stream_chat([{"role": "user", "content": "hi"}])
            await anext(stream)
            await stream.aclose()
            self.assertTrue(await asyncio.to_thread(stopped.wait, 1))

        with patch.object(self.client, "_stream_chat_once", side_effect=stream_once):
            asyncio.run(consume())

    def test_stream_retry_remains_safe_after_role_only_frame(self):
        attempts = 0

        def stream_once(_payload):
            nonlocal attempts
            attempts += 1
            yield {"choices": [{"delta": {"role": "assistant"}}]}
            if attempts == 1:
                raise ConnectionError("gateway closed while loading the model")
            yield {"choices": [{"delta": {"content": "ready"}}]}

        client = OpenAIClient(
            base_url=self.client.base_url,
            api_key="test",
            model="fake-model",
            retries=1,
            retry_delay=0,
        )
        with patch.object(client, "_stream_chat_once", side_effect=stream_once):
            chunks = list(client._stream_chat_sync({}))

        self.assertEqual(attempts, 2)
        self.assertEqual(chunks[-1]["choices"][0]["delta"]["content"], "ready")

    def test_stream_does_not_retry_after_model_output(self):
        attempts = 0

        def stream_once(_payload):
            nonlocal attempts
            attempts += 1
            yield {"choices": [{"delta": {"content": "started"}}]}
            raise ConnectionError("gateway closed after output")

        client = OpenAIClient(
            base_url=self.client.base_url,
            api_key="test",
            model="fake-model",
            retries=2,
            retry_delay=0,
        )
        with patch.object(client, "_stream_chat_once", side_effect=stream_once):
            with self.assertRaises(ConnectionError):
                list(client._stream_chat_sync({}))

        self.assertEqual(attempts, 1)

    def test_stream_chat_applies_output_token_limit(self):
        async def collect():
            async for _chunk in self.client.stream_chat(
                [{"role": "user", "content": "hi"}],
                max_output_tokens=123,
            ):
                pass

        asyncio.run(collect())
        self.assertEqual(FakeOpenAIHandler.requests[-1]["max_completion_tokens"], 123)

    def test_list_models_reports_invalid_json(self):
        FakeOpenAIHandler.mode = "bad_models_json"
        with self.assertRaisesRegex(RuntimeError, "Invalid JSON from GET /v1/models"):
            self.client.list_models()

    def test_complete_text_reports_invalid_json(self):
        FakeOpenAIHandler.mode = "bad_completion_json"
        with self.assertRaisesRegex(
            RuntimeError, "Invalid streaming JSON from POST /chat/completions"
        ):
            asyncio.run(self.client.complete_text([{"role": "user", "content": "hi"}]))

    def test_complete_text_retries_failed_requests(self):
        FakeOpenAIHandler.mode = "flaky_completion"
        FakeOpenAIHandler.failures_left = 5
        result = asyncio.run(self.client.complete_text([{"role": "user", "content": "hi"}]))
        self.assertEqual(result, "hello")
        self.assertEqual(len(FakeOpenAIHandler.requests), 6)

    def test_complete_text_does_not_retry_nonretryable_client_error(self):
        FakeOpenAIHandler.mode = "client_error"
        with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
            asyncio.run(self.client.complete_text([{"role": "user", "content": "hi"}]))
        self.assertEqual(len(FakeOpenAIHandler.requests), 1)

    def test_complete_text_can_disable_internal_retries_for_compaction(self):
        FakeOpenAIHandler.mode = "flaky_completion"
        FakeOpenAIHandler.failures_left = 5
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            asyncio.run(
                self.client.complete_text(
                    [{"role": "user", "content": "hi"}],
                    max_retries=0,
                )
            )
        self.assertEqual(len(FakeOpenAIHandler.requests), 1)

    def test_stream_chat_reports_invalid_json(self):
        FakeOpenAIHandler.mode = "bad_stream_json"

        async def collect():
            async for _chunk in self.client.stream_chat([{"role": "user", "content": "hi"}]):
                pass

        with self.assertRaisesRegex(
            RuntimeError, "Invalid streaming JSON from POST /chat/completions"
        ):
            asyncio.run(collect())


if __name__ == "__main__":
    unittest.main()
