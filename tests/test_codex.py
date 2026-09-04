from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import miki.codex as codex_module
from miki import Agent, JsonlSession, OpenAIClient, ProviderCompactionRequest
from miki.client import APIError, DEFAULT_CONTEXT_WINDOW
from miki.codex import (
    CodexClient,
    CodexCompactionAdapter,
    account_status,
    cancel_login,
    codex_auth_file,
    decode_model_variant,
    encode_model_variant,
    login_status,
    logout,
    refresh_tokens,
    start_login,
)
from miki.cli import main as cli_main
from miki.providers import (
    Provider,
    create_provider_client,
    get_provider,
    provider_ids,
    register_provider,
    unregister_provider,
)


def _jwt(claims: dict[str, Any]) -> str:
    def encode(value: dict[str, Any]) -> str:
        raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{encode({'alg': 'none', 'typ': 'JWT'})}.{encode(claims)}.signature"


class FakeCodexHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    requests_lock = threading.Lock()

    models = {
        "models": [
            {
                "slug": "gpt-codex-test",
                "display_name": "GPT Codex Test",
                "description": "The visible test model.",
                "visibility": "list",
                "default_reasoning_level": "high",
                "supported_reasoning_levels": [
                    {"effort": "low", "description": "Faster."},
                    {"effort": "high", "description": "Deeper."},
                ],
                "context_window": 128_000,
                "multi_agent_version": "v1",
            },
            {
                "slug": "hidden-model",
                "display_name": "Hidden",
                "visibility": "hide",
                "supported_reasoning_levels": [{"effort": "medium"}],
            },
            {
                "slug": "unsupported-model",
                "display_name": "Unsupported",
                "visibility": "list",
                "supported_in_api": False,
                "supported_reasoning_levels": [{"effort": "medium"}],
            },
        ]
    }

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    @classmethod
    def reset(cls) -> None:
        with cls.requests_lock:
            cls.requests = []

    def _record(self, *, payload: Any = None, body: bytes = b"") -> None:
        record = {
            "method": self.command,
            "path": self.path,
            "headers": {key.lower(): value for key, value in self.headers.items()},
            "payload": payload,
            "body": body,
        }
        with type(self).requests_lock:
            type(self).requests.append(record)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._record()
        path = self.path.split("?", 1)[0]
        if path == "/codex/models":
            self._send_json(type(self).models)
        elif path == "/wham/usage":
            self._send_json(
                {
                    "plan_type": "plus",
                    "rate_limit": {
                        "primary_window": {"used_percent": 37, "reset_after_seconds": 600}
                    },
                }
            )
        elif path == "/wham/profiles/me":
            self._send_json({"tokens": {"balance": 1234}})
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("content-length", "0"))
        body = self.rfile.read(length)
        payload = json.loads(body.decode("utf-8"))
        self._record(payload=payload, body=body)
        if self.path != "/codex/responses":
            self.send_error(404)
            return

        input_items = payload.get("input") or []
        is_compaction = bool(
            input_items
            and isinstance(input_items[-1], dict)
            and input_items[-1].get("type") == "compaction_trigger"
        )
        if is_compaction:
            events = [
                {"type": "response.created", "response": {"id": "resp_compact"}},
                {
                    "type": "response.output_item.done",
                    "item": {
                        "id": "cmp_test",
                        "type": "compaction",
                        "encrypted_content": "opaque-compact-checkpoint",
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_compact",
                        "usage": {
                            "input_tokens": 800,
                            "input_tokens_details": {"cached_tokens": 760},
                            "output_tokens": 25,
                            "total_tokens": 825,
                        },
                    },
                },
            ]
        else:
            events = [
            {"type": "response.created", "response": {"id": "resp_test"}},
            {"type": "response.reasoning_summary_text.delta", "delta": "checking"},
            {"type": "response.output_text.delta", "delta": "hello"},
            {
                "type": "response.output_item.added",
                "item": {
                    "id": "fc_new",
                    "type": "function_call",
                    "call_id": "call_new",
                    "name": "get_weather",
                    "arguments": "",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_new",
                "delta": '{"city":',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_new",
                "delta": '"Paris"}',
            },
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "rs_new",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "checking"}],
                    "encrypted_content": "opaque-ciphertext",
                },
            },
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "fc_new",
                    "type": "function_call",
                    "call_id": "call_new",
                    "name": "get_weather",
                    "arguments": '{"city":"Paris"}',
                },
            },
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "msg_new",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello"}],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_test",
                    "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
                },
            },
            ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event, separators=(",", ":")).encode("utf-8") + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _send_json(self, value: Any) -> None:
        body = json.dumps(value, separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ProviderRegistryTests(unittest.TestCase):
    def test_builtin_providers_share_an_extensible_registry(self) -> None:
        self.assertTrue(
            {"openai", "starlight", "codex"}.issubset(
                provider_ids()
            )
        )
        self.assertEqual(get_provider("CoDeX").id, "codex")

        class SampleClient:
            def __init__(self, marker: str = "default"):
                self.marker = marker

        provider = Provider("test-provider", "Test Provider", SampleClient)
        self.assertIsNone(provider.compaction_adapter_factory)
        self.assertIsNone(provider.create_compaction_adapter(SampleClient()))
        try:
            self.assertIs(register_provider(provider), provider)
            self.assertIs(get_provider("TEST-PROVIDER"), provider)
            self.assertEqual(create_provider_client("test-provider", marker="made").marker, "made")
            with self.assertRaisesRegex(ValueError, "already registered"):
                register_provider(provider)
        finally:
            if "test-provider" in provider_ids():
                unregister_provider("test-provider")

        with self.assertRaisesRegex(ValueError, "Unknown provider"):
            get_provider("test-provider")

        codex = get_provider("codex")
        self.assertTrue(codex.requires_login)
        self.assertFalse(codex.supports_api_key)
        self.assertFalse(codex.supports_base_url)
        self.assertTrue(codex.managed_credentials)
        self.assertTrue(codex.model_catalog_authoritative)
        self.assertEqual(codex.settings_fields, ("model",))
        self.assertIsNone(get_provider("openai").compaction_adapter_factory)
        self.assertIsNone(get_provider("starlight").compaction_adapter_factory)
        self.assertIsNotNone(codex.compaction_adapter_factory)

        first_client = codex.create_client(model="")
        second_client = codex.create_client(model="")
        first_adapter = codex.create_compaction_adapter(first_client)
        second_adapter = codex.create_compaction_adapter(second_client)
        self.assertIsInstance(first_adapter, CodexCompactionAdapter)
        self.assertIs(first_adapter.client, first_client)
        self.assertIsNot(first_adapter, second_adapter)
        self.assertIs(second_adapter.client, second_client)

    def test_provider_login_contract_requires_status_and_account_handlers(self) -> None:
        class SampleClient:
            pass

        with self.assertRaisesRegex(ValueError, "both start_login_handler"):
            register_provider(
                Provider(
                    "invalid-login-start",
                    "Invalid login",
                    SampleClient,
                    start_login_handler=lambda: {},
                )
            )
        with self.assertRaisesRegex(ValueError, "account_status_handler"):
            register_provider(
                Provider(
                    "invalid-login-account",
                    "Invalid login",
                    SampleClient,
                    start_login_handler=lambda: {},
                    login_status_handler=lambda _login_id: {},
                )
            )
        with self.assertRaisesRegex(ValueError, "compaction_adapter_factory"):
            register_provider(
                Provider(
                    "invalid-compaction-factory",
                    "Invalid compaction factory",
                    SampleClient,
                    compaction_adapter_factory="not callable",  # type: ignore[arg-type]
                )
            )
        malformed = Provider(
            "invalid-compaction-adapter",
            "Invalid compaction adapter",
            SampleClient,
            compaction_adapter_factory=lambda _client: object(),  # type: ignore[return-value]
        )
        with self.assertRaisesRegex(TypeError, "missing callable methods"):
            malformed.create_compaction_adapter(SampleClient())

    def test_codex_factory_returns_the_subscription_client(self) -> None:
        client = create_provider_client("codex", model=encode_model_variant("gpt-test", "low"))
        self.assertIsInstance(client, CodexClient)

    def test_compaction_adapter_factory_binds_after_client_session_configuration(self) -> None:
        events: list[str] = []

        class SampleClient:
            def __init__(self, **_kwargs: Any):
                self.configured = False

            def configure_session(self, _path: str) -> None:
                self.configured = True
                events.append("configured")

        class SampleAdapter:
            def __init__(self, client: SampleClient):
                self.client = client

            def is_available(self):
                return False

            async def compact(self, _request):
                return None

            def accepts_checkpoint(self, _state):
                return False

            def replay_message(self, _state):
                return {}

            def is_checkpoint_rejection(self, _error):
                return False

        def adapter_factory(client: SampleClient) -> SampleAdapter:
            self.assertTrue(client.configured)
            events.append("adapter")
            return SampleAdapter(client)

        provider = Provider(
            "session-aware-compaction",
            "Session-aware compaction",
            SampleClient,
            compaction_adapter_factory=adapter_factory,
        )
        register_provider(provider)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                agent = Agent(
                    api=provider.id,
                    session=Path(temporary) / "session.jsonl",
                )
        finally:
            unregister_provider(provider.id)

        self.assertEqual(events, ["configured", "adapter"])
        self.assertIs(agent.compaction_adapter.client, agent.client)

    def test_explicit_codex_provider_does_not_inherit_generic_endpoint_or_default_preset(self) -> None:
        class DummyClient:
            def configure_session(self, _path: str) -> None:
                return

        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ,
            {
                "MIKI_BASE_URL": "https://stale-generic.example/v1",
                "OPENAI_BASE_URL": "https://stale-openai.example/v1",
                "MIKI_MODEL": "",
                "OPENAI_MODEL": "stale-openai-model",
                "MIKI_CODEX_MODEL": "",
                "OPENAI_CONTEXT_WINDOW": "1234",
            },
        ), patch("miki.core.create_provider_client", return_value=DummyClient()) as factory:
            agent = Agent(
                api="codex",
                session=Path(temporary) / "session.jsonl",
            )
        self.assertEqual(agent.api, "codex")
        self.assertEqual(agent.model, "")
        self.assertEqual(agent.context_window, DEFAULT_CONTEXT_WINDOW)
        self.assertNotIn("base_url", factory.call_args.kwargs)
        self.assertNotIn("api_key", factory.call_args.kwargs)
        self.assertEqual(factory.call_args.kwargs["extra_body"], {})

    def test_registered_provider_capabilities_control_agent_configuration(self) -> None:
        captured: dict[str, Any] = {}

        class AccountClient:
            def __init__(self, **kwargs: Any):
                captured.update(kwargs)

            def configure_session(self, _path: str) -> None:
                return

        provider = Provider(
            "account-catalog",
            "Account catalog",
            AccountClient,
            requires_login=True,
            supports_api_key=False,
            supports_base_url=False,
            managed_credentials=True,
            model_catalog_authoritative=True,
            settings_fields=("model", "region"),
        )
        register_provider(provider)
        try:
            with tempfile.TemporaryDirectory() as temporary, patch.dict(
                os.environ,
                {
                    "MIKI_BASE_URL": "https://stale-generic.example/v1",
                    "MIKI_API_KEY": "stale-generic-secret",
                    "MIKI_MODEL": "",
                    "MIKI_ACCOUNT_CATALOG_MODEL": "",
                },
            ):
                agent = Agent(
                    api="account-catalog",
                    api_key="explicit-secret",
                    provider_options={"region": "eu", "undeclared": "no"},
                    session=Path(temporary) / "session.jsonl",
                )
        finally:
            unregister_provider("account-catalog")

        self.assertEqual(agent.api, "account-catalog")
        self.assertEqual(agent.model, "")
        self.assertNotIn("base_url", captured)
        self.assertNotIn("api_key", captured)
        self.assertEqual(captured["region"], "eu")
        self.assertNotIn("undeclared", captured)

    def test_openai_wire_strips_generic_provider_state(self) -> None:
        client = OpenAIClient(base_url="http://unused.test/v1", retries=0)
        captured: dict[str, Any] = {}

        def request(_method: str, _path: str, payload: dict[str, Any]) -> dict[str, Any]:
            captured.update(payload)
            return {"choices": [{"message": {"content": "ok"}}]}

        client._request_json = request  # type: ignore[method-assign]
        result = asyncio.run(
            client.complete_text(
                [
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "content": "prior",
                        "provider_state": {"provider": "codex", "items": [{"encrypted_content": "secret"}]},
                    },
                ]
            )
        )
        self.assertEqual(result, "ok")
        self.assertTrue(all("provider_state" not in message for message in captured["messages"]))

    def test_agent_persists_and_rebuilds_opaque_provider_state(self) -> None:
        state = {
            "provider": "codex",
            "items": [{"id": "rs_1", "type": "reasoning", "encrypted_content": "opaque"}],
        }

        class StateClient:
            def configure_session(self, _path: str) -> None:
                return

            async def stream_chat(self, _messages: Any, tools: Any = None, model: Any = None):
                del tools, model
                yield {"choices": [{"delta": {"content": "answer"}}]}
                yield {"choices": [{"delta": {}}], "provider_state": state}

        with tempfile.TemporaryDirectory() as temporary:
            session_path = Path(temporary) / "session.jsonl"
            agent = Agent(client=StateClient(), session=session_path, context_window=4096)
            self.assertEqual(asyncio.run(agent.run("question")), "answer")
            assistant = [entry for entry in agent.session.entries() if entry.get("type") == "assistant"][-1]
            self.assertEqual(assistant["provider_state"], state)

            reloaded = JsonlSession.load(session_path)
            rebuilt = Agent(client=StateClient(), session=reloaded, context_window=4096).build_context()
            assistant_message = [message for message in rebuilt if message.get("role") == "assistant"][-1]
            self.assertEqual(assistant_message["provider_state"], state)

    def test_cli_auth_is_predispatched_but_login_remains_an_ordinary_prompt(self) -> None:
        class FakeProvider:
            def account_status(self) -> dict[str, Any]:
                return {"provider": "codex", "supported": True, "authenticated": False}

        with patch("miki.cli.get_provider", return_value=FakeProvider()):
            self.assertEqual(cli_main(["auth", "status", "codex"]), 0)

        async_main = AsyncMock(return_value=0)
        with patch("miki.cli.async_main", async_main):
            self.assertEqual(cli_main(["login"]), 0)
        async_main.assert_awaited_once_with(["login"])


class CodexReasoningSummaryRegressionTests(unittest.TestCase):
    """Socket-free fixtures for the ChatGPT-subscription reasoning wire."""

    @staticmethod
    def _stream(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        class FixtureResponse:
            def __init__(self) -> None:
                self.lines: list[bytes] = []
                for event in events:
                    encoded = json.dumps(event, separators=(",", ":")).encode("utf-8")
                    self.lines.extend((b"data: " + encoded + b"\n", b"\n"))
                self.lines.extend((b"data: [DONE]\n", b"\n"))

            def __iter__(self):
                return iter(self.lines)

            def __enter__(self):
                return self

            def __exit__(self, *_args: Any) -> bool:
                return False

            def close(self) -> None:
                return

        client = CodexClient(base_url="http://unused.invalid/codex", auth_file="unused", retries=0)
        with patch.object(client, "_response_headers", return_value={}), patch(
            "miki.codex.urllib.request.urlopen",
            return_value=FixtureResponse(),
        ):
            return list(client._stream_responses_once({"input": []}))

    def test_distinct_summary_items_are_lines_but_token_deltas_stay_contiguous(self) -> None:
        events = [
            {"type": "response.created", "response": {"id": "resp_summary_lines"}},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_primary", "output_index": 0, "summary_index": 0, "delta": "Deciding citation "},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_primary", "output_index": 0, "summary_index": 0, "delta": "format and event dating"},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_primary", "output_index": 0, "summary_index": 1, "delta": "Drafting detailed itinerary "},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_primary", "output_index": 0, "summary_index": 1, "delta": "with timings"},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_follow_up", "output_index": 1, "summary_index": 0, "delta": "Planning Saturday itinerary "},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_follow_up", "output_index": 1, "summary_index": 0, "delta": "with museum visits"},
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.completed", "response": {"id": "resp_summary_lines", "usage": {}}},
        ]
        chunks = self._stream(events)
        parts = [
            str(chunk["choices"][0]["delta"]["reasoning_content"])
            for chunk in chunks
            if "reasoning_content" in chunk["choices"][0]["delta"]
        ]
        self.assertEqual(
            parts,
            [
                "Deciding citation ",
                "format and event dating",
                "\nDrafting detailed itinerary ",
                "with timings",
                "\nPlanning Saturday itinerary ",
                "with museum visits",
            ],
        )
        expected = (
            "Deciding citation format and event dating\n"
            "Drafting detailed itinerary with timings\n"
            "Planning Saturday itinerary with museum visits"
        )
        self.assertEqual("".join(parts), expected)

        class ReplayClient:
            def configure_session(self, _path: str) -> None:
                return

            async def stream_chat(self, _messages: Any, **_kwargs: Any):
                for chunk in chunks:
                    yield chunk

        with tempfile.TemporaryDirectory() as temporary:
            session_path = Path(temporary) / "summary-lines.jsonl"
            agent = Agent(client=ReplayClient(), session=session_path, context_window=4096)
            self.assertEqual(asyncio.run(agent.run("Plan the trip.")), "Done.")
            persisted = [
                entry
                for entry in JsonlSession.load(session_path).entries()
                if entry.get("type") == "assistant"
            ][-1]
            self.assertEqual(persisted["reasoning"], expected)

    def test_unindexed_legacy_summary_deltas_remain_verbatim(self) -> None:
        chunks = self._stream(
            [
                {"type": "response.created", "response": {"id": "resp_legacy"}},
                {"type": "response.reasoning_summary_text.delta", "delta": "legacy "},
                {"type": "response.reasoning_summary_text.delta", "delta": "summary"},
                {"type": "response.completed", "response": {"id": "resp_legacy", "usage": {}}},
            ]
        )
        parts = [
            str(chunk["choices"][0]["delta"].get("reasoning_content") or "")
            for chunk in chunks
        ]
        self.assertEqual("".join(parts), "legacy summary")


class CodexClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.auth_path = Path(self.temporary.name) / "codex-auth.json"
        auth_claims = {
            "chatgpt_account_id": "acct_test_123",
            "chatgpt_plan_type": "plus",
            "chatgpt_user_id": "user_test_123",
            "chatgpt_account_is_fedramp": True,
        }
        id_token = _jwt(
            {
                "email": "miki@example.test",
                "https://api.openai.com/profile": {"email": "miki@example.test"},
                "https://api.openai.com/auth": auth_claims,
            }
        )
        access_token = _jwt(
            {
                "exp": int(time.time()) + 3_600,
                "https://api.openai.com/auth": auth_claims,
            }
        )
        self.auth_path.write_text(
            json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "OPENAI_API_KEY": None,
                    "tokens": {
                        "id_token": id_token,
                        "access_token": access_token,
                        "refresh_token": "refresh-test-token",
                        "account_id": "acct_test_123",
                    },
                    "last_refresh": "2026-07-29T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        self.environment = patch.dict(
            os.environ,
            {
                "MIKI_CODEX_AUTH_FILE": str(self.auth_path),
                "MIKI_CODEX_CLIENT_VERSION": "9.8.7-test",
                "MIKI_CODEX_NATIVE_COMPACTION": "1",
            },
        )
        self.environment.start()

        FakeCodexHandler.reset()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeCodexHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.root_url = f"http://{host}:{port}"
        self.client = CodexClient(
            base_url=f"{self.root_url}/codex",
            usage_base_url=self.root_url,
            auth_file=self.auth_path,
            model=encode_model_variant("gpt-codex-test", "high"),
            retries=0,
        )

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.environment.stop()
        self.temporary.cleanup()

    def _request(self, method: str, path_prefix: str) -> dict[str, Any]:
        with FakeCodexHandler.requests_lock:
            return next(
                request
                for request in FakeCodexHandler.requests
                if request["method"] == method and request["path"].startswith(path_prefix)
            )

    def test_auth_path_status_claims_and_required_headers(self) -> None:
        self.assertEqual(codex_auth_file(), self.auth_path)
        status = account_status()
        self.assertTrue(status["authenticated"])
        self.assertEqual(status["status"], "authenticated")
        self.assertEqual(status["account_id"], "acct_test_123")
        self.assertEqual(status["email"], "miki@example.test")
        self.assertEqual(status["plan"], "plus")
        self.assertEqual(status["user_id"], "user_test_123")
        self.assertTrue(status["fedramp"])
        self.assertNotIn("access_token", status)
        self.assertNotIn("refresh_token", status)

        self.client.list_models()
        request = self._request("GET", "/codex/models?")
        headers = request["headers"]
        self.assertTrue(headers["authorization"].startswith("Bearer "))
        self.assertEqual(headers["chatgpt-account-id"], "acct_test_123")
        self.assertEqual(headers["x-openai-fedramp"], "true")
        self.assertEqual(headers["originator"], "codex_cli_rs")
        self.assertIn("client_version=9.8.7-test", request["path"])

    def test_auth_path_override_precedes_codex_home(self) -> None:
        override = Path(self.temporary.name) / "override.json"
        codex_home = Path(self.temporary.name) / "codex-home"
        with patch.dict(
            os.environ,
            {"MIKI_CODEX_AUTH_FILE": str(override), "CODEX_HOME": str(codex_home)},
        ):
            self.assertEqual(codex_auth_file(), override)
        with patch.dict(os.environ, {"MIKI_CODEX_AUTH_FILE": "", "CODEX_HOME": str(codex_home)}):
            self.assertEqual(codex_auth_file(), codex_home / "auth.json")

    def test_models_expand_every_reasoning_effort_to_opaque_variants(self) -> None:
        models = self.client.list_models()
        self.assertEqual(len(models), 3)
        self.assertEqual(
            {model["reasoning_effort"] for model in models},
            {"low", "high", "medium"},
        )
        self.assertEqual(
            {model["model"] for model in models},
            {"gpt-codex-test", "unsupported-model"},
        )
        self.assertTrue(all(model["provider"] == "codex" for model in models))
        self.assertTrue(
            all(
                model["context_window"] == 128_000
                for model in models
                if model["model"] == "gpt-codex-test"
            )
        )
        self.assertEqual(sum(bool(model["is_default"]) for model in models), 1)
        self.assertTrue(next(model for model in models if model["reasoning_effort"] == "high")["is_default"])
        self.assertTrue(all(model["id"].startswith("codex:") for model in models))
        self.assertTrue(
            all(
                model["multi_agent_version"] == "v1"
                for model in models
                if model["model"] == "gpt-codex-test"
            )
        )
        self.assertNotIn("hidden-model", {model["model"] for model in models})
        self.assertIn("unsupported-model", {model["model"] for model in models})
        for model in models:
            self.assertEqual(
                decode_model_variant(model["id"]),
                (model["model"], model["reasoning_effort"]),
            )

        opaque = encode_model_variant("a/model:with punctuation", "xhigh")
        self.assertNotEqual(opaque, "a/model:with punctuation:xhigh")
        self.assertEqual(decode_model_variant(opaque), ("a/model:with punctuation", "xhigh"))
        self.assertEqual(decode_model_variant("plain-model"), ("plain-model", None))

    def test_models_sort_by_priority_before_selecting_the_default(self) -> None:
        models = codex_module._expand_models(
            {
                "models": [
                    {
                        "slug": "lower-priority",
                        "display_name": "Lower priority",
                        "visibility": "list",
                        "priority": 20,
                        "multiAgentVersion": "v2",
                        "default_reasoning_level": "high",
                        "supported_reasoning_levels": [
                            {"effort": "low"},
                            {"effort": "high"},
                        ],
                    },
                    {
                        "slug": "highest-priority",
                        "display_name": "Highest priority",
                        "visibility": "list",
                        "priority": 1,
                        "multi_agent_version": "future-version",
                        "default_reasoning_level": "medium",
                        "supported_reasoning_levels": [{"effort": "medium"}],
                    },
                ]
            }
        )

        self.assertEqual(
            [model["model"] for model in models],
            ["highest-priority", "lower-priority", "lower-priority"],
        )
        self.assertEqual([model["priority"] for model in models], [1, 20, 20])
        self.assertNotIn("multi_agent_version", models[0])
        self.assertEqual(
            [model["multi_agent_version"] for model in models[1:]],
            ["v2", "v2"],
        )
        defaults = [model for model in models if model["is_default"]]
        self.assertEqual(len(defaults), 1)
        self.assertEqual(
            (defaults[0]["model"], defaults[0]["reasoning_effort"]),
            ("highest-priority", "medium"),
        )

    def test_responses_request_and_sse_adapt_to_chat_stream(self) -> None:
        self.client.configure_session(str(Path(self.temporary.name) / "session.jsonl"))
        previous_reasoning = {
            "id": "rs_previous",
            "type": "reasoning",
            "encrypted_content": "previous-opaque-ciphertext",
            "summary": [],
        }
        previous_call = {
            "id": "fc_previous",
            "type": "function_call",
            "call_id": "call_previous",
            "name": "lookup",
            "arguments": '{"value":1}',
        }
        messages = [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "First question"},
            {
                "role": "assistant",
                "content": "This hook-patched text must replace the original response item.",
                "tool_calls": [
                    {
                        "id": "call_previous",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"value":1}'},
                    }
                ],
                "provider_state": {
                    "provider": "codex",
                    "items": [previous_reasoning, previous_call],
                },
            },
            {
                "role": "tool",
                "tool_call_id": "call_previous",
                "content": "tool result",
            },
            {"role": "user", "content": "What is next?"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]

        async def collect() -> list[dict[str, Any]]:
            chunks: list[dict[str, Any]] = []
            async for chunk in self.client.stream_chat(messages, tools=tools):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        response_request = self._request("POST", "/codex/responses")
        payload = response_request["payload"]
        self.assertEqual(payload["model"], "gpt-codex-test")
        self.assertEqual(payload["reasoning"], {"effort": "high", "summary": "auto"})
        self.assertEqual(payload["instructions"], "You are concise.")
        self.assertTrue(payload["stream"])
        self.assertFalse(payload["store"])
        self.assertEqual(payload["include"], ["reasoning.encrypted_content"])
        self.assertEqual(payload["prompt_cache_key"], self.client.thread_id)
        self.assertTrue(payload["parallel_tool_calls"])
        self.assertEqual(
            payload["tools"],
            [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "parameters": tools[0]["function"]["parameters"],
                    "strict": False,
                }
            ],
        )
        replayed_reasoning = {key: value for key, value in previous_reasoning.items() if key != "id"}
        replayed_call = {key: value for key, value in previous_call.items() if key != "id"}
        self.assertIn(replayed_reasoning, payload["input"])
        self.assertIn(replayed_call, payload["input"])
        self.assertEqual(replayed_call["call_id"], "call_previous")
        self.assertIn(
            {"type": "function_call_output", "call_id": "call_previous", "output": "tool result"},
            payload["input"],
        )
        self.assertTrue(
            any(
                item.get("role") == "assistant"
                and "hook-patched" in json.dumps(item).lower()
                for item in payload["input"]
                if isinstance(item, dict)
            )
        )
        self.assertEqual(response_request["headers"]["session-id"], self.client.session_id)
        self.assertEqual(response_request["headers"]["thread-id"], self.client.thread_id)
        self.assertEqual(response_request["headers"]["x-client-request-id"], self.client.thread_id)

        deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
        self.assertEqual("".join(str(delta.get("content") or "") for delta in deltas), "hello")
        self.assertEqual(
            "".join(str(delta.get("reasoning_content") or "") for delta in deltas),
            "checking",
        )

        tool_name = ""
        tool_arguments = ""
        tool_id = ""
        for delta in deltas:
            for tool_call in delta.get("tool_calls") or []:
                tool_id = str(tool_call.get("id") or tool_id)
                function = tool_call.get("function") or {}
                tool_name += str(function.get("name") or "")
                tool_arguments += str(function.get("arguments") or "")
        self.assertEqual(tool_id, "call_new")
        self.assertEqual(tool_name, "get_weather")
        self.assertEqual(tool_arguments, '{"city":"Paris"}')

        state_chunks = [chunk for chunk in chunks if isinstance(chunk.get("provider_state"), dict)]
        self.assertEqual(len(state_chunks), 1)
        provider_state = state_chunks[0]["provider_state"]
        self.assertEqual(provider_state["provider"], "codex")
        self.assertEqual(provider_state["response_id"], "resp_test")
        reasoning_items = [item for item in provider_state["items"] if item.get("type") == "reasoning"]
        self.assertEqual(reasoning_items[0]["encrypted_content"], "opaque-ciphertext")
        self.assertEqual(
            state_chunks[0]["usage"],
            {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        )

    def test_remote_compaction_v2_appends_only_trigger_and_replays_checkpoint(self) -> None:
        self.client.configure_session(str(Path(self.temporary.name) / "session.jsonl"))
        adapter = CodexCompactionAdapter(self.client)
        messages = [
            {"role": "system", "content": "Stable instructions."},
            {"role": "user", "content": "Keep this objective."},
            {"role": "assistant", "content": "Work in progress."},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a value.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        ordinary = self.client._response_payload(messages, tools, None, None)

        with patch.object(
            self.client,
            "_stream_responses_sync",
            wraps=self.client._stream_responses_sync,
        ) as stream_responses:
            outcome = asyncio.run(
                adapter.compact(
                    ProviderCompactionRequest(
                        messages=messages,
                        tools=tools,
                        model=self.client.model,
                        reason="threshold",
                    )
                )
            )
        self.assertEqual(stream_responses.call_args.kwargs["max_retries"], 2)
        self.assertIsNotNone(outcome)
        state = outcome.checkpoint
        request = self._request("POST", "/codex/responses")
        compact_payload = request["payload"]

        self.assertEqual(compact_payload["input"][:-1], ordinary["input"])
        self.assertEqual(compact_payload["input"][-1], {"type": "compaction_trigger"})
        self.assertEqual(
            {key: value for key, value in compact_payload.items() if key != "input"},
            {key: value for key, value in ordinary.items() if key != "input"},
        )
        self.assertEqual(compact_payload["prompt_cache_key"], self.client.thread_id)
        self.assertIn(
            "remote_compaction_v2",
            request["headers"]["x-codex-beta-features"].split(","),
        )
        self.assertEqual(state["provider"], "codex")
        self.assertEqual(outcome.method, "responses_remote_v2")
        self.assertNotIn("compaction_method", state)
        self.assertNotIn("usage", state)
        self.assertNotIn("latency_ms", state)
        self.assertEqual(state["response_id"], "resp_compact")
        self.assertTrue(adapter.accepts_checkpoint(state))
        self.assertEqual(state["compaction_provenance"]["format_version"], 1)
        self.assertEqual(outcome.usage["input_tokens_details"]["cached_tokens"], 760)
        self.assertGreaterEqual(outcome.latency_ms, 0)
        self.assertEqual(len(state["items"]), 1)
        self.assertEqual(state["items"][0]["encrypted_content"], "opaque-compact-checkpoint")
        legacy_state = json.loads(json.dumps(state))
        legacy_state.update(
            {
                "compaction_method": "responses_remote_v2",
                "usage": {"input_tokens": 1},
                "latency_ms": 1,
            }
        )
        self.assertTrue(adapter.accepts_checkpoint(legacy_state))
        missing_ciphertext = json.loads(json.dumps(state))
        missing_ciphertext["items"][0].pop("encrypted_content")
        self.assertFalse(adapter.accepts_checkpoint(missing_ciphertext))
        empty_ciphertext = json.loads(json.dumps(state))
        empty_ciphertext["items"][0]["encrypted_content"] = ""
        self.assertFalse(adapter.accepts_checkpoint(empty_ciphertext))
        unsupported_item = json.loads(json.dumps(state))
        unsupported_item["items"][0]["type"] = "reasoning"
        self.assertFalse(adapter.accepts_checkpoint(unsupported_item))
        duplicate_item = json.loads(json.dumps(state))
        duplicate_item["items"].append(dict(duplicate_item["items"][0]))
        self.assertFalse(adapter.accepts_checkpoint(duplicate_item))

        follow_up = self.client._response_payload(
            [
                {"role": "system", "content": "Stable instructions."},
                adapter.replay_message(legacy_state),
                {"role": "user", "content": "Continue."},
            ],
            tools,
            None,
            None,
        )
        self.assertEqual(follow_up["input"][0]["type"], "compaction")
        self.assertNotIn("id", follow_up["input"][0])
        self.assertEqual(follow_up["input"][1]["role"], "user")

        other_endpoint = CodexClient(
            base_url=f"{self.root_url}/other-codex",
            usage_base_url=self.root_url,
            auth_file=self.auth_path,
            model=encode_model_variant("gpt-codex-test", "high"),
            retries=0,
        )
        other_adapter = CodexCompactionAdapter(other_endpoint)
        self.assertFalse(other_adapter.accepts_checkpoint(state))
        wrong_account = json.loads(json.dumps(state))
        wrong_account["compaction_provenance"]["account_fingerprint"] = "different"
        self.assertFalse(adapter.accepts_checkpoint(wrong_account))

    def test_native_compaction_can_be_disabled_without_beta_header(self) -> None:
        with patch.dict(os.environ, {"MIKI_CODEX_NATIVE_COMPACTION": "0"}):
            client = CodexClient(
                base_url=f"{self.root_url}/codex",
                usage_base_url=self.root_url,
                auth_file=self.auth_path,
                model=encode_model_variant("gpt-codex-test", "high"),
                retries=0,
            )
        adapter = CodexCompactionAdapter(client)
        self.assertFalse(adapter.is_available())
        self.assertNotIn("x-codex-beta-features", client._response_headers())
        outcome = asyncio.run(
            adapter.compact(
                ProviderCompactionRequest(
                    messages=[{"role": "user", "content": "hello"}],
                    tools=[],
                    model=client.model,
                    reason="manual",
                )
            )
        )
        self.assertIsNone(outcome)

    def test_invalid_checkpoint_response_disables_native_replay(self) -> None:
        adapter = CodexCompactionAdapter(self.client)
        state = {
            "provider": "codex",
            "items": [
                {"type": "compaction", "encrypted_content": "expired"}
            ],
            "compaction_provenance": adapter._provenance(),
        }
        self.assertTrue(adapter.accepts_checkpoint(state))
        payload = self.client._response_payload(
            [
                adapter.replay_message(state)
            ],
            None,
            None,
            None,
        )
        error = APIError(
            "POST",
            "/responses",
            '{"error":{"message":"invalid compaction checkpoint"}}',
            status=400,
        )
        with patch.object(self.client, "_stream_responses_once", side_effect=error):
            with self.assertRaises(APIError) as raised:
                list(self.client._stream_responses_sync(payload))
        self.assertTrue(adapter.is_checkpoint_rejection(raised.exception))
        self.assertFalse(adapter.accepts_checkpoint(state))
        self.assertTrue(adapter.is_available())

    def test_unrelated_bad_request_is_not_misclassified_as_checkpoint_rejection(self) -> None:
        adapter = CodexCompactionAdapter(self.client)
        payload = self.client._response_payload(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "provider_state": {
                        "provider": "codex",
                        "items": [
                            {"type": "compaction", "encrypted_content": "valid"}
                        ],
                    },
                }
            ],
            None,
            None,
            None,
        )
        error = APIError(
            "POST",
            "/responses",
            '{"error":{"message":"invalid tool choice","param":"tool_choice"}}',
            status=400,
        )
        with patch.object(self.client, "_stream_responses_once", side_effect=error):
            with self.assertRaises(APIError) as raised:
                list(self.client._stream_responses_sync(payload))
        self.assertIs(raised.exception, error)
        self.assertFalse(adapter.is_checkpoint_rejection(raised.exception))
        self.assertTrue(adapter.is_available())

    def test_missing_tool_call_ids_are_deterministic_for_cache_stability(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"value":1}'},
                    }
                ],
            }
        ]
        first = self.client._response_payload(messages, None, None, None)
        second = self.client._response_payload(messages, None, None, None)
        first_id = first["input"][0]["call_id"]
        self.assertEqual(first, second)
        self.assertTrue(first_id.startswith("call_miki_"))

    def test_private_codex_wire_ignores_public_output_limit_field(self) -> None:
        baseline = self.client._response_payload(
            [{"role": "user", "content": "hello"}],
            None,
            None,
            None,
        )
        capped = self.client._response_payload(
            [{"role": "user", "content": "hello"}],
            None,
            None,
            None,
            max_output_tokens=50,
        )
        self.assertEqual(capped, baseline)
        self.assertNotIn("max_output_tokens", capped)

    def test_codex_stateless_compaction_can_disable_internal_stream_retries(self) -> None:
        captured: dict[str, Any] = {}

        def stream(payload, control=None, max_retries=None):
            del payload, control
            captured["max_retries"] = max_retries
            yield {"choices": [{"index": 0, "delta": {"content": "summary"}}]}

        async def collect() -> str:
            parts: list[str] = []
            async for chunk in self.client.stream_chat_stateless(
                [{"role": "user", "content": "compact"}],
                max_retries=0,
            ):
                parts.append(str(chunk["choices"][0]["delta"].get("content") or ""))
            return "".join(parts)

        with patch.object(self.client, "_stream_responses_sync", stream):
            self.assertEqual(asyncio.run(collect()), "summary")
        self.assertEqual(captured["max_retries"], 0)

    def test_native_compaction_retry_cap_reuses_the_identical_payload(self) -> None:
        payload = {
            "model": "gpt-codex-test",
            "input": [
                {"type": "message", "role": "user", "content": []},
                {"type": "compaction_trigger"},
            ],
            "prompt_cache_key": "stable-thread",
        }
        attempts: list[dict[str, Any]] = []

        def stream_once(candidate, _control=None):
            attempts.append(candidate)
            if len(attempts) < 3:
                raise APIError("POST", "/responses", "temporary", status=500)
            yield {"choices": [{"index": 0, "delta": {}}]}

        self.client.retries = 5
        with patch.object(
            self.client,
            "_stream_responses_once",
            side_effect=stream_once,
        ), patch.object(self.client, "_retry_delay"):
            chunks = list(
                self.client._stream_responses_sync(payload, max_retries=2)
            )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(attempts), 3)
        self.assertTrue(all(candidate is payload for candidate in attempts))
        self.assertEqual(attempts[0]["prompt_cache_key"], "stable-thread")

    def test_responses_lite_uses_its_header_and_embedded_developer_items(self) -> None:
        variants = self.client.list_models()
        for variant in variants:
            variant["use_responses_lite"] = True
        self.client._models_cache = variants
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look something up.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        messages = [
            {"role": "system", "content": "System instructions."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA==", "detail": "high"},
                    },
                ],
            },
        ]

        async def collect() -> None:
            async for _chunk in self.client.stream_chat(messages, tools=tools):
                pass

        asyncio.run(collect())
        response_request = self._request("POST", "/codex/responses")
        payload = response_request["payload"]
        self.assertEqual(
            response_request["headers"]["x-openai-internal-codex-responses-lite"],
            "true",
        )
        self.assertNotIn("instructions", payload)
        self.assertNotIn("tools", payload)
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertEqual(payload["input"][0]["type"], "additional_tools")
        self.assertEqual(payload["input"][0]["role"], "developer")
        self.assertEqual(payload["input"][0]["tools"][0]["name"], "lookup")
        self.assertEqual(payload["input"][1]["role"], "developer")
        self.assertEqual(payload["input"][1]["content"][0]["text"], "System instructions.")
        self.assertEqual(
            payload["reasoning"],
            {"effort": "high", "summary": "auto", "context": "all_turns"},
        )
        image_items = [
            content
            for item in payload["input"]
            if isinstance(item, dict) and isinstance(item.get("content"), list)
            for content in item["content"]
            if isinstance(content, dict) and content.get("type") == "input_image"
        ]
        self.assertEqual(len(image_items), 1)
        self.assertNotIn("detail", image_items[0])

    def test_raw_model_slug_resolves_default_effort_and_lite_capabilities(self) -> None:
        variants = self.client.list_models()
        for variant in variants:
            variant["use_responses_lite"] = True
        self.client._models_cache = variants
        self.client.model = "gpt-codex-test"
        payload = self.client._response_payload(
            [{"role": "user", "content": "hello"}],
            None,
            None,
            None,
        )
        self.assertEqual(payload["reasoning"]["effort"], "high")
        self.assertEqual(payload["reasoning"]["context"], "all_turns")
        self.assertEqual(payload["input"][0]["type"], "additional_tools")
        self.assertNotIn("instructions", payload)

    def test_model_without_reasoning_summaries_omits_reasoning_contract(self) -> None:
        variant = self.client.list_models()[0]
        variant["supports_reasoning_summaries"] = False
        self.client._models_cache = [variant]
        self.client.model = variant["id"]
        payload = self.client._response_payload(
            [{"role": "user", "content": "hello"}],
            None,
            None,
            None,
        )
        self.assertNotIn("reasoning", payload)
        self.assertEqual(payload["include"], [])

    def test_ultra_maps_to_max_and_only_delegates_when_spawn_tool_exists(self) -> None:
        ultra_id = encode_model_variant("gpt-codex-test", "ultra")
        self.client._models_cache = [
            {
                "id": ultra_id,
                "model": "gpt-codex-test",
                "reasoning_effort": "ultra",
                "supports_reasoning_summaries": True,
                "supports_parallel_tool_calls": True,
                "use_responses_lite": False,
                "multi_agent_version": "v1",
            }
        ]
        self.client.model = ultra_id
        without_collaboration = self.client._response_payload(
            [{"role": "user", "content": "Delegate when useful."}],
            None,
            None,
            None,
        )
        self.assertEqual(without_collaboration["reasoning"]["effort"], "max")

        def developer_text(payload: dict[str, Any]) -> str:
            return "\n".join(
                str(content.get("text") or "")
                for item in payload["input"]
                if isinstance(item, dict) and item.get("role") == "developer"
                for content in item.get("content") or []
                if isinstance(content, dict)
            )

        v1_text = developer_text(without_collaboration)
        self.assertNotIn("<multi_agent_mode>", v1_text)

        self.client._models_cache[0]["multi_agent_version"] = "v2"
        without_collaboration = self.client._response_payload(
            [{"role": "user", "content": "Delegate when useful."}],
            None,
            None,
            None,
        )
        inactive_text = developer_text(without_collaboration)
        self.assertIn("Do not spawn sub-agents", inactive_text)
        self.assertNotIn("Proactive multi-agent delegation is active.", inactive_text)

        with_collaboration = self.client._response_payload(
            [{"role": "user", "content": "Delegate when useful."}],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "spawn_agent",
                        "description": "Spawn a collaborating agent.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            None,
            None,
        )
        proactive_text = developer_text(with_collaboration)
        self.assertIn("<multi_agent_mode>", proactive_text)
        self.assertIn("Proactive multi-agent delegation is active.", proactive_text)
        self.assertNotIn("Do not spawn sub-agents", proactive_text)

        expanded = codex_module._expand_models(
            {
                "models": [
                    {
                        "slug": "gpt-ultra-test",
                        "visibility": "list",
                        "default_reasoning_level": "ultra",
                        "supported_reasoning_levels": [{"effort": "ultra"}],
                        "multi_agent_version": "v2",
                    }
                ]
            }
        )
        warning = expanded[0]["capability_warning"]
        self.assertIn("base Miki does not provide one", warning)
        self.assertIn(warning, expanded[0]["description"])

    def test_unauthorized_requests_refresh_once_even_when_retries_are_zero(self) -> None:
        refreshed_auth = codex_module._read_auth_file(self.auth_path)
        with patch(
            "miki.codex._request_json_url",
            side_effect=[APIError("GET", "/models", "expired", status=401), {"ok": True}],
        ) as request, patch(
            "miki.codex.refresh_tokens",
            return_value=refreshed_auth,
        ) as refresh:
            result = self.client._authenticated_json("GET", f"{self.root_url}/models")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(request.call_count, 2)
        refresh.assert_called_once_with(self.auth_path, force=True)

    def test_unauthorized_stream_refreshes_once_even_when_retries_are_zero(self) -> None:
        refreshed_auth = codex_module._read_auth_file(self.auth_path)
        chunk = {"choices": [{"index": 0, "delta": {"content": "ok"}}]}
        with patch.object(
            self.client,
            "_stream_responses_once",
            side_effect=[APIError("POST", "/responses", "expired", status=401), iter([chunk])],
        ) as request, patch(
            "miki.codex.refresh_tokens",
            return_value=refreshed_auth,
        ) as refresh:
            result = list(self.client._stream_responses_sync({"input": []}))
        self.assertEqual(result, [chunk])
        self.assertEqual(request.call_count, 2)
        refresh.assert_called_once_with(self.auth_path, force=True)

    def test_closing_async_stream_stops_its_blocking_worker(self) -> None:
        worker_stopped = threading.Event()

        def stream_once(
            _payload: dict[str, Any],
            control: Any = None,
        ) -> Any:
            yield {"choices": [{"index": 0, "delta": {"content": "first"}}]}
            while control is not None and not control.cancelled:
                time.sleep(0.01)
            worker_stopped.set()

        async def consume_one() -> dict[str, Any]:
            stream = self.client.stream_chat([{"role": "user", "content": "hello"}])
            first = await anext(stream)
            await stream.aclose()
            stopped = await asyncio.to_thread(worker_stopped.wait, 1)
            self.assertTrue(stopped)
            return first

        with patch.object(self.client, "_stream_responses_once", side_effect=stream_once):
            first = asyncio.run(consume_one())
        self.assertEqual(first["choices"][0]["delta"]["content"], "first")

    def test_usage_fetches_rate_limits_and_token_balance(self) -> None:
        result = self.client.usage()
        self.assertEqual(result["provider"], "codex")
        self.assertTrue(result["supported"])
        self.assertEqual(result["rate_limits"]["rate_limit"]["primary_window"]["used_percent"], 37)
        self.assertEqual(result["token_usage"]["tokens"]["balance"], 1234)

        usage_request = self._request("GET", "/wham/usage")
        profile_request = self._request("GET", "/wham/profiles/me")
        for request in (usage_request, profile_request):
            self.assertEqual(request["headers"]["chatgpt-account-id"], "acct_test_123")
            self.assertEqual(request["headers"]["x-openai-fedramp"], "true")

    def test_usage_keeps_rate_limits_when_optional_profile_request_fails(self) -> None:
        def request(_method: str, url: str) -> dict[str, Any]:
            if url.endswith("/wham/usage"):
                return {"rate_limit": {"primary_window": {"used_percent": 8}}}
            raise APIError("GET", "/wham/profiles/me", "private-secret", status=403)

        with patch.object(self.client, "_authenticated_json", side_effect=request):
            result = self.client.usage()
        self.assertEqual(result["rate_limits"]["rate_limit"]["primary_window"]["used_percent"], 8)
        self.assertIsNone(result["token_usage"])
        self.assertEqual(result["token_usage_error"], "Token usage request failed with HTTP 403.")
        self.assertNotIn("private-secret", json.dumps(result))

    def test_logout_deletes_auth_even_when_best_effort_revoke_fails(self) -> None:
        with patch.dict(os.environ, {"MIKI_CODEX_REVOKE_URL": f"{self.root_url}/oauth/revoke"}):
            result = logout(self.auth_path)
        self.assertTrue(result["revocation_attempted"])
        self.assertFalse(result["revoked"])
        self.assertTrue(result["removed"])
        self.assertFalse(self.auth_path.exists())
        self.assertNotIn("refresh-test-token", json.dumps(result))

    def test_logout_waits_for_inflight_refresh_and_auth_stays_deleted(self) -> None:
        refresh_started = threading.Event()
        release_refresh = threading.Event()
        refresh_result: list[dict[str, Any]] = []
        logout_result: list[dict[str, Any]] = []

        def request(_method: str, url: str, **_kwargs: Any) -> dict[str, str]:
            if url.endswith("/oauth/token"):
                refresh_started.set()
                self.assertTrue(release_refresh.wait(timeout=2))
                return {
                    "id_token": "refreshed-id-token",
                    "access_token": "refreshed-access-token",
                    "refresh_token": "refreshed-refresh-token",
                }
            if url.endswith("/oauth/revoke"):
                return {}
            raise AssertionError(url)

        with patch.dict(
            os.environ,
            {
                "MIKI_CODEX_TOKEN_URL": "https://auth.example/oauth/token",
                "MIKI_CODEX_REVOKE_URL": "https://auth.example/oauth/revoke",
            },
        ), patch("miki.codex._request_json_url", side_effect=request):
            refresh_worker = threading.Thread(
                target=lambda: refresh_result.append(refresh_tokens(self.auth_path, force=True)),
                daemon=True,
            )
            refresh_worker.start()
            self.assertTrue(refresh_started.wait(timeout=2))
            logout_worker = threading.Thread(
                target=lambda: logout_result.append(logout(self.auth_path)),
                daemon=True,
            )
            logout_worker.start()
            time.sleep(0.05)
            self.assertTrue(logout_worker.is_alive())
            release_refresh.set()
            refresh_worker.join(timeout=2)
            logout_worker.join(timeout=2)

        self.assertFalse(refresh_worker.is_alive())
        self.assertFalse(logout_worker.is_alive())
        self.assertEqual(len(refresh_result), 1)
        self.assertEqual(len(logout_result), 1)
        self.assertTrue(logout_result[0]["removed"])
        self.assertFalse(self.auth_path.exists())

    def test_unpolled_login_expires_and_releases_callback_port(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        with patch.dict(os.environ, {"MIKI_CODEX_OAUTH_PORT": str(port)}), patch(
            "miki.codex.LOGIN_TIMEOUT_SECONDS",
            0.05,
        ):
            first = start_login(self.auth_path)
            time.sleep(0.35)
            self.assertEqual(login_status(first["login_id"])["status"], "expired")
            second = start_login(self.auth_path)
            self.assertEqual(second["status"], "pending")
            self.assertEqual(cancel_login(second["login_id"])["status"], "cancelled")

    def test_cancelled_login_cannot_write_tokens_after_exchange_finishes(self) -> None:
        race_auth_path = Path(self.temporary.name) / "race-auth.json"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        exchange_started = threading.Event()
        release_exchange = threading.Event()

        def token_exchange(*_args: Any, **_kwargs: Any) -> dict[str, str]:
            exchange_started.set()
            self.assertTrue(release_exchange.wait(timeout=2))
            return {
                "id_token": "new-id-token",
                "access_token": "new-access-token",
                "refresh_token": "new-refresh-token",
            }

        with patch.dict(os.environ, {"MIKI_CODEX_OAUTH_PORT": str(port)}), patch(
            "miki.codex._request_json_url",
            side_effect=token_exchange,
        ):
            login = start_login(race_auth_path)
            flow = codex_module._LOGIN_FLOWS[login["login_id"]]
            outcome: list[bool] = []
            worker = threading.Thread(
                target=lambda: outcome.append(codex_module._exchange_authorization_code(flow, "code")),
                daemon=True,
            )
            worker.start()
            self.assertTrue(exchange_started.wait(timeout=2))
            self.assertEqual(cancel_login(login["login_id"])["status"], "cancelled")
            release_exchange.set()
            worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(outcome, [False])
        self.assertFalse(race_auth_path.exists())
        self.assertEqual(login_status(login["login_id"])["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
