from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from miki import (
    JsonlSession,
    ModelClient,
    OpenAIClient,
    Provider,
    create_agent,
    register_provider,
    unregister_provider,
)
from miki.cli import main as cli_main


class ProviderTests(unittest.TestCase):
    def test_provider_login_contract_requires_status_and_account_handlers(self) -> None:
        class SampleClient(ModelClient):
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

    def test_compaction_adapter_factory_binds_after_client_session_configuration(self) -> None:
        events: list[str] = []

        class SampleClient(ModelClient):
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
                agent = create_agent(
                    config=False,
                    api=provider.id,
                    session=Path(temporary) / "session.jsonl",
                )
        finally:
            unregister_provider(provider.id)

        self.assertEqual(events, ["configured", "adapter"])
        self.assertIs(agent.compaction_adapter.client, agent.client)

    def test_registered_provider_capabilities_control_agent_configuration(self) -> None:
        captured: dict[str, Any] = {}

        class AccountClient(ModelClient):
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
            with (
                tempfile.TemporaryDirectory() as temporary,
                patch.dict(
                    os.environ,
                    {
                        "MIKI_BASE_URL": "https://stale-generic.example/v1",
                        "MIKI_API_KEY": "stale-generic-secret",
                        "MIKI_MODEL": "",
                        "MIKI_ACCOUNT_CATALOG_MODEL": "",
                    },
                ),
            ):
                agent = create_agent(
                    config=False,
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
        client = OpenAIClient(base_url="http://unused.test/v1", model="fake", retries=0)
        captured: dict[str, Any] = {}

        def request(payload, control=None):
            captured.update(payload)
            yield {"choices": [{"delta": {"content": "ok"}}]}

        client._stream_chat_once = request  # type: ignore[method-assign]
        result = asyncio.run(
            client.complete_text(
                [
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "content": "prior",
                        "provider_state": {
                            "provider": "codex",
                            "items": [{"encrypted_content": "secret"}],
                        },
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

        class StateClient(ModelClient):
            def configure_session(self, _path: str) -> None:
                return

            async def stream_chat(self, _messages: Any, tools: Any = None, model: Any = None):
                del tools, model
                yield {"choices": [{"delta": {"content": "answer"}}]}
                yield {"choices": [{"delta": {}}], "provider_state": state}

        with tempfile.TemporaryDirectory() as temporary:
            session_path = Path(temporary) / "session.jsonl"
            agent = create_agent(
                config=False, client=StateClient(), session=session_path, context_window=4096
            )
            self.assertEqual(asyncio.run(agent.run("question")), "answer")
            assistant = [
                entry for entry in agent.session.entries() if entry.get("type") == "assistant"
            ][-1]
            self.assertEqual(assistant["provider_state"], state)

            reloaded = JsonlSession.load(session_path)
            rebuilt = create_agent(
                config=False, client=StateClient(), session=reloaded, context_window=4096
            ).build_context()
            assistant_message = [
                message for message in rebuilt if message.get("role") == "assistant"
            ][-1]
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
