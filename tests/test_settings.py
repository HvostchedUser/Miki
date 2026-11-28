import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from miki import JsonlSession, OpenAIClient, create_agent
from miki.settings import (
    DEFAULTS,
    public_settings,
    read_settings,
    resolve_settings,
    write_settings,
)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "work" / "nested"
        self.cwd.mkdir(parents=True)
        self.user = self.root / "config" / "miki" / "config.toml"
        self.parent = self.cwd.parent / ".miki/config.toml"
        self.project = self.cwd / ".miki/config.toml"
        self.session = self.cwd / ".miki/sessions/chat.jsonl"
        self.sidecar = self.session.with_suffix(".toml")
        env = patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.root / "config")}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def resolve(self, **overrides):
        return resolve_settings({"session": str(self.session), **overrides}, cwd=self.cwd)

    def test_precedence_and_nested_project_settings(self):
        for path, model in (
            (self.user, "user"),
            (self.parent, "parent"),
            (self.project, "project"),
            (self.sidecar, "session"),
        ):
            write_settings(path, {"model": model})
        self.assertEqual(self.resolve().values["model"], "session")
        with patch.dict(os.environ, {"MIKI_MODEL": "environment"}):
            self.assertEqual(self.resolve().values["model"], "environment")
            self.assertEqual(self.resolve(model="explicit").values["model"], "explicit")
        self.assertEqual(len(self.resolve().sources), 4)
        self.sidecar.unlink()
        self.assertEqual(self.resolve().values["model"], "project")
        self.project.unlink()
        self.assertEqual(self.resolve().values["model"], "parent")
        self.parent.unlink()
        self.assertEqual(self.resolve().values["model"], "user")

    def test_preset_is_expanded_at_its_layer_and_explicit_values_win(self):
        preset = self.user.parent / "presets/quick.toml"
        write_settings(
            preset, {"model": "preset-model", "keep_last": 3, "extra_body": {"temperature": 0.2}}
        )
        write_settings(self.user, {"preset": "quick", "model": "user-model"})
        write_settings(self.project, {"model": "project-model"})
        self.assertEqual(self.resolve().values["model"], "project-model")
        self.assertEqual(self.resolve(preset="quick").values["model"], "preset-model")
        self.assertEqual(self.resolve(preset="quick", model="explicit").values["model"], "explicit")
        self.assertEqual(self.resolve().values["keep_last"], 3)

    def test_provider_change_discards_credentials_model_and_request_options(self):
        write_settings(
            self.user,
            {
                "api": "openai",
                "model": "local",
                "api_key": "secret",
                "base_url": "https://local.example/v1",
                "extra_body": {"temperature": 0.5},
            },
        )
        write_settings(self.project, {"api": "codex"})
        values = self.resolve().values
        for key in ("model", "api_key", "base_url", "extra_body"):
            self.assertEqual(values[key], DEFAULTS[key])
        with patch.dict(os.environ, {"OPENAI_MODEL": "unrelated", "OPENAI_API_KEY": "unrelated"}):
            self.assertEqual(self.resolve().values["model"], "")
            self.assertEqual(self.resolve().values["api_key"], "")

    def test_paths_are_relative_to_the_file_that_declares_them(self):
        write_settings(
            self.project, {"extensions": ["./plugins/local.py"], "api_key_file": "./key.txt"}
        )
        values = self.resolve().values
        self.assertEqual(values["extensions"], [str(self.project.parent / "plugins/local.py")])
        self.assertEqual(values["api_key_file"], str(self.project.parent / "key.txt"))

    def test_explicit_empty_extensions_override_persisted_extensions(self):
        ext = self.root / "extra.py"
        ext.write_text('def setup(agent):\n    agent.tool("extra", lambda: "ok")\n')
        session = JsonlSession.load(self.session)
        session.append({"type": "extension", "action": "enable", "path": str(ext)})
        inherited = create_agent(
            config=False, cwd=self.cwd, session=self.session, context_window=1000
        )
        explicit = create_agent(
            config=False, cwd=self.cwd, session=self.session, context_window=1000, extensions=[]
        )
        self.assertIn("extra", inherited.tools)
        self.assertEqual(set(explicit.tools), {"sh"})

    def test_session_extension_changes_preserve_and_can_disable_inherited_extensions(self):
        original = self.root / "original.py"
        original.write_text('def setup(agent):\n    agent.tool("original", lambda: "ok")\n')
        added = self.root / "added.py"
        added.write_text('def setup(agent):\n    agent.tool("added", lambda: "ok")\n')
        write_settings(self.project, {"extensions": [str(original)]})

        def agent():
            return create_agent(cwd=self.cwd, session=self.session, context_window=1000)

        first = agent()
        first.enable_extension(added)
        resumed = agent()
        self.assertIn("original", resumed.tools)
        self.assertIn("added", resumed.tools)
        asyncio.run(resumed.disable_extension(original))
        reopened = agent()
        self.assertNotIn("original", reopened.tools)
        self.assertIn("added", reopened.tools)

    def test_extension_can_register_provider_before_client_is_created(self):
        ext = self.root / "provider.py"
        ext.write_text(
            "from miki import ModelClient, Provider, register_provider\n"
            "class Client(ModelClient):\n"
            "    def __init__(self, **options): self.options = options\n"
            "def register():\n"
            '    register_provider(Provider("settings-test", "Settings test", Client), replace=True)\n'
        )
        agent = create_agent(
            config=False,
            cwd=self.cwd,
            session=self.session,
            context_window=1000,
            api="settings-test",
            extensions=[str(ext)],
            model="chosen",
        )
        self.assertEqual(agent.client.options["model"], "chosen")

    def test_base_package_does_not_import_or_register_optional_providers(self):
        source = 'import miki, sys; from miki.providers import provider_ids; print(provider_ids()); print(any(name.startswith("Extensions.") for name in sys.modules))'
        result = subprocess.run(
            [sys.executable, "-c", source], text=True, capture_output=True, check=True
        )
        self.assertEqual(result.stdout.splitlines(), ["('openai',)", "False"])

    def test_clients_do_not_resolve_environment_a_second_time(self):
        with patch.dict(
            os.environ, {"MIKI_MODEL": "environment", "OPENAI_API_KEY": "environment-secret"}
        ):
            client = OpenAIClient(model="", api_key="")
            self.assertEqual(client.model, "")
            self.assertEqual(client.api_key, "")
            agent = create_agent(
                config=False, cwd=self.cwd, session=self.session, context_window=1000
            )
            self.assertEqual(agent.model, "environment")
            self.assertEqual(agent.client.api_key, "environment-secret")

    def test_unconfigured_endpoint_uses_the_selected_provider_default(self):
        from miki.client import DEFAULT_BASE_URL

        for api, url in (("openai", DEFAULT_BASE_URL),):
            agent = create_agent(
                config=False, cwd=self.cwd, session=self.session, api=api, context_window=1000
            )
            self.assertEqual(agent.client.base_url, url)

    def test_explicit_provider_uses_its_environment_after_switching_user_default(self):
        write_settings(self.user, {"api": "codex", "model": "subscription-model"})
        with patch.dict(os.environ, {"OPENAI_MODEL": "local-model", "OPENAI_API_KEY": "local-key"}):
            values = self.resolve(api="openai").values
        self.assertEqual(values["model"], "local-model")
        self.assertEqual(values["api_key"], "local-key")

    def test_environment_preset_can_select_the_session_but_not_override_explicit_provider(self):
        preset = self.user.parent / "presets/subscription.toml"
        write_settings(
            preset, {"api": "codex", "model": "subscription-model", "session": "selected"}
        )
        with patch.dict(os.environ, {"MIKI_PRESET": "subscription", "OPENAI_MODEL": "local-model"}):
            resolved = resolve_settings({"api": "openai"}, cwd=self.cwd)
        self.assertEqual(resolved.session.path.name, "selected.jsonl")
        self.assertEqual(resolved.values["model"], "local-model")

    def test_private_key_file_and_explicit_key_priority(self):
        key_file = self.root / "key.txt"
        key_file.write_text("file-key\n")
        self.assertEqual(OpenAIClient(api_key_file=str(key_file)).api_key, "file-key")
        self.assertEqual(
            OpenAIClient(api_key="explicit", api_key_file=str(key_file)).api_key, "explicit"
        )

    def test_no_config_ignores_all_files_and_keeps_explicit_preset(self):
        write_settings(self.user, {"model": "user"})
        write_settings(self.project, {"model": "project"})
        write_settings(self.sidecar, {"model": "session"})
        result = resolve_settings(
            {"session": str(self.session), "model": "explicit"}, cwd=self.cwd, config=False
        )
        self.assertEqual(result.values["model"], "explicit")
        self.assertEqual(result.sources, [])

    def test_bad_settings_and_preset_cycles_fail_before_startup(self):
        write_settings(self.project, {"unexpected": True})
        with self.assertRaisesRegex(ValueError, "Unknown Miki settings"):
            self.resolve()
        self.project.unlink()
        preset = self.user.parent / "presets/loop.toml"
        write_settings(preset, {"preset": "loop"})
        with self.assertRaisesRegex(ValueError, "Preset cycle"):
            self.resolve(preset="loop")
        with self.assertRaises(ValueError):
            self.resolve(keep_last=0)

    def test_settings_roundtrip_and_secret_redaction(self):
        values = {
            "model": 'quoted "value"',
            "extensions": ["interactive"],
            "extra_body": {"max_tokens": 42},
            "provider_options": {"auth_file": str(self.root / "auth.json")},
            "api_key": "secret",
        }
        write_settings(self.user, values)
        self.assertEqual(read_settings(self.user), values)
        self.assertEqual(self.user.stat().st_mode & 0o777, 0o600)
        visible = public_settings(values)
        self.assertNotIn("secret", json.dumps(visible))
        self.assertEqual(visible["extra_body"]["max_tokens"], 42)
