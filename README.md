# Miki

Miki is a small Python harness for running coding agents against local or hosted
model providers. It provides a streaming client, JSONL sessions, automatic context
compaction, tool calls, image input, hooks, and a one-shot CLI.

## Install

```bash
python -m venv .env
source .env/bin/activate
python -m pip install -e .
```

Python 3.11 or newer is required.

## Configure

Miki accepts CLI options or their environment-variable equivalents:

```bash
export MIKI_API=openai
export MIKI_BASE_URL=http://127.0.0.1:1234/v1
export MIKI_MODEL=your-model
export MIKI_API_KEY=your-key
```

`OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` are also supported. If no
overrides are supplied, Miki uses its bundled local Starlight/Gemma preset.

### ChatGPT subscription models (Codex)

Codex is a first-class Miki provider. It uses OpenAI's browser login and your
ChatGPT subscription instead of an API key:

```bash
miki auth login codex
miki auth status codex
miki --api codex "inspect this project and run the tests"
```

Miki reads and refreshes the standard Codex credential cache in
`$CODEX_HOME/auth.json` (normally `~/.codex/auth.json`). Set
`MIKI_CODEX_AUTH_FILE` to use a separate cache. Treat that file like a password:
never commit or share it. `miki auth logout codex` removes the selected cache, so
with the default path it also signs the Codex CLI out.

The Codex model catalog is fetched dynamically. Every model/reasoning-effort
combination is exposed as its own stable model ID. OAuth tokens remain outside
conversation JSONL. Provider-only encrypted reasoning state is retained in the
session so tool continuations survive process restarts.

Codex compaction is isolated in its provider adapter and uses the provider-native
encrypted checkpoint by default. The request keeps the ordinary model,
instructions, tools, input order, and stable thread cache key, then appends only
a `compaction_trigger`. Set
`MIKI_CODEX_NATIVE_COMPACTION=0` to use Miki's bounded text-summary fallback.
The built-in OpenAI-compatible and Starlight providers use that fallback
automatically. Automatic compaction starts at 90% of the context window;
retained raw context is capped at 64k tokens and a generated fallback summary is
capped at 2k tokens.

## Run

```bash
miki --session work "inspect this project and run the tests"
```

Useful options:

```text
--preset NAME_OR_PATH
--base-url URL
--api openai|starlight|codex
--api-key KEY
--model MODEL
--image PATH
--extension PATH
--compact
```

The prompt can also be read from standard input.

## Library

```python
import asyncio

from miki import Agent


async def main() -> None:
    agent = Agent(session=".miki/sessions/work.jsonl")
    answer = await agent.run("summarize the repository")
    print(answer)


asyncio.run(main())
```

Miki's default shell tool executes commands with the permissions of the Miki
process. It does not provide a sandbox or an approval layer.

### Extending providers

Provider integrations register through the public `Provider` registry used by
the CLI, `Agent`, and other front ends. Capability flags control whether ordinary
API-key and base-URL settings may reach the client, while `settings_fields`
declares additional non-secret constructor options:

```python
from miki import Agent, Provider, register_provider

register_provider(
    Provider(
        id="example",
        display_name="Example account",
        client_factory=ExampleClient,
        supports_api_key=False,
        supports_base_url=False,
        model_catalog_authoritative=True,
        settings_fields=("model", "region"),
    )
)

agent = Agent(api="example", provider_options={"region": "eu"})
```

Account-backed providers can also supply account, login, logout, and usage
handlers. A login integration must provide start, polling, and account-status
handlers as one coherent contract. Registered providers expose their declared
fields and capabilities through the registry.

Native compaction is an optional provider capability, not a client method that
core discovers implicitly. A provider can set `compaction_adapter_factory` to a
factory that receives its live client and returns a `ProviderCompactionAdapter`.
The adapter owns checkpoint creation, validation, replay encoding, and rejection
classification. Miki core continues to own thresholds, journal ordering, and the
portable bounded-summary fallback. OpenAI-compatible and Starlight providers do
not register this capability, so they always use the portable fallback.

The factory is called once per `Agent`, so adapters may safely bind to that
client's endpoint, credentials, session, and cache key. `compact()` returns a
`ProviderCompactionResult`; its `checkpoint` must be JSON-serializable, contain
only replay data (never access or refresh tokens), and remain opaque to core.
`accepts_checkpoint()` validates persisted state, `replay_message()` encodes it
for the provider client, and `is_checkpoint_rejection()` identifies the one case
where Miki should retry from the portable summary. Operational adapter failures
fall back to bounded text compaction automatically.

## Tests

```bash
python -m unittest discover -s tests -q
```

An optional real-server smoke test is available at
`scripts/smoke_openai_server.py`.

## License

Apache-2.0. See [LICENSE](LICENSE).
