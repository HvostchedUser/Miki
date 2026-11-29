# Miki

A small Python coding-agent harness with no third-party runtime dependencies.
The package contains the agent loop, an OpenAI-compatible client, JSONL sessions,
context compaction, tools, hooks, configuration, and a streaming CLI.

This repository contains only the core, its tests, and a server smoke-test script.
Optional providers, the interactive console, GUI, and research material live in
the separate [miki-ext project](../miki-ext/README.md).

## Install and run

This directory is a standalone Python project. Python 3.11 or newer is required.

```bash
python -m venv .env
source .env/bin/activate
python -m pip install -e .
miki --base-url http://127.0.0.1:1234/v1 --model your-model "inspect this project"
```

The CLI streams reasoning, answers, tool names, argument previews, tool output,
and compaction progress. Argument previews appear before the full JSON arrives;
tools execute after the complete call is received and validated. The CLI also
accepts a prompt through stdin. The default endpoint is
`http://127.0.0.1:18100/v1`. Without a configured model, Miki selects the server's
default model or the first model in its catalog.

The bundled `view-image` extension is enabled by default. It gives the model
`view_image(path)` to open a local PNG, JPEG, WebP, or GIF. Use a vision-capable
model. To attach an image directly, pass `--image path` with your prompt.

The built-in `sh` tool runs with the permissions of the Miki process. Miki does
not provide a sandbox or an approval layer.

## Settings and presets

The CLI and `create_agent()` use the same hierarchy. Later sources override earlier ones:

1. Built-in defaults.
2. `$XDG_CONFIG_HOME/miki/config.toml`, normally `~/.config/miki/config.toml`.
3. `.miki/config.toml` in ancestor directories, ending at the launch directory.
4. The selected session's TOML file, for example `.miki/sessions/work.toml`.
5. Environment variables.
6. Explicit CLI options or `Agent` arguments.

```toml
# ~/.config/miki/config.toml
api = "openai"
base_url = "http://127.0.0.1:1234/v1"
model = "your-model"
keep_last = 12
```

A preset is another file with the same settings. Save one under
`~/.config/miki/presets/local.toml` or `.miki/presets/local.toml`, then select it
with `preset = "local"` or `--preset local`. Values in the containing file
override its preset. Names resolve in the nearest directory's presets, ancestor
presets, user presets, and installed extensions' `presets/` directories, in that
order. Explicit paths and JSON presets also work.
The core includes no provider-specific presets.

```bash
miki config                         # Effective settings and sources; secrets hidden
miki --session work "continue"
miki --preset local --model another-model "continue"
miki --set keep_last=6 "continue"
miki --set 'extra_body.temperature=0.2' "continue"
miki --config /path/to/config.toml "continue"
miki --no-config --api openai --model your-model "continue"
```

Tables merge by key; an empty table clears the inherited table. Lists replace
inherited lists. Changing `api` resets provider-specific settings before applying
the new layer. Paths in files are relative to the declaring file; command-line
paths are relative to the launch directory. Named sessions live under that
directory's `.miki/sessions/`. A session settings file cannot select another
session.

`--config` or `MIKI_CONFIG_FILE` replaces the user file. `--no-config` skips user,
directory, and session configuration files; environment and explicit presets
still apply. `--set KEY=TOML_VALUE` overrides the corresponding dedicated CLI
option in the same invocation.

Environment equivalents use `MIKI_`, such as `MIKI_MODEL`, `MIKI_API`,
`MIKI_BASE_URL`, `MIKI_SESSION`, and `MIKI_PRESET`. Lists and `MIKI_EXTRA_BODY`
use JSON. The OpenAI-compatible provider also accepts `OPENAI_BASE_URL`,
`OPENAI_MODEL`, `OPENAI_API_KEY`, `OPENAI_CA_FILE`, and `OPENAI_CONTEXT_WINDOW`.

Common settings also include `api_key_file`, `ca_file`, `system_prompt`,
`context_window`, `compact_threshold`, `compaction_model`, `reasoning_history`,
`reasoning_field`, `timeout`, `retries`, `retry_delay`, `images`, `show_hooks`,
`compact`, `max_tool_rounds`, and `overflow_retries`. The complete defaults are
in [miki/settings.py](miki/settings.py).

`max_tool_rounds` limits model rounds within one run. A queued follow-up or a
retry after context overflow also uses a round, even when no tool runs.

## Extension interface

The core includes a loader, without optional provider or console implementations.
Use `--extension NAME_OR_PATH` or `extensions = ["my-tools"]`; repeat the CLI
option for several extensions. An explicit list replaces the inherited list.
`--no-extensions` selects an empty list. Include `view-image` in an explicit
list to keep the bundled image tool.

Named extensions resolve in `.miki/extensions/` up the directory hierarchy,
user `miki/extensions/`, and the separately installed `Extensions` package.
Names ignore case, hyphens, and underscores. A file or directory with `main.py`
can also be loaded by path.

```python
# ~/.config/miki/extensions/hello.py
EXTENSION_ID = "hello"

def setup(ext):
    def hello(name: str) -> str:
        return f"Hello, {name}!"
    ext.tool("hello", hello)
```

`setup(ext)` registers tools, hooks, prompt blocks, compactors, or a CLI runner
in an owned scope. Replacements are reversible, components can be inspected and
disabled individually, and unloading an extension removes its contributions.
An optional `register()` registers
providers before client construction. Selecting a provider loads a same-named
extension. Provider-specific constructor settings go under `provider_options`.
Extensions run as Python code inside Miki. Their implementations, tests, and
presets belong outside this project.

See [the extension API and migration guide](docs/extensions.md) for providers,
events, nested tools, cleanup, durable records, and isolated tool sets. Existing
`miki-ext` extensions need migration to this API.

## Library

```python
import asyncio
from miki import create_agent

async def main():
    agent = create_agent(session="work", keep_last=12)
    try:
        print(await agent.run("summarize the repository"))
    finally:
        await agent.aclose()

asyncio.run(main())
```

`create_agent()` assembles a working agent using the CLI's settings. Pass
`config=False` to skip config files. For explicit embedding, use
`Agent(client, session, options=..., cwd=...)`; it does not read configuration
files or install tools. Automatic compaction starts at 90% of the context window.
The portable fallback retains up to 64k tokens of raw context and requests a
summary of at most 2k tokens. Extensions can supply other compactors.

Pass `events=callback` to `run()` to receive `Event` objects. Events contain
independent snapshots with run, session, and tool-call identifiers. Hooks change
execution; event callbacks observe it. Ordinary and nested tools share one
execution path and return `ToolResult` with text, error state, and metadata.

## Tests

```bash
python -m unittest discover -s tests -q
```

These tests require only the core and Python's standard library. The optional
`scripts/smoke_openai_server.py` checks a real OpenAI-compatible server.

Apache-2.0. See [LICENSE](LICENSE).
