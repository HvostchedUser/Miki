# Miki

Miki is a small Python harness for running coding agents against OpenAI-compatible
model servers. It provides a streaming client, JSONL sessions, automatic context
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

## Run

```bash
miki --session work "inspect this project and run the tests"
```

Useful options:

```text
--preset NAME_OR_PATH
--base-url URL
--api openai|starlight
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

## Tests

```bash
python -m unittest discover -s tests -q
```

An optional real-server smoke test is available at
`scripts/smoke_openai_server.py`.

## License

Apache-2.0. See [LICENSE](LICENSE).
