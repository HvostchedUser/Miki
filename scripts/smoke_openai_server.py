from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from miki import Agent


async def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test Miki against a real OpenAI-compatible server.")
    parser.add_argument("prompt", nargs="?", default="Reply with exactly: miki-ok")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp) / "smoke.jsonl"
        agent = Agent(base_url=args.base_url, api_key=args.api_key, model=args.model, session=session)

        chunks: list[str] = []

        async def on_text(text: str) -> None:
            chunks.append(text)
            print(text, end="", flush=True)

        await agent.run(args.prompt, on_text=on_text)
        print()
        print(f"session={session}")
        print(f"entries={len(agent.session.entries())}")
        print(f"streamed_chars={sum(len(chunk) for chunk in chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
