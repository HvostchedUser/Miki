from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from miki import Event, create_agent


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke test Miki against a real OpenAI-compatible server."
    )
    parser.add_argument("prompt", nargs="?", default="Reply with exactly: miki-ok")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp) / "smoke.jsonl"
        agent = create_agent(
            config=False,
            session=session,
            **{
                name: value
                for name, value in vars(args).items()
                if name != "prompt" and value is not None
            },
        )

        chunks: list[str] = []

        async def on_event(event: Event) -> None:
            if event.kind == "text":
                text = event.data["text"]
                chunks.append(text)
                print(text, end="", flush=True)

        try:
            await agent.run(args.prompt, events=on_event)
        finally:
            await agent.aclose()
        print()
        print(f"session={session}")
        print(f"entries={len(agent.session.entries())}")
        print(f"streamed_chars={sum(len(chunk) for chunk in chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
