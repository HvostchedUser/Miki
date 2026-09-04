from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import webbrowser

from .core import Agent
from .providers import get_provider, provider_ids
from .terminal import TerminalReporter, use_color


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="miki", description="A tiny one-shot coding-agent harness.")
    parser.add_argument("prompt", nargs="*", help="Prompt text. Reads stdin when omitted.")
    parser.add_argument("--session", default=None, help="Session name or .jsonl path.")
    parser.add_argument("--preset", "--model-preset", dest="model_preset", default=None, help="Model preset name or .json/.toml path.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    parser.add_argument("--api", choices=provider_ids(), default=None, help="Client API type. Defaults to the model preset.")
    parser.add_argument("--api-key", default=None, help="API key. Defaults to MIKI_API_KEY or OPENAI_API_KEY.")
    parser.add_argument("--model", default=None, help="Raw model id override.")
    parser.add_argument("--image", action="append", default=[], help="Local image path to include.")
    parser.add_argument("--extension", "-e", action="append", default=[], help="Python extension file.")
    parser.add_argument("--show-hooks", action="store_true", help="Print a short line whenever an extension hook runs.")
    parser.add_argument("--compact", action="store_true", help="Force compaction and exit.")
    return parser


def build_auth_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="miki auth", description="Manage model-provider authentication.")
    parser.add_argument("action", choices=("login", "status", "logout"))
    parser.add_argument("provider", nargs="?", choices=provider_ids(), default="codex")
    return parser


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def auth_main(argv: list[str]) -> int:
    args = build_auth_parser().parse_args(argv)
    provider = get_provider(args.provider)
    if args.action == "status":
        result = provider.account_status()
        _print_json(result)
        return 0 if result.get("supported", True) else 2
    if args.action == "logout":
        result = provider.logout()
        _print_json(result)
        return 0 if result.get("supported", True) else 2

    started = provider.start_login()
    if started.get("status") == "unsupported" or not started.get("auth_url"):
        _print_json(started)
        return 2
    login_id = str(started.get("login_id") or "")
    auth_url = str(started["auth_url"])
    print(f"Open this URL to sign in:\n{auth_url}")
    webbrowser.open(auth_url)
    try:
        while True:
            result = provider.login_status(login_id)
            status = result.get("status")
            if status != "pending":
                _print_json(result)
                return 0 if status == "complete" else 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        _print_json(provider.cancel_login(login_id))
        return 130


async def async_main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    agent = Agent(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        api=args.api,
        model_preset=args.model_preset,
        session=args.session,
        extensions=args.extension,
    )

    reporter = TerminalReporter(color=use_color())
    observer = reporter.observer(show_hooks=args.show_hooks)

    if args.compact:
        compacted = await agent.maybe_compact("manual", force=True, observer=observer)
        if not compacted:
            print("Nothing to compact.")
        else:
            print(agent.session.latest_summary())
        reporter.finish()
        return 0

    prompt = " ".join(args.prompt).strip()
    if not prompt:
        prompt = sys.stdin.read().strip()
    if not prompt:
        print("No prompt provided.", file=sys.stderr)
        return 2

    final_text = await agent.run(prompt, images=args.image, observer=observer)
    reporter.final_answer(final_text)
    reporter.finish()
    return 0


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if effective_argv and effective_argv[0] == "auth":
            return auth_main(effective_argv[1:])
        return asyncio.run(async_main(effective_argv))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
