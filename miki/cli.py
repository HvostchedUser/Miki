from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import tomllib
import webbrowser

from .extensions import load_extension
from .factory import create_agent
from .providers import get_provider
from .settings import merge_tables, public_settings, resolve_settings
from .terminal import TerminalReporter, use_color


def _config_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--config", help="Replace the user config file.")
    group.add_argument(
        "--no-config",
        action="store_false",
        dest="config",
        help="Ignore user, project and session config files.",
    )
    parser.set_defaults(config=True)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any setting with a TOML value.",
    )
    parser.add_argument(
        "--extension",
        "-e",
        action="append",
        dest="extensions",
        help="Extension name or Python path; replaces the configured list.",
    )
    parser.add_argument("--no-extensions", action="store_const", const=[], dest="extensions")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="miki", description="A small coding agent with optional extensions."
    )
    parser.add_argument("prompt", nargs="*", help="Prompt text. Reads stdin when omitted.")
    _config_arguments(parser)
    parser.add_argument("--session", help="Session name or .jsonl path.")
    parser.add_argument("--preset", dest="preset", help="Settings preset name or .toml/.json path.")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint.")
    parser.add_argument("--api", help="Provider id; non-OpenAI providers are loaded as extensions.")
    parser.add_argument("--api-key")
    parser.add_argument("--api-key-file")
    parser.add_argument("--ca-file")
    parser.add_argument("--model")
    parser.add_argument("--image", action="append", dest="images")
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--show-hooks", action="store_true", default=None)
    parser.add_argument("--compact", action="store_true", default=None)
    return parser


def _overrides(args) -> dict:
    values = {
        key: value
        for key, value in vars(args).items()
        if value is not None and key not in {"config", "set", "prompt", "action", "provider"}
    }
    for assignment in args.set:
        try:
            values = merge_tables(values, tomllib.loads(assignment))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid --set {assignment!r}: use KEY=TOML_VALUE") from exc
    return values


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def build_auth_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="miki auth")
    _config_arguments(parser)
    parser.add_argument("action", choices=("login", "status", "logout"))
    parser.add_argument(
        "provider", nargs="?", help="Provider id; defaults to the configured provider."
    )
    return parser


def auth_main(argv: list[str]) -> int:
    args = build_auth_parser().parse_args(argv)
    overrides = _overrides(args)
    if args.provider:
        overrides["api"] = args.provider
    settings = resolve_settings(overrides, config=args.config).values
    for extension in settings["extensions"]:
        load_extension(extension)
    provider = get_provider(settings["api"])
    options = settings["provider_options"]
    if args.action in {"status", "logout"}:
        result = (
            provider.account_status(**options)
            if args.action == "status"
            else provider.logout(**options)
        )
        _print_json(result)
        return 0 if result.get("supported", True) else 2
    started = provider.start_login(**options)
    if not started.get("auth_url"):
        _print_json(started)
        return 2
    login_id = str(started.get("login_id") or "")
    print(f"Open this URL to sign in:\n{started['auth_url']}")
    webbrowser.open(started["auth_url"])
    try:
        while True:
            result = provider.login_status(login_id)
            if result.get("status") != "pending":
                _print_json(result)
                return 0 if result.get("status") == "complete" else 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        _print_json(provider.cancel_login(login_id))
        return 130


async def async_main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    agent = create_agent(settings=_overrides(args), config=args.config)
    try:
        prompt = " ".join(args.prompt).strip()
        if agent.cli_runner is not None:
            return await agent.cli_runner(agent, prompt)
        reporter = TerminalReporter(color=use_color())
        events = reporter.events(show_hooks=agent.settings["show_hooks"])
        if agent.settings["compact"]:
            compacted = await agent.maybe_compact("manual", force=True, events=events)
            print(agent.session.latest_summary() if compacted else "Nothing to compact.")
            reporter.finish()
            return 0
        if not prompt:
            prompt = sys.stdin.read().strip()
        if not prompt:
            print("No prompt provided.", file=sys.stderr)
            return 2
        final = await agent.run(
            prompt,
            images=agent.settings["images"],
            events=events,
            max_tool_rounds=agent.settings["max_tool_rounds"],
            overflow_retries=agent.settings["overflow_retries"],
        )
        reporter.final_answer(final)
        reporter.finish()
        return 0
    finally:
        await agent.aclose()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "auth":
            return auth_main(args[1:])
        if args and args[0] == "config":
            parsed = build_parser().parse_args(args[1:])
            resolved = resolve_settings(_overrides(parsed), config=parsed.config)
            _print_json({"sources": resolved.sources, "settings": public_settings(resolved.values)})
            return 0
        return asyncio.run(async_main(args))
    except KeyboardInterrupt:
        return 130
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
