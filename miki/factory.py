"""Configured assembly shared by the CLI and embedding applications."""

from __future__ import annotations

import copy
from pathlib import Path

from .core import Agent
from .extensions import load_extension, resolve_extension
from .providers import get_provider
from .settings import resolve_settings
from .shell import setup as setup_shell


def create_agent(settings=None, *, config=True, cwd=None, client=None, **overrides) -> Agent:
    """Resolve configuration once, bind a client to the session, and install extensions.

    A supplied client must implement ModelClient's contract and belong exclusively
    to this session. Omitting it creates a fresh provider client, including for
    child agents.
    """
    cwd = Path(cwd or Path.cwd()).resolve()
    explicit = {**dict(settings or {}), **overrides}
    resolved = resolve_settings(explicit, cwd=cwd, config=config)
    values = resolved.values
    paths = list(dict.fromkeys(str(resolve_extension(path, cwd)) for path in values["extensions"]))
    for path in paths:
        load_extension(path)
    provider = get_provider(values["api"], cwd=cwd)
    options = values["provider_options"]
    forbidden = set(options) & values.keys()
    if forbidden:
        raise ValueError(f"Use top-level settings for: {', '.join(sorted(forbidden))}")
    kwargs = {"model": values["model"], "extra_body": values["extra_body"]}
    for name in provider.settings_fields:
        if (
            name == "api_key"
            and not provider.supports_api_key
            or name == "base_url"
            and not provider.supports_base_url
        ):
            continue
        if name in options or name in values:
            kwargs[name] = copy.deepcopy(options[name] if name in options else values[name])
    client = client if client is not None else provider.create_client(**kwargs)
    client.configure_session(str(resolved.session.path.resolve()))
    agent = Agent(
        client,
        resolved.session,
        options=values,
        cwd=cwd,
        compaction_adapter=provider.create_compaction_adapter(client),
    )
    agent.config_sources = resolved.sources
    setup_shell(agent.extension("builtin"))
    for path in paths:
        agent.enable_extension(path, persist=False)
    return agent
