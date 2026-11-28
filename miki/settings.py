"""One configuration hierarchy for the CLI and the library."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .extensions import (
    extension_roots,
    project_dirs,
    resolve_extension,
    user_config_dir,
)
from .session import JsonlSession, resolve_session_path

DEFAULTS: dict[str, Any] = {
    "api": "openai",
    "base_url": None,
    "api_key": "",
    "model": "",
    "session": "default",
    "extensions": ["view-image"],
    "system_prompt": None,
    "context_window": None,
    "compact_threshold": 0.90,
    "keep_last": 20,
    "compaction_model": None,
    "reasoning_history": "strip",
    "reasoning_field": "reasoning_content",
    "extra_body": {},
    "provider_options": {},
    "ca_file": "",
    "api_key_file": "",
    "timeout": 600,
    "retries": 5,
    "retry_delay": 0.05,
    "show_hooks": False,
    "images": [],
    "compact": False,
    "max_tool_rounds": None,
    "overflow_retries": 4,
}
PROVIDER_FIELDS = {
    "base_url",
    "api_key",
    "api_key_file",
    "ca_file",
    "model",
    "extra_body",
    "context_window",
    "compaction_model",
    "reasoning_history",
    "reasoning_field",
    "provider_options",
}
PATH_FIELDS = {"api_key_file", "ca_file", "auth_file"}


def merge_settings(base: dict[str, Any], layer: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    if "api" in layer and "api" in result and layer["api"] != result["api"]:
        for key in PROVIDER_FIELDS:
            result[key] = copy.deepcopy(DEFAULTS[key])
    for key, value in layer.items():
        if value and isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_tables(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def merge_tables(base: dict[str, Any], layer: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in layer.items():
        result[key] = (
            merge_tables(result[key], value)
            if value and isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def read_settings(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        value = json.loads(text) if path.suffix == ".json" else tomllib.loads(text)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load Miki settings {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Miki settings must be a table: {path}")
    unknown = value.keys() - DEFAULTS.keys() - {"preset", "name"}
    if unknown:
        raise ValueError(f"Unknown Miki settings in {path}: {', '.join(sorted(unknown))}")
    return value


def find_preset(reference: str | os.PathLike[str], cwd: Path, origin: Path | None = None) -> Path:
    path = Path(reference).expanduser()
    candidate = path if path.is_absolute() else (origin or cwd) / path
    if candidate.is_file():
        return candidate.resolve()
    if len(path.parts) > 1:
        raise FileNotFoundError(f"Preset not found: {reference}")
    roots = [directory / ".miki/presets" for directory in reversed(project_dirs(cwd))]
    roots.append(user_config_dir() / "presets")
    for root in extension_roots(cwd):
        if root.is_dir():
            roots.extend(path / "presets" for path in sorted(root.iterdir()) if path.is_dir())
    for root in roots:
        for name in [path.name] if path.suffix else [f"{path.name}.toml", f"{path.name}.json"]:
            if (root / name).is_file():
                return (root / name).resolve()
    raise FileNotFoundError(f"Preset not found: {reference}")


def _paths(values: dict[str, Any], origin: Path) -> dict[str, Any]:
    def absolute(value: str) -> str:
        path = Path(value).expanduser()
        return str((path if path.is_absolute() else origin / path).resolve())

    for key in PATH_FIELDS:
        if values.get(key):
            values[key] = absolute(values[key])
    for key in ("extensions", "images"):
        if key in values:
            if not isinstance(values[key], list) or not all(
                isinstance(item, str) for item in values[key]
            ):
                raise ValueError(f"{key} must be a list of strings")
            values[key] = [
                absolute(item) if key == "images" or "/" in item or item.endswith(".py") else item
                for item in values[key]
            ]
    session = values.get("session")
    if isinstance(session, str) and ("/" in session or session.endswith(".jsonl")):
        values["session"] = absolute(session)
    if isinstance(values.get("provider_options"), dict):
        _paths(values["provider_options"], origin)
    return values


def expand_settings(
    values: Mapping[str, Any], cwd: Path, origin: Path, seen: tuple[Path, ...] = ()
) -> dict[str, Any]:
    layer = copy.deepcopy(dict(values))
    layer.pop("name", None)
    if "api" in layer:
        if not isinstance(layer["api"], str):
            raise ValueError("api must be a string")
        layer["api"] = layer["api"].strip().lower()
    preset = layer.pop("preset", None)
    result: dict[str, Any] = {}
    if preset:
        path = find_preset(preset, cwd, origin)
        if path in seen:
            raise ValueError(f"Preset cycle: {' -> '.join(map(str, (*seen, path)))}")
        result = expand_settings(read_settings(path), cwd, path.parent, (*seen, path))
    return merge_settings(result, _paths(layer, origin))


def environment_settings(api: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if api == "openai":
        for field in ("base_url", "api_key", "model", "ca_file", "context_window"):
            name = f"OPENAI_{field.upper()}"
            if name in os.environ:
                values[field] = os.environ[name]
    model_key = "MIKI_" + api.upper().replace("-", "_") + "_MODEL"
    if os.environ.get(model_key):
        values["model"] = os.environ[model_key]
    for field in DEFAULTS:
        name = f"MIKI_{field.upper()}"
        if name not in os.environ or field in {"provider_options"}:
            continue
        raw = os.environ[name]
        if field in {"extensions", "images", "extra_body"}:
            values[field] = json.loads(raw)
        elif field in {"show_hooks", "compact"}:
            if raw.lower() not in {"0", "1", "false", "true", "no", "yes"}:
                raise ValueError(f"{name} must be a boolean")
            values[field] = raw.lower() in {"1", "true", "yes"}
        else:
            values[field] = raw
    preset = os.environ.get("MIKI_PRESET")
    if preset:
        values["preset"] = preset
    return values


def validate_settings(values: dict[str, Any]) -> None:
    unknown = values.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown Miki settings: {', '.join(sorted(unknown))}")
    for key in (
        "context_window",
        "keep_last",
        "timeout",
        "max_tool_rounds",
        "overflow_retries",
        "retries",
    ):
        value = values.get(key)
        if value is None:
            continue
        minimum = 0 if key in {"retries", "overflow_retries", "max_tool_rounds"} else 1
        if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{key} must be an integer >= {minimum}")
        values[key] = int(value)
        if values[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("compact_threshold", "retry_delay"):
        if isinstance(values[key], bool):
            raise ValueError(f"{key} must be a number")
        values[key] = float(values[key])
        if not math.isfinite(values[key]):
            raise ValueError(f"{key} must be finite")
    if not 0 < values["compact_threshold"] <= 1:
        raise ValueError("compact_threshold must be in (0, 1]")
    if values["retry_delay"] < 0:
        raise ValueError("retry_delay must be >= 0")
    if values["reasoning_history"] not in {"strip", "current_turn", "preserve"}:
        raise ValueError("reasoning_history must be strip, current_turn, or preserve")
    for key in ("extensions", "images"):
        if not isinstance(values[key], list) or not all(
            isinstance(item, str) for item in values[key]
        ):
            raise ValueError(f"{key} must be a list of strings")
    for key in ("provider_options", "extra_body"):
        if not isinstance(values[key], dict):
            raise ValueError(f"{key} must be a table")
    for key in ("base_url", "system_prompt", "compaction_model"):
        if values[key] is not None and not isinstance(values[key], str):
            raise ValueError(f"{key} must be a string")
    for key in ("model", "api", "api_key", "api_key_file", "ca_file", "reasoning_field"):
        if not isinstance(values[key], str):
            raise ValueError(f"{key} must be a string")
    for key in ("show_hooks", "compact"):
        if not isinstance(values[key], bool):
            raise ValueError(f"{key} must be a boolean")
    values["api"] = str(values["api"]).strip().lower()


@dataclass
class ResolvedSettings:
    values: dict[str, Any]
    session: JsonlSession
    sources: list[str]


def resolve_settings(
    overrides: Mapping[str, Any] | None = None,
    *,
    cwd: str | Path | None = None,
    config: bool | str | Path = True,
) -> ResolvedSettings:
    cwd = Path(cwd or Path.cwd()).resolve()
    explicit = dict(overrides or {})
    session_object = explicit.pop("session", None)
    if session_object is not None:
        explicit["session"] = (
            str(session_object.path)
            if isinstance(session_object, JsonlSession)
            else str(session_object)
        )
    values = copy.deepcopy(DEFAULTS)
    sources: list[str] = []

    def apply(layer: Mapping[str, Any], origin: Path) -> None:
        nonlocal values
        values = merge_settings(values, expand_settings(layer, cwd, origin))

    if config is not False:
        user_file = (
            Path(config)
            if isinstance(config, (str, Path))
            else Path(os.environ.get("MIKI_CONFIG_FILE") or user_config_dir() / "config.toml")
        )
        paths = [
            user_file.expanduser(),
            *(directory / ".miki/config.toml" for directory in project_dirs(cwd)),
        ]
        for path in dict.fromkeys(paths):
            if path.is_file():
                apply(read_settings(path), path.resolve().parent)
                sources.append(str(path.resolve()))
    expanded_explicit = expand_settings(explicit, cwd, cwd)

    def launch_values(base):
        # Resolve the target provider before applying its environment variables.
        # In particular, --api openai can use OPENAI_MODEL even when the user's
        # default provider is codex.
        preset = os.environ.get("MIKI_PRESET")
        env_preset = expand_settings({"preset": preset}, cwd, cwd) if preset else {}
        api = (
            expanded_explicit.get("api")
            or os.environ.get("MIKI_API")
            or env_preset.get("api")
            or base["api"]
        )
        api = str(api).strip().lower()
        if env_preset.get("api", api) != api:
            env_preset = {
                key: value
                for key, value in env_preset.items()
                if key not in PROVIDER_FIELDS | {"api"}
            }
        environment = environment_settings(api)
        environment.pop("preset", None)
        environment.pop("api", None)
        result = merge_settings(base, {"api": api})
        result = merge_settings(result, env_preset)
        result = merge_settings(result, expand_settings(environment, cwd, cwd))
        return merge_settings(result, expanded_explicit)

    session_ref = launch_values(values)["session"]
    session_path = resolve_session_path(session_ref)
    if not session_path.is_absolute():
        session_path = cwd / session_path
    session = (
        session_object
        if isinstance(session_object, JsonlSession)
        else JsonlSession.load(session_path)
    )
    if any(entry.get("type") == "extension" for entry in session.entries()):
        inherited = [str(resolve_extension(reference, cwd)) for reference in values["extensions"]]
        values["extensions"] = session.enabled_extensions(inherited)
    session_config = session_path.with_suffix(".toml")
    if config is not False and session_config.is_file():
        layer = expand_settings(read_settings(session_config), cwd, session_config.parent)
        if "session" in layer:
            raise ValueError(f"Session settings cannot redirect session: {session_config}")
        apply(layer, session_config.parent)
        sources.append(str(session_config))
    values = launch_values(values)
    values["session"] = str(session_path)
    validate_settings(values)
    return ResolvedSettings(values, session, sources)


def public_settings(values: Any) -> Any:
    """Hide credentials when displaying the effective configuration."""
    if isinstance(values, dict):
        sensitive = {
            "apikey",
            "accesstoken",
            "refreshtoken",
            "idtoken",
            "password",
            "secret",
            "clientsecret",
            "authorization",
        }
        return {
            key: "[redacted]"
            if key.lower().replace("_", "") in sensitive and value
            else public_settings(value)
            for key, value in values.items()
        }
    if isinstance(values, list):
        return [public_settings(value) for value in values]
    return values


def write_settings(path: Path, values: Mapping[str, Any]) -> None:
    """Atomically write a small TOML settings file, including nested tables."""

    def encode(value: Any) -> str:
        if isinstance(value, dict):
            return (
                "{ "
                + ", ".join(
                    f"{json.dumps(key)} = {encode(item)}"
                    for key, item in value.items()
                    if item is not None
                )
                + " }"
            )
        if isinstance(value, list):
            return "[" + ", ".join(encode(item) for item in value) + "]"
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    content = "".join(
        f"{json.dumps(key)} = {encode(value)}\n"
        for key, value in values.items()
        if value is not None
    )
    tomllib.loads(content)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".miki-", suffix=".toml", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
