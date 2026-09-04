from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from .common import positive_int

REASONING_HISTORY_MODES = {"strip", "current_turn", "preserve"}
DEFAULT_REASONING_FIELD = "reasoning_content"
DEFAULT_MODEL_PRESET = "gemma4-26b-a4b-qat"


@dataclass(frozen=True)
class ModelPreset:
    name: str = ""
    api: str = "openai"
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    context_window: int | None = None
    compaction_model: str | None = None
    reasoning_history: str | None = None
    reasoning_field: str = DEFAULT_REASONING_FIELD
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any], source: str = "") -> "ModelPreset":
        context_window = positive_int(data.get("context_window"))
        reasoning_history = data.get("reasoning_history")
        if reasoning_history is not None:
            reasoning_history = str(reasoning_history).strip()
            if reasoning_history not in REASONING_HISTORY_MODES:
                raise ValueError(
                    f"{source or 'model preset'} has invalid reasoning_history "
                    f"{reasoning_history!r}; expected strip, current_turn, or preserve"
                )
        extra_body = data.get("extra_body") or data.get("request") or {}
        if not isinstance(extra_body, dict):
            raise ValueError(f"{source or 'model preset'} extra_body must be an object")
        api = str(data.get("api") or "openai").strip().lower()
        from .providers import provider_ids

        if api not in provider_ids():
            raise ValueError(
                f"{source or 'model preset'} api must be one of: {', '.join(provider_ids())}"
            )
        return cls(
            name=str(data.get("name") or ""),
            api=api,
            base_url=optional_str(data.get("base_url")),
            api_key=optional_str(data.get("api_key")),
            model=optional_str(data.get("model") or data.get("id")),
            context_window=context_window,
            compaction_model=optional_str(data.get("compaction_model")),
            reasoning_history=reasoning_history,
            reasoning_field=optional_str(data.get("reasoning_field")) or DEFAULT_REASONING_FIELD,
            extra_body=dict(extra_body),
        )


def optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def load_model_preset(name_or_path: str | os.PathLike[str] | None) -> ModelPreset:
    if not name_or_path:
        return ModelPreset()
    ref = Path(name_or_path).expanduser()
    if ref.exists():
        return read_model_preset(ref)
    found = find_model_preset(str(name_or_path))
    if found is not None:
        return read_model_preset(found)
    bundled = read_bundled_model_preset(str(name_or_path))
    if bundled is not None:
        return bundled
    raise FileNotFoundError(f"Model preset not found: {name_or_path}")


def find_model_preset(name: str) -> Path | None:
    path = Path(name).expanduser()
    candidates: list[Path] = []
    if path.suffix:
        candidates.append(path)
    else:
        for directory in local_preset_dirs():
            candidates.append(directory / f"{name}.json")
            candidates.append(directory / f"{name}.toml")
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def read_bundled_model_preset(name: str) -> ModelPreset | None:
    if Path(name).suffix:
        return None
    for suffix in (".json", ".toml"):
        try:
            resource = resources.files("miki.model_presets").joinpath(f"{name}{suffix}")
        except ModuleNotFoundError:
            continue
        if resource.is_file():
            with resources.as_file(resource) as resolved:
                return read_model_preset(Path(resolved))
    return None


def local_preset_dirs() -> list[Path]:
    dirs = [Path.cwd() / ".miki" / "models", Path.cwd() / ".miki" / "model_presets"]
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    dirs.append(config_home / "miki" / "models")
    return dirs


def read_model_preset(path: Path) -> ModelPreset:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported model preset format: {path}")
    if not isinstance(data, dict):
        raise ValueError(f"Model preset must be an object: {path}")
    preset = ModelPreset.from_mapping(data, str(path))
    if not preset.name:
        preset = ModelPreset(
            name=path.stem,
            api=preset.api,
            base_url=preset.base_url,
            api_key=preset.api_key,
            model=preset.model,
            context_window=preset.context_window,
            compaction_model=preset.compaction_model,
            reasoning_history=preset.reasoning_history,
            reasoning_field=preset.reasoning_field,
            extra_body=preset.extra_body,
        )
    return preset
