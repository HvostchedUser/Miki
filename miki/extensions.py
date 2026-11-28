"""Resolve and load optional extensions without importing them at startup."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

_modules: dict[Path, ModuleType] = {}


def user_config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "miki"


def project_dirs(cwd: Path) -> list[Path]:
    return [*reversed(cwd.parents), cwd]


def packaged_extensions_dir() -> Path | None:
    spec = importlib.util.find_spec("Extensions")
    if spec is not None and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))).resolve()
    return None


def extension_roots(cwd: Path) -> list[Path]:
    roots = [directory / ".miki/extensions" for directory in reversed(project_dirs(cwd))]
    roots.append(user_config_dir() / "extensions")
    packaged = packaged_extensions_dir()
    if packaged is not None:
        roots.append(packaged)
    roots.append(Path(__file__).with_name("default_extensions"))
    return roots


def resolve_extension(reference: str | os.PathLike[str], cwd: Path | None = None) -> Path:
    cwd = (cwd or Path.cwd()).resolve()
    path = Path(reference).expanduser()
    candidate = path if path.is_absolute() else cwd / path
    if candidate.is_dir():
        candidate /= "main.py"
    if candidate.is_file():
        return candidate.resolve()
    if len(path.parts) > 1 or path.suffix:
        raise FileNotFoundError(f"Extension not found: {reference}")
    key = path.name.lower().replace("-", "").replace("_", "")
    for root in extension_roots(cwd):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.stem.lower().replace("-", "").replace("_", "") != key:
                continue
            entry = child / "main.py" if child.is_dir() else child
            if entry.is_file() and entry.suffix == ".py":
                return entry.resolve()
    raise FileNotFoundError(f"Extension not found: {reference}")


def import_python_file(path: str | os.PathLike[str], name: str | None = None) -> ModuleType:
    path = Path(path).resolve()
    name = name or "miki_ext_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import extension: {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        # Explicit reload must see edits even when file size and timestamp match
        # a cached bytecode file. These modules are small, user-selected sources.
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def load_extension(
    reference: str | os.PathLike[str], *, reload: bool = False, cwd: Path | None = None
) -> ModuleType:
    path = resolve_extension(reference, cwd)
    if reload or path not in _modules:
        bundled = packaged_extensions_dir()
        if (
            bundled is not None
            and path.is_relative_to(bundled)
            and (path.parent / "__init__.py").exists()
        ):
            name = ".".join(("Extensions", *path.relative_to(bundled).with_suffix("").parts))
            module = importlib.import_module(name)
            if reload:
                module = import_python_file(path, name)
        else:
            module = import_python_file(path)
        register = getattr(module, "register", None)
        setup = getattr(module, "setup", None)
        if not callable(register) and not callable(setup):
            raise RuntimeError(f"Extension {path} needs register() or setup(ext)")
        if callable(register):
            register()
        _modules[path] = module
    return _modules[path]
