from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from .provider_compaction import (
    ProviderCompactionAdapter,
    ProviderCompactionRequest,
    ProviderCompactionResult,
)

ClientFactory = Callable[..., Any]
StatusHandler = Callable[..., dict[str, Any]]
LoginHandler = Callable[..., dict[str, Any]]
LoginStatusHandler = Callable[[str], dict[str, Any]]
CompactionAdapterFactory = Callable[[Any], ProviderCompactionAdapter | None]


@dataclass(frozen=True)
class Provider:
    """Extensible provider facade shared by the CLI, Agent, and other front ends."""

    id: str
    display_name: str
    client_factory: ClientFactory
    requires_login: bool = False
    supports_api_key: bool = True
    supports_base_url: bool = True
    managed_credentials: bool = False
    model_catalog_authoritative: bool = False
    auto_refresh_models: bool = False
    settings_fields: tuple[str, ...] = ("base_url", "api_key", "model")
    account_status_handler: StatusHandler | None = None
    start_login_handler: LoginHandler | None = None
    login_status_handler: LoginStatusHandler | None = None
    cancel_login_handler: LoginStatusHandler | None = None
    logout_handler: StatusHandler | None = None
    usage_handler: StatusHandler | None = None
    compaction_adapter_factory: CompactionAdapterFactory | None = None

    def create_client(self, **kwargs: Any) -> Any:
        return self.client_factory(**kwargs)

    def list_models(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self.create_client(**kwargs).list_models()

    def create_compaction_adapter(
        self,
        client: Any,
    ) -> ProviderCompactionAdapter | None:
        if self.compaction_adapter_factory is None:
            return None
        adapter = self.compaction_adapter_factory(client)
        if adapter is None:
            return None
        required = (
            "is_available",
            "compact",
            "accepts_checkpoint",
            "replay_message",
            "is_checkpoint_rejection",
        )
        missing = [name for name in required if not callable(getattr(adapter, name, None))]
        if missing:
            raise TypeError(
                f"Provider {self.id!r} returned an invalid compaction adapter; "
                f"missing callable methods: {', '.join(missing)}"
            )
        return adapter

    def account_status(self, **options: Any) -> dict[str, Any]:
        return (
            self.account_status_handler(**options)
            if self.account_status_handler
            else self._unsupported("account status")
        )

    def start_login(self, **options: Any) -> dict[str, Any]:
        return (
            self.start_login_handler(**options)
            if self.start_login_handler
            else self._unsupported("login")
        )

    def login_status(self, login_id: str) -> dict[str, Any]:
        return (
            self.login_status_handler(login_id)
            if self.login_status_handler
            else self._unsupported("login")
        )

    def cancel_login(self, login_id: str) -> dict[str, Any]:
        return (
            self.cancel_login_handler(login_id)
            if self.cancel_login_handler
            else self._unsupported("login")
        )

    def logout(self, **options: Any) -> dict[str, Any]:
        return (
            self.logout_handler(**options) if self.logout_handler else self._unsupported("logout")
        )

    def usage(self, **options: Any) -> dict[str, Any]:
        return self.usage_handler(**options) if self.usage_handler else self._unsupported("usage")

    def _unsupported(self, capability: str) -> dict[str, Any]:
        return {
            "provider": self.id,
            "supported": False,
            "status": "unsupported",
            "message": f"{self.display_name} does not provide {capability} through Miki.",
        }


def _openai_client(**kwargs: Any) -> Any:
    from .client import OpenAIClient

    return OpenAIClient(**kwargs)


_PROVIDERS: dict[str, Provider] = {}


def register_provider(provider: Provider, *, replace: bool = False) -> Provider:
    provider_id = str(provider.id or "").strip().lower()
    if (
        not provider_id
        or provider_id != provider.id
        or re.fullmatch(r"[a-z][a-z0-9_-]*", provider_id) is None
    ):
        raise ValueError("provider.id must be a non-empty lowercase identifier")
    settings_fields = tuple(provider.settings_fields)
    if len(set(settings_fields)) != len(settings_fields) or any(
        not isinstance(field, str) or re.fullmatch(r"[a-z][a-z0-9_]*", field) is None
        for field in settings_fields
    ):
        raise ValueError("provider.settings_fields must contain unique lowercase identifiers")
    if "base_url" in settings_fields and not provider.supports_base_url:
        raise ValueError(
            "provider.settings_fields cannot include base_url when supports_base_url is false"
        )
    if "api_key" in settings_fields and not provider.supports_api_key:
        raise ValueError(
            "provider.settings_fields cannot include api_key when supports_api_key is false"
        )
    starts_login = provider.start_login_handler is not None
    checks_login = provider.login_status_handler is not None
    if starts_login != checks_login:
        raise ValueError(
            "provider login requires both start_login_handler and login_status_handler"
        )
    if starts_login and provider.account_status_handler is None:
        raise ValueError(
            "provider login requires account_status_handler so clients can "
            "verify the resulting session"
        )
    if provider.compaction_adapter_factory is not None and not callable(
        provider.compaction_adapter_factory
    ):
        raise ValueError("provider.compaction_adapter_factory must be callable")
    if provider_id in _PROVIDERS and not replace:
        raise ValueError(f"Provider {provider_id!r} is already registered")
    _PROVIDERS[provider_id] = provider
    return provider


def unregister_provider(provider_id: str) -> Provider:
    normalized = str(provider_id or "").strip().lower()
    try:
        return _PROVIDERS.pop(normalized)
    except KeyError as exc:
        raise ValueError(f"Unknown provider {provider_id!r}") from exc


def provider_ids() -> tuple[str, ...]:
    return tuple(_PROVIDERS)


def get_provider(provider_id: str, *, cwd=None) -> Provider:
    normalized = str(provider_id or "").strip().lower()
    if normalized not in _PROVIDERS:
        from .extensions import load_extension

        try:
            module = load_extension(normalized, cwd=cwd)
        except FileNotFoundError:
            pass
        else:
            if normalized not in _PROVIDERS and callable(getattr(module, "register", None)):
                module.register()
    try:
        return _PROVIDERS[normalized]
    except KeyError as exc:
        available = ", ".join(provider_ids())
        raise ValueError(f"Unknown provider {provider_id!r}; expected one of: {available}") from exc


def create_provider_client(provider_id: str, **kwargs: Any) -> Any:
    return get_provider(provider_id).create_client(**kwargs)


register_provider(
    Provider(
        "openai",
        "OpenAI-compatible",
        _openai_client,
        settings_fields=(
            "base_url",
            "api_key",
            "model",
            "ca_file",
            "api_key_file",
            "timeout",
            "retries",
            "retry_delay",
        ),
    )
)


__all__ = [
    "Provider",
    "CompactionAdapterFactory",
    "ProviderCompactionAdapter",
    "ProviderCompactionRequest",
    "ProviderCompactionResult",
    "create_provider_client",
    "get_provider",
    "provider_ids",
    "register_provider",
    "unregister_provider",
]
