from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ProviderCompactionRequest:
    """Provider-neutral input for an optional native compaction capability."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    model: str
    reason: str


@dataclass(frozen=True)
class ProviderCompactionResult:
    """An opaque replay checkpoint and provider-reported compaction metadata."""

    checkpoint: dict[str, Any]
    method: str = "provider_native"
    usage: dict[str, Any] | None = None
    latency_ms: int | None = None


class ProviderCompactionAdapter(Protocol):
    """Boundary between Miki's compaction policy and provider-specific wires."""

    def is_available(self) -> bool:
        """Return whether native compaction can be used for this client now."""
        ...

    async def compact(
        self,
        request: ProviderCompactionRequest,
    ) -> ProviderCompactionResult | None:
        """Create an opaque provider checkpoint without changing session state."""
        ...

    def accepts_checkpoint(self, checkpoint: dict[str, Any]) -> bool:
        """Return whether a persisted checkpoint is safe to replay now."""
        ...

    def replay_message(self, checkpoint: dict[str, Any]) -> dict[str, Any]:
        """Encode a checkpoint as the provider-facing context marker."""
        ...

    def is_checkpoint_rejection(self, error: BaseException) -> bool:
        """Classify an error that warrants one retry from portable memory."""
        ...


__all__ = [
    "ProviderCompactionAdapter",
    "ProviderCompactionRequest",
    "ProviderCompactionResult",
]
