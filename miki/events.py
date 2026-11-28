"""One event stream for terminals, GUIs, and embedding applications."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from .common import maybe_await


@dataclass(frozen=True)
class Event:
    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    session: str = ""
    call_id: str = ""
    parent_call_id: str = ""


class Events:
    """Deliver independent snapshots to an optional sync or async callback."""

    def __init__(
        self,
        callback: Callable[[Event], Any] | None = None,
        *,
        kinds=None,
        run_id: str = "",
        session: str = "",
        call_id: str = "",
        parent_call_id: str = "",
    ):
        self.callback = callback
        self.kinds = frozenset(kinds) if kinds is not None else None
        self.run_id = run_id
        self.session = session
        self.call_id = call_id
        self.parent_call_id = parent_call_id

    def wants(self, kind: str) -> bool:
        return self.callback is not None and (self.kinds is None or kind in self.kinds)

    def bind(self, *, run_id: str, session: str) -> Events:
        return Events(self.callback, kinds=self.kinds, run_id=run_id, session=session)

    def for_call(self, call_id: str, parent_call_id: str = "") -> Events:
        return Events(
            self.callback,
            kinds=self.kinds,
            run_id=self.run_id,
            session=self.session,
            call_id=call_id,
            parent_call_id=parent_call_id,
        )

    async def emit(self, kind: str, **data: Any) -> None:
        if self.wants(kind):
            call = data.get("call") or {}
            call_id = str(call.get("id") or self.call_id)
            try:
                await maybe_await(
                    self.callback(
                        Event(
                            kind,
                            copy.deepcopy(data),
                            self.run_id,
                            self.session,
                            call_id,
                            self.parent_call_id,
                        )
                    )
                )
            except Exception:
                logging.getLogger(__name__).exception("Event observer failed: %s", kind)

    @classmethod
    def wrap(cls, value=None) -> Events:
        return value if isinstance(value, cls) else cls(value)
