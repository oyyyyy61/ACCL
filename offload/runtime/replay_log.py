"""Append-only replay log for v3.4 runtime state transitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class ReplayEvent:
    event_id: str
    event_type: str
    created_at_mono: float
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id is required")
        if not self.event_type:
            raise ValueError("event_type is required")
        if self.created_at_mono < 0:
            raise ValueError("created_at_mono must be non-negative")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "created_at_mono": self.created_at_mono,
            "payload": dict(self.payload),
        }


class ReplayLog:
    """Small in-memory log used by tests and smoke adapters."""

    def __init__(self) -> None:
        self._events: list[ReplayEvent] = []
        self._ids = count(1)
        self._seen_event_ids: set[str] = set()

    def append(
        self,
        event_type: str,
        *,
        created_at_mono: float,
        payload: Mapping[str, Any] | None = None,
        event_id: str | None = None,
    ) -> ReplayEvent:
        resolved_event_id = event_id or f"replay-{next(self._ids)}"
        if resolved_event_id in self._seen_event_ids:
            raise RuntimeError(f"duplicate replay event_id: {resolved_event_id}")
        event = ReplayEvent(resolved_event_id, event_type, created_at_mono, payload or {})
        self._seen_event_ids.add(resolved_event_id)
        self._events.append(event)
        return event

    def events(self) -> tuple[ReplayEvent, ...]:
        return tuple(self._events)

    def by_type(self, event_type: str) -> tuple[ReplayEvent, ...]:
        return tuple(event for event in self._events if event.event_type == event_type)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [event.to_dict() for event in self._events]
