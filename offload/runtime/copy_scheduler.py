"""Minimal copy priority queue for v3.4."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from itertools import count
from typing import Iterable

from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
from offload.core.identity import CacheBlockKey


_PRIORITY_RANK = {
    ActionPriority.REQUIRED_NOW_H2D: 0,
    ActionPriority.DEADLINE_PREFETCH_H2D: 1,
    ActionPriority.ORDINARY_PREFETCH_H2D: 2,
    ActionPriority.SEMANTIC_DEAD_RECLAIM: 3,
    ActionPriority.CACHE_EVICTABLE_D2H: 4,
    ActionPriority.L2_D2H: 5,
    ActionPriority.L1_D2H: 6,
}


@dataclass(order=True)
class _QueuedIntent:
    rank: int
    sequence: int
    intent: ActionIntent = field(compare=False)


@dataclass(frozen=True)
class DispatchResult:
    intent: ActionIntent | None
    deferred_count: int = 0


class CopyScheduler:
    """Single-threaded queue that prioritizes required H2D over background D2H."""

    def __init__(self, *, max_inflight_h2d: int = 1, max_inflight_d2h: int = 1) -> None:
        if max_inflight_h2d < 1 or max_inflight_d2h < 1:
            raise ValueError("inflight limits must be positive")
        self.max_inflight_h2d = max_inflight_h2d
        self.max_inflight_d2h = max_inflight_d2h
        self._queue: list[_QueuedIntent] = []
        self._sequence = count(1)
        self._inflight_h2d: set[str] = set()
        self._inflight_d2h: set[str] = set()
        self._locked_blocks: dict[CacheBlockKey, str] = {}
        self._intent_by_id: dict[str, ActionIntent] = {}

    def enqueue(self, intent: ActionIntent) -> None:
        heapq.heappush(self._queue, _QueuedIntent(_PRIORITY_RANK[intent.priority], next(self._sequence), intent))
        self._intent_by_id[intent.intent_id] = intent

    def enqueue_many(self, intents: Iterable[ActionIntent]) -> None:
        for intent in intents:
            self.enqueue(intent)

    def dispatch_next(self) -> DispatchResult:
        skipped: list[_QueuedIntent] = []
        deferred_count = 0
        selected: ActionIntent | None = None
        while self._queue:
            queued = heapq.heappop(self._queue)
            intent = queued.intent
            if self._is_block_locked(intent.cache_block_key) or not self._has_direction_capacity(intent):
                skipped.append(queued)
                deferred_count += 1
                continue
            selected = intent
            self._mark_inflight(intent)
            break
        for item in skipped:
            heapq.heappush(self._queue, item)
        return DispatchResult(selected, deferred_count)

    def complete(self, intent_id: str) -> None:
        intent = self._intent_by_id[intent_id]
        self._locked_blocks.pop(intent.cache_block_key, None)
        self._inflight_h2d.discard(intent_id)
        self._inflight_d2h.discard(intent_id)

    def queue_size(self) -> int:
        return len(self._queue)

    def _is_block_locked(self, cache_block_key: CacheBlockKey) -> bool:
        return cache_block_key in self._locked_blocks

    def _has_direction_capacity(self, intent: ActionIntent) -> bool:
        if intent.action == ActionType.RESTORE_H2D:
            return len(self._inflight_h2d) < self.max_inflight_h2d
        if intent.action == ActionType.OFFLOAD_D2H:
            return len(self._inflight_d2h) < self.max_inflight_d2h
        return True

    def _mark_inflight(self, intent: ActionIntent) -> None:
        self._locked_blocks[intent.cache_block_key] = intent.intent_id
        if intent.action == ActionType.RESTORE_H2D:
            self._inflight_h2d.add(intent.intent_id)
        elif intent.action == ActionType.OFFLOAD_D2H:
            self._inflight_d2h.add(intent.intent_id)
