"""Deterministic phase-order assignment and result metadata."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

PHASE_ORDER_MODES = ("fixed", "randomized")


@dataclass(frozen=True)
class PhaseOrder:
    mode: str
    workload_seed: int
    order_seed: int
    requested_order: tuple[str, ...]
    execution_order: tuple[str, ...]
    digest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "phase_order_v1",
            "mode": self.mode,
            "workload_seed": self.workload_seed,
            "order_seed": self.order_seed,
            "requested_order": list(self.requested_order),
            "execution_order": list(self.execution_order),
            "digest_sha256": self.digest_sha256,
        }


def build_phase_order(
    phases: Sequence[str],
    *,
    mode: str,
    workload_seed: int,
    order_seed: int,
) -> PhaseOrder:
    """Return a reproducible phase permutation and its audit digest."""

    if mode not in PHASE_ORDER_MODES:
        raise ValueError(
            f"phase-order must be one of {PHASE_ORDER_MODES}, got {mode!r}"
        )
    requested_order = tuple(str(phase) for phase in phases)
    if not requested_order:
        raise ValueError("at least one phase is required")

    execution_order = list(requested_order)
    if mode == "randomized":
        seed_material = _canonical_json(
            {
                "schema_version": "phase_order_seed_v1",
                "workload_seed": int(workload_seed),
                "order_seed": int(order_seed),
            }
        )
        derived_seed = int.from_bytes(
            hashlib.sha256(seed_material).digest(),
            byteorder="big",
        )
        random.Random(derived_seed).shuffle(execution_order)

    digest_payload = {
        "schema_version": "phase_order_v1",
        "mode": mode,
        "workload_seed": int(workload_seed),
        "order_seed": int(order_seed),
        "requested_order": list(requested_order),
        "execution_order": execution_order,
    }
    digest_sha256 = hashlib.sha256(_canonical_json(digest_payload)).hexdigest()
    return PhaseOrder(
        mode=mode,
        workload_seed=int(workload_seed),
        order_seed=int(order_seed),
        requested_order=requested_order,
        execution_order=tuple(execution_order),
        digest_sha256=digest_sha256,
    )


def require_phase_set(
    actual: Iterable[str],
    expected: Iterable[str],
    *,
    label: str,
) -> None:
    """Require the expected phases exactly once each, independent of order."""

    actual_counts = Counter(str(phase) for phase in actual)
    expected_counts = Counter(str(phase) for phase in expected)
    if actual_counts == expected_counts:
        return
    missing = sorted((expected_counts - actual_counts).elements())
    unexpected = sorted((actual_counts - expected_counts).elements())
    raise ValueError(
        f"{label}: incomplete phase set; missing={missing}, unexpected={unexpected}"
    )


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
