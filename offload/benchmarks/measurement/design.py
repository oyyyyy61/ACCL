"""Precomputed paired-randomized and ABBA experiment schedules."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _stable_seed(*parts: Any) -> int:
    payload = _canonical_json(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _regime_id(regime: Mapping[str, Any]) -> str:
    explicit = regime.get("regime_id")
    if isinstance(explicit, str) and explicit:
        return explicit
    digest = hashlib.sha256(_canonical_json(regime).encode("utf-8")).hexdigest()
    return f"regime-{digest[:12]}"


def _validate_inputs(
    phases: Sequence[str],
    regimes: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    repeats: int,
    design: str,
) -> None:
    if len(phases) < 2 or len(set(phases)) != len(phases):
        raise ValueError("phases must contain at least two unique names")
    if not regimes:
        raise ValueError("at least one regime is required")
    regime_ids = [_regime_id(regime) for regime in regimes]
    if len(set(regime_ids)) != len(regime_ids):
        raise ValueError("regime identifiers must be unique")
    if not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        raise ValueError("seeds must contain integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if design not in {"randomized", "abba"}:
        raise ValueError("design must be randomized or abba")
    if design == "abba" and len(phases) != 2:
        raise ValueError("ABBA requires exactly two phases")


def build_schedule(
    *,
    phases: Sequence[str],
    regimes: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    repeats: int,
    design: str,
    randomization_seed: int,
) -> dict[str, Any]:
    """Build an immutable run-order manifest before measurement begins.

    Each block replays the same workload seed for every phase. Randomized blocks
    use a reproducible independent permutation. ABBA blocks randomly choose
    ``ABBA`` or its reverse ``BAAB`` to balance first-position exposure.
    """

    _validate_inputs(phases, regimes, seeds, repeats, design)
    rows: list[dict[str, Any]] = []
    normalized_regimes = [dict(regime) for regime in regimes]
    for regime in normalized_regimes:
        regime_id = _regime_id(regime)
        for workload_seed in seeds:
            for repeat in range(repeats):
                block_seed = _stable_seed(
                    "m1-run-order-v1",
                    randomization_seed,
                    regime_id,
                    workload_seed,
                    repeat,
                )
                generator = random.Random(block_seed)
                if design == "randomized":
                    order = list(phases)
                    generator.shuffle(order)
                else:
                    first, second = phases
                    order = [first, second, second, first]
                    if generator.randrange(2):
                        order.reverse()
                block_id = f"{regime_id}:seed{workload_seed}:repeat{repeat}"
                for position, phase in enumerate(order):
                    rows.append(
                        {
                            "block_id": block_id,
                            "regime_id": regime_id,
                            "regime": regime,
                            "workload_seed": workload_seed,
                            "repeat": repeat,
                            "position": position,
                            "phase": phase,
                            "order_seed": block_seed,
                            "run_id": f"{block_id}:pos{position}:{phase}",
                        }
                    )

    manifest: dict[str, Any] = {
        "schema_version": "paired_run_schedule_v1",
        "design": design,
        "randomization_seed": randomization_seed,
        "phases": list(phases),
        "regimes": normalized_regimes,
        "workload_seeds": list(seeds),
        "repeats": repeats,
        "rows": rows,
    }
    manifest["schedule_sha256"] = hashlib.sha256(
        _canonical_json(manifest).encode("utf-8")
    ).hexdigest()
    return manifest


def validate_schedule(manifest: Mapping[str, Any]) -> list[str]:
    """Return schedule errors; an empty list means the manifest is executable."""

    errors: list[str] = []
    if manifest.get("schema_version") != "paired_run_schedule_v1":
        errors.append("unsupported schema_version")
    rows = manifest.get("rows")
    if not isinstance(rows, list) or not rows:
        return [*errors, "rows must be a non-empty list"]
    phases = manifest.get("phases")
    if not isinstance(phases, list) or len(phases) < 2:
        errors.append("phases must contain at least two entries")
        phases = []

    slots: set[tuple[str, int]] = set()
    by_block: dict[str, list[Mapping[str, Any]]] = {}
    run_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            errors.append("each row must be an object")
            continue
        block_id = row.get("block_id")
        position = row.get("position")
        run_id = row.get("run_id")
        if not isinstance(block_id, str) or not isinstance(position, int):
            errors.append("row has invalid block_id or position")
            continue
        slot = (block_id, position)
        if slot in slots:
            errors.append(f"duplicate slot {block_id}/{position}")
        slots.add(slot)
        if not isinstance(run_id, str) or run_id in run_ids:
            errors.append(f"invalid or duplicate run_id in {block_id}/{position}")
        else:
            run_ids.add(run_id)
        by_block.setdefault(block_id, []).append(row)

    design = manifest.get("design")
    for block_id, block_rows in sorted(by_block.items()):
        ordered = sorted(block_rows, key=lambda item: int(item["position"]))
        positions = [int(row["position"]) for row in ordered]
        if positions != list(range(len(positions))):
            errors.append(f"non-contiguous positions in {block_id}")
        order = [row.get("phase") for row in ordered]
        if design == "randomized" and sorted(order) != sorted(phases):
            errors.append(f"incomplete randomized block {block_id}")
        if design == "abba":
            valid_orders = (
                (
                    [phases[0], phases[1], phases[1], phases[0]],
                    [phases[1], phases[0], phases[0], phases[1]],
                )
                if len(phases) == 2
                else ()
            )
            if order not in valid_orders:
                errors.append(f"invalid ABBA block {block_id}")

    digest_payload = dict(manifest)
    expected_digest = digest_payload.pop("schedule_sha256", None)
    actual_digest = hashlib.sha256(
        _canonical_json(digest_payload).encode("utf-8")
    ).hexdigest()
    if expected_digest != actual_digest:
        errors.append("schedule_sha256 mismatch")
    return errors


def _parse_ints(value: str) -> list[int]:
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phases", required=True)
    parser.add_argument("--regimes", type=Path, required=True)
    parser.add_argument("--seeds", type=_parse_ints, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--design", choices=("randomized", "abba"), required=True)
    parser.add_argument("--randomization-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    regimes = json.loads(args.regimes.read_text(encoding="utf-8"))
    if not isinstance(regimes, list) or not all(
        isinstance(regime, dict) for regime in regimes
    ):
        raise ValueError("regimes file must contain a JSON list of objects")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite frozen schedule: {args.output}")
    manifest = build_schedule(
        phases=[item.strip() for item in args.phases.split(",") if item.strip()],
        regimes=regimes,
        seeds=args.seeds,
        repeats=args.repeats,
        design=args.design,
        randomization_seed=args.randomization_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
