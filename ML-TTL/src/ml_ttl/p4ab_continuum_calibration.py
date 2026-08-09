"""Build and replay the frozen paper-adaptive Continuum TTL calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from offload.core.continuum_ttl import ContinuumTTLConfig, ContinuumTTLController

SCHEMA_VERSION = "ml_ttl_p4ab_continuum_calibration_v1"
HISTORY_SCHEMA_VERSION = "continuum_ttl_history_v1"
FREEZE_DATE = "2026-08-07"
DEFAULT_CONTROLLER_CONFIG = {
    "history_threshold": 100,
    "history_window": 512,
    "cold_start_tool_ms": 1_000.0,
    "initial_queue_wait_ms": 0.0,
    "min_ttl_ms": 0.0,
    "max_ttl_ms": 60_000.0,
    "min_natural_prefix_eviction_probability": 0.0,
}
DEFAULT_POLICY_INPUTS = {
    "memoryfulness": 1.0,
    "natural_prefix_eviction_probability": 1.0,
    "prefill_reload_source": "p4z_same_model_p4y_prefix_recomputation_curve",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"expected a JSON object at {path}:{line_number}")
        rows.append(row)
    return rows


def observed_tool_name(request: dict[str, Any]) -> str | None:
    """Return the single logical tool emitted by a completed protocol request."""

    raw_names = request.get("tool_names") or ()
    if isinstance(raw_names, (str, bytes)):
        raw_names = (raw_names,)
    names = [str(value) for value in raw_names if str(value)]
    unique = sorted(set(names))
    if not unique:
        return None
    if len(unique) != 1:
        raise ValueError(f"request emits multiple logical tools: {unique}")
    return unique[0]


def _nonnegative_finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return number


def _request_gap_observations(
    rows: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    by_program: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    queue_wait_ms: list[float] = []
    for row in rows:
        session_id = str(row.get("session_id") or "")
        program_id = str(row.get("program_id") or "")
        if session_id and program_id:
            by_program[(session_id, program_id)].append(row)
        if row.get("prior_kv_evicted") is True and row.get("queue_wait_ms") is not None:
            queue_wait_ms.append(
                _nonnegative_finite(row["queue_wait_ms"], "evicted queue wait")
            )

    observations: list[dict[str, Any]] = []
    for (session_id, program_id), program_rows in sorted(by_program.items()):
        ordered = sorted(
            program_rows,
            key=lambda row: (
                int(row.get("turn_index", -1)),
                int(row.get("sequence", -1)),
            ),
        )
        for current, continuation in zip(ordered, ordered[1:]):
            current_turn = int(current.get("turn_index", -1))
            next_turn = int(continuation.get("turn_index", -1))
            if next_turn != current_turn + 1:
                continue
            tool_name = observed_tool_name(current)
            if tool_name is None:
                continue
            finish_mono = current.get("finish_mono")
            submit_mono = continuation.get("submit_mono")
            if finish_mono is None or submit_mono is None:
                continue
            duration_ms = (float(submit_mono) - float(finish_mono)) * 1_000.0
            duration_ms = _nonnegative_finite(duration_ms, "continuation gap")
            observations.append(
                {
                    "session_id": session_id,
                    "program_id": program_id,
                    "node": str(current.get("node") or "unknown"),
                    "turn_index": current_turn,
                    "tool_name": tool_name,
                    "duration_ms": duration_ms,
                }
            )
    return observations, queue_wait_ms


def _included_cells(summary: dict[str, Any]) -> list[dict[str, Any]]:
    cells = summary.get("cell_inclusion_audit")
    if not isinstance(cells, list):
        raise ValueError("source summary lacks cell_inclusion_audit")
    included = [
        cell for cell in cells if isinstance(cell, dict) and cell.get("included")
    ]
    if not included:
        raise ValueError("source summary has no included calibration cells")
    return sorted(
        included,
        key=lambda cell: (
            str(cell.get("repeat_block_id") or ""),
            str(cell.get("arm_key") or ""),
            str(cell.get("artifact_directory") or ""),
        ),
    )


def build_calibration_bundle(source_summary_path: Path) -> dict[str, Any]:
    source_summary_path = source_summary_path.expanduser().resolve()
    summary = _read_json(source_summary_path)
    results_root = Path(str(summary.get("results_root") or "")).expanduser().resolve()
    if not results_root.is_dir():
        raise FileNotFoundError(
            f"calibration results root does not exist: {results_root}"
        )

    all_observations: list[dict[str, Any]] = []
    all_queue_wait_ms: list[float] = []
    source_cells = []
    for cell in _included_cells(summary):
        artifact_directory = str(cell.get("artifact_directory") or "")
        requests_path = results_root / artifact_directory / "requests.jsonl"
        if not requests_path.is_file():
            raise FileNotFoundError(
                f"calibration requests do not exist: {requests_path}"
            )
        rows = _read_jsonl(requests_path)
        observations, queue_wait_ms = _request_gap_observations(rows)
        all_observations.extend(observations)
        all_queue_wait_ms.extend(queue_wait_ms)
        source_cells.append(
            {
                "repeat_block_id": str(cell.get("repeat_block_id") or ""),
                "arm_key": str(cell.get("arm_key") or ""),
                "artifact_directory": artifact_directory,
                "requests_path": str(requests_path),
                "requests_sha256": sha256_file(requests_path),
                "request_rows": len(rows),
                "gap_observations": len(observations),
                "evicted_queue_wait_observations": len(queue_wait_ms),
            }
        )

    controller = ContinuumTTLController(ContinuumTTLConfig(**DEFAULT_CONTROLLER_CONFIG))
    for observation in all_observations:
        controller.observe_tool_duration(
            str(observation["tool_name"]), float(observation["duration_ms"])
        )
    for queue_wait_ms in all_queue_wait_ms:
        controller.observe_evicted_queue_wait(queue_wait_ms)

    history_state = controller.export_state()
    history_summary = controller.history_summary()
    return {
        "schema_version": SCHEMA_VERSION,
        "freeze_date": FREEZE_DATE,
        "study_role": "held_out_pre_p4aa_continuum_adaptive_ttl_calibration",
        "paper_baseline_boundary": (
            "paper-derived Continuum adaptive-TTL decision rule; local implementation "
            "without author-source equivalence"
        ),
        "source": {
            "summary_path": str(source_summary_path),
            "summary_sha256": sha256_file(source_summary_path),
            "matrix_id": str(summary.get("matrix_id") or ""),
            "results_root": str(results_root),
            "included_cell_count": len(source_cells),
            "cells": source_cells,
            "excludes_p4aa_measurement_artifacts": True,
        },
        "gap_definition": (
            "milliseconds from a completed response finish_mono to the same program's "
            "next-turn submit_mono"
        ),
        "controller_config": dict(DEFAULT_CONTROLLER_CONFIG),
        "policy_inputs": dict(DEFAULT_POLICY_INPUTS),
        "queue_wait_calibration": {
            "source_rule": "queue_wait_ms where prior_kv_evicted is true",
            "samples": len(all_queue_wait_ms),
            "initial_queue_wait_ms": DEFAULT_CONTROLLER_CONFIG[
                "initial_queue_wait_ms"
            ],
            "empty_sample_handling": "use frozen initial_queue_wait_ms",
        },
        "history_state": history_state,
        "history_summary": history_summary,
        "observation_counts": {
            "total_gap_observations": len(all_observations),
            "per_tool": {
                tool_name: len(values)
                for tool_name, values in sorted(
                    history_state["tool_durations_ms"].items()
                )
            },
        },
    }


def load_calibration(path: Path) -> dict[str, Any]:
    calibration = _read_json(path.expanduser().resolve())
    if calibration.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported P4ab Continuum calibration schema")
    if (calibration.get("history_state") or {}).get("schema_version") != (
        HISTORY_SCHEMA_VERSION
    ):
        raise ValueError("unsupported Continuum history schema")
    return calibration


def load_controller(
    calibration_or_path: dict[str, Any] | Path,
) -> ContinuumTTLController:
    calibration = (
        load_calibration(calibration_or_path)
        if isinstance(calibration_or_path, Path)
        else calibration_or_path
    )
    if calibration.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported P4ab Continuum calibration schema")
    raw_config = calibration.get("controller_config")
    if not isinstance(raw_config, dict):
        raise ValueError("calibration lacks controller_config")
    controller = ContinuumTTLController(ContinuumTTLConfig(**raw_config))
    controller.load_state(dict(calibration.get("history_state") or {}))
    return controller


def load_frozen_controller(
    path: Path,
) -> tuple[ContinuumTTLController, dict[str, Any]]:
    """Load one frozen controller together with its unchanged artifact metadata."""

    calibration = load_calibration(path)
    return load_controller(calibration), calibration


def select_adaptive_ttl(
    controller: ContinuumTTLController,
    calibration: dict[str, Any],
    *,
    tool_name: str,
    prefill_reload_ms: float,
) -> dict[str, Any]:
    policy_inputs = dict(calibration.get("policy_inputs") or {})
    ttl_ms, decision = controller.select_ttl_ms(
        tool_name=tool_name,
        prefill_reload_ms=_nonnegative_finite(prefill_reload_ms, "prefill reload"),
        memoryfulness=float(policy_inputs["memoryfulness"]),
        natural_prefix_eviction_probability=float(
            policy_inputs["natural_prefix_eviction_probability"]
        ),
    )
    return {
        "tool_name": tool_name,
        "ttl_ms": ttl_ms,
        "ttl_decision": decision,
        "calibration_schema_version": SCHEMA_VERSION,
    }


def replay_request_decision(
    controller: ContinuumTTLController,
    calibration: dict[str, Any],
    request: dict[str, Any],
    *,
    prefill_reload: float | Callable[[int], float],
) -> dict[str, Any]:
    """Replay a completed request for CPU parity analysis using its observed tool."""

    tool_name = observed_tool_name(request)
    if not bool(request.get("continuing")) or tool_name is None:
        return {
            "tool_name": tool_name,
            "ttl_ms": 0.0,
            "ttl_decision": {"history_source": "non_continuation_or_no_tool"},
            "replay_uses_observed_tool_name": True,
            "calibration_schema_version": SCHEMA_VERSION,
        }
    prompt_tokens = int(
        request.get("prompt_tokens_local", request.get("prompt_tokens", 0)) or 0
    )
    benefit_ms = (
        float(prefill_reload(prompt_tokens))
        if callable(prefill_reload)
        else float(prefill_reload)
    )
    result = select_adaptive_ttl(
        controller,
        calibration,
        tool_name=tool_name,
        prefill_reload_ms=benefit_ms,
    )
    result.update(
        {
            "prompt_tokens": prompt_tokens,
            "prefill_reload_ms": benefit_ms,
            "replay_uses_observed_tool_name": True,
        }
    )
    return result


def write_calibration_bundle(
    source_summary_path: Path, output_path: Path
) -> dict[str, Any]:
    bundle = build_calibration_bundle(source_summary_path)
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = write_calibration_bundle(args.source_summary, args.output)
    print(
        json.dumps(
            {
                "schema_version": bundle["schema_version"],
                "included_cell_count": bundle["source"]["included_cell_count"],
                "observation_counts": bundle["observation_counts"],
                "output": str(args.output.expanduser().resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
