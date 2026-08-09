# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate FlashAgents IASIP replay outputs and runtime trace events."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sort_key(row: dict[str, Any]) -> tuple[int, int, str]:
    request_id = row.get("request_id", "")
    match = re.search(r"-i(\d+)$", request_id)
    idx = int(match.group(1)) if match else 0
    repeat = row.get("repeat")
    if repeat is None or isinstance(repeat, str) and not repeat:
        repeat = 0
    return int(repeat), idx, request_id


def _validate_replay_rows(
    baseline_rows: list[dict[str, Any]],
    iasip_rows: list[dict[str, Any]],
    *,
    allow_missing_prompt_ids: bool,
) -> None:
    baseline = sorted(
        (row for row in baseline_rows if not row.get("warmup")), key=_sort_key
    )
    iasip = sorted((row for row in iasip_rows if not row.get("warmup")), key=_sort_key)
    assert baseline, "no baseline rows"
    assert iasip, "no IASIP rows"
    assert len(baseline) == len(iasip), (
        f"baseline row count {len(baseline)} != IASIP row count {len(iasip)}"
    )

    for base, overlap in zip(baseline, iasip, strict=True):
        base_prompt = base.get("b_prompt_token_ids")
        iasip_prompt = overlap.get("b_prompt_token_ids")
        if not allow_missing_prompt_ids:
            assert base_prompt is not None, "baseline prompt token IDs missing"
            assert iasip_prompt is not None, "IASIP prompt token IDs missing"
        if base_prompt is not None and iasip_prompt is not None:
            assert base_prompt == iasip_prompt, (
                f"prompt token IDs differ for repeat/index {_sort_key(base)[:2]}"
            )

        assert base.get("b_output_token_ids") == overlap.get("b_output_token_ids"), (
            f"B output token IDs differ for repeat/index {_sort_key(base)[:2]}"
        )
        assert not overlap.get("pre_final_output_seen"), (
            f"B emitted output before final for {overlap.get('request_id')}"
        )


def _validate_trace(trace_rows: list[dict[str, Any]], *, expect_abort: bool) -> None:
    by_request: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trace_rows:
        request_id = row.get("request_id")
        if request_id:
            by_request[request_id].append(row)
    assert by_request, "empty runtime trace"

    saw_abort_free = False
    for request_id, rows in by_request.items():
        for row in rows:
            if row.get("event") == "flashagents_request_free" and "ABORT" in str(
                row.get("status")
            ):
                saw_abort_free = True

        completed = [
            row for row in rows if row.get("event") == "flashagents_chunk_completed"
        ]
        if not completed:
            continue

        computed_values = [
            row.get("num_computed_tokens_after")
            for row in completed
            if row.get("num_computed_tokens_after") is not None
        ]
        assert computed_values == sorted(computed_values), (
            f"num_computed_tokens is not monotonic for {request_id}: "
            f"{computed_values}"
        )

        for row in completed:
            after = row.get("num_computed_tokens_after")
            prompt = row.get("num_prompt_tokens")
            if row.get("final") is False and after is not None and prompt is not None:
                assert after <= prompt - 1, (
                    f"non-final chunk computed through sampling boundary for "
                    f"{request_id}: computed={after}, prompt={prompt}"
                )
            before = row.get("num_computed_tokens_before")
            chunk_tokens = row.get("chunk_tokens")
            if before is not None and after is not None and chunk_tokens is not None:
                allowed_delta = int(chunk_tokens) + (2 if row.get("final") else 0)
                assert after - before <= allowed_delta, (
                    f"chunk appears to recompute old tokens for {request_id}: "
                    f"before={before}, after={after}, chunk={chunk_tokens}, "
                    f"final={row.get('final')}"
                )

        block_counts = [
            row.get("num_gpu_blocks")
            for row in rows
            if row.get("event") != "flashagents_request_free"
            and row.get("num_gpu_blocks") is not None
        ]
        finite_counts = [
            int(value)
            for value in block_counts
            if isinstance(value, int | float) and not math.isnan(value)
        ]
        assert finite_counts == sorted(finite_counts), (
            f"GPU block count decreased before free for {request_id}: {finite_counts}"
        )

        waiting_events = [
            row for row in rows if row.get("event") == "flashagents_waiting_input_enter"
        ]
        free_positions = [
            idx
            for idx, row in enumerate(rows)
            if row.get("event") == "flashagents_request_free"
        ]
        if waiting_events and free_positions:
            first_free = free_positions[0]
            last_final_completed = max(
                (
                    idx
                    for idx, row in enumerate(rows)
                    if row.get("event") == "flashagents_chunk_completed"
                    and row.get("final")
                ),
                default=-1,
            )
            assert first_free > last_final_completed, (
                f"request freed before final chunk completed for {request_id}"
            )

    if expect_abort:
        assert saw_abort_free, "expected an aborted request_free trace event"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate FlashAgents IASIP correctness"
    )
    parser.add_argument("--baseline-jsonl", default=None)
    parser.add_argument("--iasip-jsonl", default=None)
    parser.add_argument("--trace-jsonl", default=None)
    parser.add_argument("--trace-only", action="store_true")
    parser.add_argument("--allow-missing-prompt-ids", action="store_true")
    parser.add_argument("--expect-abort", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.trace_only:
        if args.baseline_jsonl is None or args.iasip_jsonl is None:
            raise ValueError("--baseline-jsonl and --iasip-jsonl are required")
        _validate_replay_rows(
            _read_jsonl(Path(args.baseline_jsonl)),
            _read_jsonl(Path(args.iasip_jsonl)),
            allow_missing_prompt_ids=args.allow_missing_prompt_ids,
        )
    if args.trace_jsonl:
        _validate_trace(
            _read_jsonl(Path(args.trace_jsonl)), expect_abort=args.expect_abort
        )
    print("FlashAgents IASIP correctness validation passed")


if __name__ == "__main__":
    main()
