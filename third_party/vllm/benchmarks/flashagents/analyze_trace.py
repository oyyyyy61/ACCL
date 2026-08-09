# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze an existing FlashAgents replay/trace pair without using a GPU."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _finite(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _median(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [
        value
        for value in (_finite(row.get(field)) for row in rows)
        if value is not None
    ]
    return statistics.median(values) if values else None


def analyze(replay_path: Path, trace_path: Path) -> dict[str, Any]:
    replays = {str(row["request_id"]): row for row in _read_jsonl(replay_path)}
    traces: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in _read_jsonl(trace_path):
        session_id = event.get("stream_session_id")
        if session_id in replays:
            traces[str(session_id)].append(event)

    runs: list[dict[str, Any]] = []
    step_samples: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for request_id, replay in replays.items():
        events = sorted(traces.get(request_id, []), key=lambda row: row["timestamp"])
        completed = [
            row
            for row in events
            if row.get("event") == "flashagents_chunk_completed"
        ]
        scheduled_by_seq = {
            int(row["chunk_seqno"]): row
            for row in events
            if row.get("event") == "flashagents_chunk_scheduled"
        }
        final_completed = next((row for row in completed if row.get("final")), None)
        if final_completed is None:
            continue
        final_enqueue = _finite(final_completed.get("chunk_enqueue_at"))
        final_received = _finite(replay.get("t_B_final_received_ms"))
        a_first = _finite(replay.get("t_A_first_ms"))
        a_done = _finite(replay.get("t_A_done_ms"))
        b_first = _finite(replay.get("t_B_first_ms"))
        if None in (final_enqueue, final_received, a_first, a_done, b_first):
            continue
        assert final_enqueue is not None
        assert final_received is not None
        assert a_first is not None
        assert a_done is not None
        assert b_first is not None

        computed_after: list[int] = []
        contiguous = True
        previous_after: int | None = None
        run_steps = []
        for completed_row in completed:
            seqno = int(completed_row["chunk_seqno"])
            scheduled = scheduled_by_seq[seqno]
            scheduled_at = float(scheduled["chunk_scheduled_at"])
            completed_at = float(completed_row["chunk_completed_at"])
            scheduled_ms = final_received + (scheduled_at - final_enqueue) * 1000.0
            completed_ms = final_received + (completed_at - final_enqueue) * 1000.0
            before = int(completed_row["num_computed_tokens_before"])
            after = int(completed_row["num_computed_tokens_after"])
            if previous_after is not None and before != previous_after:
                contiguous = False
            previous_after = after
            computed_after.append(after)
            step = {
                "seqno": seqno,
                "final": bool(completed_row.get("final")),
                "scheduled_ms": scheduled_ms,
                "completed_ms": completed_ms,
                "scheduled_tokens": int(scheduled.get("scheduled_tokens", 0)),
                "computed_before": before,
                "computed_after": after,
                "queue_ms": float(completed_row["scheduler_queue_ms"]),
                "gpu_window_ms": (completed_at - scheduled_at) * 1000.0,
                "fully_inside_a_window": (
                    scheduled_ms >= a_first and completed_ms <= a_done
                ),
            }
            run_steps.append(step)
            step_samples[seqno].append(step)

        final_step = run_steps[-1]
        recorded_overlap = sum(
            max(
                0.0,
                min(step["completed_ms"], a_done)
                - max(step["scheduled_ms"], a_first),
            )
            for step in run_steps
        )
        exposed = b_first - a_done
        handoff = final_received - a_done
        output_residual = (
            exposed
            - handoff
            - final_step["queue_ms"]
            - final_step["gpu_window_ms"]
        )
        hash_stable_while_waiting = True
        for seqno in range(2, len(run_steps) + 1):
            previous = next(row for row in completed if row["chunk_seqno"] == seqno - 1)
            current_enqueue = next(
                row
                for row in events
                if row.get("event") == "flashagents_chunk_enqueue"
                and row.get("chunk_seqno") == seqno
            )
            if previous.get("gpu_block_ids_hash") != current_enqueue.get(
                "gpu_block_ids_hash"
            ):
                hash_stable_while_waiting = False
        runs.append(
            {
                "request_id": request_id,
                "steps": run_steps,
                "computed_monotonic": computed_after == sorted(computed_after),
                "computed_ranges_contiguous": contiguous,
                "hash_stable_while_waiting": hash_stable_while_waiting,
                "client_exposed_ms": exposed,
                "recorded_overlap_ms": recorded_overlap,
                "handoff_to_final_ack_ms": handoff,
                "final_queue_ms": final_step["queue_ms"],
                "final_gpu_window_ms": final_step["gpu_window_ms"],
                "output_residual_ms": output_residual,
                "final_scheduled_tokens": final_step["scheduled_tokens"],
            }
        )

    step_summary = []
    for seqno, samples in sorted(step_samples.items()):
        step_summary.append(
            {
                "seqno": seqno,
                "samples": len(samples),
                "scheduled_ms_median": _median(samples, "scheduled_ms"),
                "completed_ms_median": _median(samples, "completed_ms"),
                "scheduled_tokens_median": _median(samples, "scheduled_tokens"),
                "computed_before_median": _median(samples, "computed_before"),
                "computed_after_median": _median(samples, "computed_after"),
                "queue_ms_median": _median(samples, "queue_ms"),
                "gpu_window_ms_median": _median(samples, "gpu_window_ms"),
                "inside_a_window_count": sum(
                    bool(sample["fully_inside_a_window"]) for sample in samples
                ),
            }
        )
    return {
        "formal_runs": len(runs),
        "recorded_steps_per_run": sorted({len(run["steps"]) for run in runs}),
        "step_summary": step_summary,
        "all_computed_monotonic": all(run["computed_monotonic"] for run in runs),
        "all_computed_ranges_contiguous": all(
            run["computed_ranges_contiguous"] for run in runs
        ),
        "all_hashes_stable_while_waiting": all(
            run["hash_stable_while_waiting"] for run in runs
        ),
        "breakdown_medians_ms": {
            field: _median(runs, field)
            for field in (
                "client_exposed_ms",
                "recorded_overlap_ms",
                "handoff_to_final_ack_ms",
                "final_queue_ms",
                "final_gpu_window_ms",
                "output_residual_ms",
                "final_scheduled_tokens",
            )
        },
    }


def _fmt(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.3f}"


def render_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 first-group timeline",
        "",
        f"Formal runs analyzed: {analysis['formal_runs']}.",
        "",
        "| recorded step | scheduled from replay start (ms) | completed (ms) | scheduled tokens | computed before -> after | queue (ms) | GPU window (ms) | fully inside A window |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["step_summary"]:
        lines.append(
            "| {seqno} | {scheduled} | {completed} | {tokens} | {before} -> "
            "{after} | {queue} | {gpu} | {inside}/{samples} |".format(
                seqno=row["seqno"],
                scheduled=_fmt(row["scheduled_ms_median"]),
                completed=_fmt(row["completed_ms_median"]),
                tokens=_fmt(row["scheduled_tokens_median"]),
                before=_fmt(row["computed_before_median"]),
                after=_fmt(row["computed_after_median"]),
                queue=_fmt(row["queue_ms_median"]),
                gpu=_fmt(row["gpu_window_ms_median"]),
                inside=row["inside_a_window_count"],
                samples=row["samples"],
            )
        )
    breakdown = analysis["breakdown_medians_ms"]
    lines.extend(
        (
            "",
            "## Findings",
            "",
            f"- Computed tokens monotonic: {analysis['all_computed_monotonic']}.",
            "- Scheduled computed ranges contiguous: "
            f"{analysis['all_computed_ranges_contiguous']}.",
            "- Whole block-table hash stable during each WAITING_INPUT interval: "
            f"{analysis['all_hashes_stable_while_waiting']}.",
            "- The old trace records three appended-chunk steps. The initial 128-token "
            "static-prefix step is implied by the first WAITING_INPUT event at 127 "
            "computed tokens and was not traced by that schema.",
            "- The final step schedules 129 prompt positions: 128 final chunk tokens "
            "plus the one deliberately retained tail token.",
            "- The final completion value 513 includes the first sampled decode token; "
            "prompt prefill itself ends at position 512. Contiguous scheduled ranges "
            "show no repeated prompt prefill.",
            "- Recorded overlap lower bound (the two traced non-final GPU windows): "
            f"{_fmt(breakdown['recorded_overlap_ms'])} ms. The untraced initial "
            "static-prefix step would increase this value.",
            "- Whole-table hashes cannot prove that every older block ID remains the "
            "prefix after allocation. The new runtime schema adds a retained-prefix hash.",
            "",
            "## Final exposed prefill breakdown",
            "",
            f"- Client-observed exposed interval: {_fmt(breakdown['client_exposed_ms'])} ms.",
            "- A_done to final-update acknowledgement: "
            f"{_fmt(breakdown['handoff_to_final_ack_ms'])} ms.",
            f"- Final scheduler queue: {_fmt(breakdown['final_queue_ms'])} ms.",
            f"- Final scheduled-to-completed window: {_fmt(breakdown['final_gpu_window_ms'])} ms.",
            f"- Additive residual: {_fmt(breakdown['output_residual_ms'])} ms.",
            "",
            "The old client trace uses a monotonic clock while Scheduler events use wall "
            "time and has no shared start timestamp. The additive split aligns final "
            "enqueue to the client final-update acknowledgement, so message transport and "
            "output processing cannot be separated exactly from this dataset.",
        )
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(args.replay, args.trace)
    markdown = render_markdown(result)
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")
    if args.json_output:
        args.json_output.write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
