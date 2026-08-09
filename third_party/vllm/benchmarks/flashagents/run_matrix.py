# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run FlashAgents capture/replay benchmark matrix on one GPU."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class BenchmarkCommandError(RuntimeError):
    def __init__(self, cmd: list[str], returncode: int, output: str):
        self.cmd = cmd
        self.returncode = returncode
        self.output = output
        super().__init__(f"command exited with status {returncode}: {' '.join(cmd)}")


def _split_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _split_floats(value: str) -> list[float | None]:
    if not value:
        return [None]
    return [float(item) for item in value.split(",") if item]


def _common_engine_args(args: argparse.Namespace) -> list[str]:
    common = [
        "--model",
        args.model,
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
    ]
    if args.enforce_eager:
        common.append("--enforce-eager")
    if args.disable_log_stats:
        common.append("--disable-log-stats")
    if args.ignore_eos:
        common.append("--ignore-eos")
    return common + args.extra_arg


def _run(
    cmd: list[str],
    dry_run: bool,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
) -> None:
    print(" ".join(cmd), flush=True)
    if dry_run:
        return
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                cmd,
                check=False,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        output = log_path.read_text(encoding="utf-8", errors="replace")
    else:
        result = subprocess.run(
            cmd,
            check=False,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output = result.stdout
    if result.returncode:
        raise BenchmarkCommandError(cmd, result.returncode, output)


def _model_slug(model: str) -> str:
    name = Path(model.rstrip("/")).name or model
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name)


def _config_id(
    model: str,
    chunk_size: int,
    upstream_tokens: int,
    prefix_tokens: int,
    concurrency: int,
    tps_label: str,
    mode: str,
) -> str:
    return "_".join(
        (
            _model_slug(model),
            f"chunk{chunk_size}",
            f"upstream{upstream_tokens}",
            f"prefix{prefix_tokens}",
            f"concurrency{concurrency}",
            f"tps{tps_label}",
            mode,
        )
    )


def _apply_preset(args: argparse.Namespace) -> None:
    if args.preset == "slim":
        args.chunk_sizes = "128,256,512"
        args.upstream_tokens = "512"
        args.downstream_prefix_tokens = "2000"
        args.concurrency = "1"
        args.upstream_tps = "50"
    elif args.preset == "full108":
        args.chunk_sizes = "128,256,512"
        args.upstream_tokens = "512,1024,2048"
        args.downstream_prefix_tokens = "0,1000,2000"
        args.concurrency = "1,2,4,8"
        args.upstream_tps = "50"


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _source_revision() -> str:
    digest = hashlib.sha256()
    digest.update((_git_commit() or "unknown").encode())
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--no-ext-diff",
            "--binary",
            "HEAD",
            "--",
            "benchmarks/flashagents",
            "vllm/v1",
            "tests/v1",
            "tests/benchmarks",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    digest.update(diff.stdout)
    untracked = subprocess.run(
        [
            "git",
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "benchmarks/flashagents",
            "vllm/v1",
            "tests/v1",
            "tests/benchmarks",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    for name in sorted(untracked.stdout.splitlines()):
        path = Path(name)
        if path.suffix == ".py" and path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def _capture_fingerprint(
    args: argparse.Namespace,
    chunk_size: int,
    upstream_tokens: int,
    source_revision: str,
) -> str:
    return _fingerprint(
        {
            "schema": 2,
            "source_revision": source_revision,
            "model": str(Path(args.model).expanduser().resolve()),
            "chunk_size": chunk_size,
            "upstream_tokens": upstream_tokens,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "ignore_eos": args.ignore_eos,
            "extra_arg": args.extra_arg,
        }
    )


def _experiment_fingerprint(
    args: argparse.Namespace,
    *,
    capture_fingerprint: str,
    prefix_tokens: int,
    concurrency: int,
    tps_label: str,
    modes: list[str],
    source_revision: str,
) -> str:
    return _fingerprint(
        {
            "schema": 2,
            "source_revision": source_revision,
            "capture_fingerprint": capture_fingerprint,
            "model": str(Path(args.model).expanduser().resolve()),
            "prefix_tokens": prefix_tokens,
            "concurrency": concurrency,
            "upstream_tps": tps_label,
            "modes": sorted(modes),
            "b_max_tokens": args.b_max_tokens,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "disable_log_stats": args.disable_log_stats,
            "ignore_eos": args.ignore_eos,
            "randomize_order": args.randomize_order,
            "random_seed": args.random_seed,
            "trace_runtime": args.trace_runtime,
            "validate_correctness": args.validate_correctness,
            "live_agent_a": args.live_agent_a,
            "extra_arg": args.extra_arg,
        }
    )


def _write_run_metadata(root: Path, args: argparse.Namespace) -> None:
    metadata = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model": args.model,
        "arguments": vars(args),
        "environment": {
            key: value
            for key, value in os.environ.items()
            if key == "CUDA_VISIBLE_DEVICES" or key.startswith("VLLM_")
        },
        "platform": platform.platform(),
        "python": sys.version,
    }
    (root / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (root / "run_metadata_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(metadata, sort_keys=True) + "\n")


def _atomic_write_csv(
    path: Path, rows: list[dict[str, Any]], fieldnames: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _append_failed_config(path: Path, row: dict[str, Any]) -> None:
    row = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        **row,
    }
    existing: list[dict[str, Any]] = []
    fieldnames: list[str] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            existing = list(reader)
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)
    _atomic_write_csv(path, [*existing, row], fieldnames)


def _failure_reason(error: BenchmarkCommandError) -> str:
    output = error.output.lower()
    if "out of memory" in output or "cuda oom" in output:
        return "oom"
    return f"process_exit_{error.returncode}"


def _write_status(run_dir: Path, payload: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        **payload,
    }
    (run_dir / "status.json").write_text(
        json.dumps(status, indent=2, sort_keys=True), encoding="utf-8"
    )


def _append_summary_rows(
    summary_path: Path,
    rows: list[dict[str, Any]],
    context: dict[str, Any],
) -> None:
    if not rows:
        return
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    enriched = [{**context, **row} for row in rows]
    existing_rows: list[dict[str, Any]] = []
    fieldnames: list[str] = []
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames.extend(reader.fieldnames or [])
            existing_rows = list(reader)
    for row in enriched:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    _atomic_write_csv(summary_path, [*existing_rows, *enriched], fieldnames)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _complete_repeats(
    path: Path,
    expected_repeats: int,
    concurrency: int,
    *,
    require_prompt_tokens: bool = False,
    experiment_fingerprint: str | None = None,
) -> set[int]:
    rows = _read_jsonl(path)
    by_repeat: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if (
            experiment_fingerprint is not None
            and row.get("experiment_fingerprint") != experiment_fingerprint
        ):
            continue
        try:
            repeat = int(row["repeat"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= repeat < expected_repeats:
            by_repeat.setdefault(repeat, []).append(row)
    complete = {
        repeat
        for repeat, repeat_rows in by_repeat.items()
        if len(repeat_rows) == concurrency
        and len(
            {
                str(row.get("config_id") or row.get("request_id") or "")
                for row in repeat_rows
            }
        )
        == concurrency
        and (
            not require_prompt_tokens
            or all(row.get("b_prompt_token_ids") is not None for row in repeat_rows)
        )
    }
    retained = [row for repeat in sorted(complete) for row in by_repeat[repeat]]
    if path.exists() and retained != rows:
        _write_jsonl(path, retained)
    return complete


def _build_mode_schedule(
    modes: list[str],
    warmup_repeats: int,
    repeats: int,
    *,
    randomize: bool,
    seed: str,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    schedule: list[dict[str, Any]] = []
    for warmup, count in ((True, warmup_repeats), (False, repeats)):
        for repeat in range(count):
            order = list(modes)
            if randomize:
                rng.shuffle(order)
            schedule.extend(
                {"mode": mode, "warmup": warmup, "repeat": repeat}
                for mode in order
            )
    return schedule


def _trace_metrics_by_request(trace_path: Path) -> dict[str, dict[str, Any]]:
    if not trace_path.exists():
        return {}
    rows = _read_jsonl(trace_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        request_id = row.get("request_id")
        if request_id:
            grouped.setdefault(request_id, []).append(row)

    result: dict[str, dict[str, Any]] = {}
    for request_id, request_rows in grouped.items():
        completed = [
            row
            for row in request_rows
            if row.get("event") == "flashagents_chunk_completed"
        ]
        scheduled = [
            row
            for row in request_rows
            if row.get("event") == "flashagents_chunk_scheduled"
        ]
        completed_steps = [
            row
            for row in request_rows
            if row.get("event") == "flashagents_prefill_step_completed"
        ]
        queue_values = [
            value
            for value in (_as_float(row.get("scheduler_queue_ms")) for row in completed)
            if value is not None
        ]
        prefill_windows = []
        window_rows = completed_steps or completed
        for row in window_rows:
            scheduled_at = _as_float(
                row.get("step_scheduled_at", row.get("chunk_scheduled_at"))
            )
            completed_at = _as_float(
                row.get("step_completed_at", row.get("chunk_completed_at"))
            )
            if scheduled_at is not None and completed_at is not None:
                prefill_windows.append((completed_at - scheduled_at) * 1000.0)
        final_exposed = [
            value
            for value in (
                _as_float(row.get("final_exposed_prefill_ms")) for row in completed
            )
            if value is not None
        ]
        block_counts = [
            int(value)
            for value in (
                _as_float(row.get("num_gpu_blocks")) for row in request_rows
            )
            if value is not None
        ]
        metrics = {
            "scheduler_queue_ms": sum(queue_values) if queue_values else None,
            "gpu_steps": len(completed_steps) if completed_steps else len(scheduled),
            "prefill_gpu_time_ms": sum(prefill_windows) if prefill_windows else None,
            "kv_cache_peak_blocks": max(block_counts) if block_counts else None,
            "final_exposed_prefill_ms_trace": (
                final_exposed[-1] if final_exposed else None
            ),
            "_prefill_windows": [
                (scheduled_at, completed_at)
                for row in window_rows
                if (
                    scheduled_at := _as_float(
                        row.get("step_scheduled_at", row.get("chunk_scheduled_at"))
                    )
                )
                is not None
                and (
                    completed_at := _as_float(
                        row.get("step_completed_at", row.get("chunk_completed_at"))
                    )
                )
                is not None
            ],
            "_trace_origin": next(
                (
                    _as_float(row.get("chunk_enqueue_at"))
                    for row in request_rows
                    if row.get("event") == "flashagents_chunk_enqueue"
                    and row.get("source") == "static_prefix"
                ),
                None,
            ),
        }
        result[request_id] = metrics
        if session_id := next(
            (
                row.get("stream_session_id")
                for row in request_rows
                if row.get("stream_session_id")
            ),
            None,
        ):
            result[str(session_id)] = metrics
        if match := re.match(r"^(.*)-[0-9a-f]{8}$", request_id):
            result[match.group(1)] = metrics
    return result


def _enrich_rows_with_trace(
    rows: list[dict[str, Any]], trace_path: Path
) -> list[dict[str, Any]]:
    trace_metrics = _trace_metrics_by_request(trace_path)
    if not trace_metrics:
        return rows
    enriched = []
    for row in rows:
        metrics = dict(trace_metrics.get(str(row.get("request_id", "")), {}))
        windows = metrics.pop("_prefill_windows", [])
        origin = metrics.pop("_trace_origin", None)
        session_created_ms = _as_float(row.get("t_B_session_created_ms"))
        a_done_ms = _as_float(row.get("t_A_done_ms"))
        benchmark_start = _as_float(row.get("benchmark_start_time_s"))
        if benchmark_start is not None and a_done_ms is not None:
            overlap_ms = 0.0
            for scheduled_at, completed_at in windows:
                start_ms = (scheduled_at - benchmark_start) * 1000.0
                end_ms = (completed_at - benchmark_start) * 1000.0
                overlap_ms += max(0.0, min(end_ms, a_done_ms) - max(start_ms, 0.0))
            metrics["actual_overlap_ms"] = overlap_ms
        elif (
            origin is not None
            and session_created_ms is not None
            and a_done_ms is not None
        ):
            overlap_ms = 0.0
            for scheduled_at, completed_at in windows:
                start_ms = session_created_ms + (scheduled_at - origin) * 1000.0
                end_ms = session_created_ms + (completed_at - origin) * 1000.0
                overlap_ms += max(0.0, min(end_ms, a_done_ms) - max(start_ms, 0.0))
            metrics["actual_overlap_ms"] = overlap_ms
        enriched.append({**row, **metrics})
    return enriched


GROUP_FIELDS = [
    "experiment_fingerprint",
    "matrix_mode",
    "matrix_chunk_size",
    "matrix_upstream_tokens",
    "matrix_upstream_tps",
    "matrix_prefix_tokens",
    "matrix_concurrency",
]


def _completed_summary_counts(summary_path: Path) -> dict[tuple[str, ...], int]:
    if not summary_path.exists():
        return {}
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        counts: dict[tuple[str, ...], int] = {}
        for row in rows:
            key = tuple(str(row.get(field, "")) for field in GROUP_FIELDS)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _remove_summary_group(summary_path: Path, key: tuple[str, ...]) -> None:
    if not summary_path.exists():
        return
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = [
            row
            for row in reader
            if tuple(str(row.get(field, "")) for field in GROUP_FIELDS) != key
        ]
    _atomic_write_csv(summary_path, rows, list(fieldnames))


TRACE_SUMMARY_FIELDS = [
    "scheduler_queue_ms",
    "gpu_steps",
    "prefill_gpu_time_ms",
    "kv_cache_peak_blocks",
    "final_exposed_prefill_ms_trace",
]


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _p95(values: list[float]) -> float:
    if not values:
        return float("nan")
    items = sorted(values)
    index = max(0, int(0.95 * len(items) + 0.999999) - 1)
    return items[index]


def _write_aggregate_summary(summary_path: Path, aggregate_path: Path) -> None:
    if not summary_path.exists():
        return
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    group_fields = GROUP_FIELDS
    for row in rows:
        key = tuple(str(row.get(field, "")) for field in group_fields)
        groups.setdefault(key, []).append(row)

    metric_fields = [
        "transition_ms",
        "e2e_latency_ms",
        "target_a_tpot_ms",
        "a_tpot_ms",
        "synthetic_a_overlap_window_ms",
        "actual_overlap_ms",
        "exposed_prefill_after_A_done_ms",
        *TRACE_SUMMARY_FIELDS,
    ]
    aggregate_rows: list[dict[str, Any]] = []
    for key, group_rows in sorted(groups.items()):
        row = dict(zip(group_fields, key, strict=True))
        row["samples"] = len(group_rows)
        for field in metric_fields:
            values = [
                parsed
                for parsed in (_as_float(item.get(field)) for item in group_rows)
                if parsed is not None
            ]
            if not values:
                continue
            row[f"{field}_median"] = statistics.median(values)
            row[f"{field}_p95"] = _p95(values)
            row[f"{field}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate_rows.append(row)

    if not aggregate_rows:
        return
    aggregate_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in aggregate_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with aggregate_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FlashAgents Phase 0/1 matrix")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--preset", choices=("custom", "slim", "full108"), default="custom"
    )
    parser.add_argument("--modes", default="baseline,iasip")
    parser.add_argument("--chunk-sizes", default="128,256,512")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--upstream-tokens", default="512,1024,2048")
    parser.add_argument("--upstream-tps", default="20,50,100")
    parser.add_argument("--downstream-prefix-tokens", default="0,1000,2000")
    parser.add_argument("--b-max-tokens", type=int, default=128)
    parser.add_argument("--warmup-repeats", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-log-stats", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument(
        "--reuse-captures", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--randomize-order", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--trace-runtime", action="store_true")
    parser.add_argument("--live-agent-a", action="store_true")
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--validate-correctness", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra-arg", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _apply_preset(args)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "summary.csv"
    aggregate_path = root / "aggregate.csv"
    failed_path = root / "failed_configs.csv"
    git_commit = _git_commit()
    if summary_path.exists() and not args.dry_run and not args.resume:
        summary_path.unlink()
    if aggregate_path.exists() and not args.dry_run and not args.resume:
        aggregate_path.unlink()
    if failed_path.exists() and not args.dry_run and not args.resume:
        failed_path.unlink()
    if not args.dry_run:
        _write_run_metadata(root, args)
        if not failed_path.exists():
            with failed_path.open("w", encoding="utf-8", newline="") as f:
                csv.DictWriter(
                    f,
                    fieldnames=("timestamp", "config_id", "stage", "reason"),
                ).writeheader()

    common = _common_engine_args(args)
    modes = [mode for mode in args.modes.split(",") if mode]
    if args.validate_correctness and not {"baseline", "iasip"}.issubset(modes):
        raise ValueError(
            "--validate-correctness requires --modes to include baseline and iasip"
        )
    upstream_tps_values = (
        [None] if args.live_agent_a else _split_floats(args.upstream_tps)
    )
    completed_counts = _completed_summary_counts(summary_path) if args.resume else {}
    source_revision = _source_revision()

    for chunk_size in _split_ints(args.chunk_sizes):
        for upstream_tokens in _split_ints(args.upstream_tokens):
            capture_dir = (
                root
                / "captures"
                / f"chunk={chunk_size}"
                / f"upstream={upstream_tokens}"
            )
            capture_path = capture_dir / "capture.json"
            capture_meta_path = capture_dir / "capture.meta.json"
            capture_fingerprint = _capture_fingerprint(
                args, chunk_size, upstream_tokens, source_revision
            )
            capture_reusable = False
            if (
                args.reuse_captures
                and capture_path.exists()
                and capture_meta_path.exists()
            ):
                try:
                    capture_meta = json.loads(
                        capture_meta_path.read_text(encoding="utf-8")
                    )
                    capture_reusable = (
                        capture_meta.get("capture_fingerprint")
                        == capture_fingerprint
                    )
                except (OSError, json.JSONDecodeError):
                    capture_reusable = False
            if not capture_reusable:
                capture_cmd = [
                    sys.executable,
                    "benchmarks/flashagents/capture_upstream.py",
                    *common,
                    "--chunk-size",
                    str(chunk_size),
                    "--max-tokens",
                    str(upstream_tokens),
                    "--output",
                    str(capture_path),
                ]
                try:
                    _run(
                        capture_cmd,
                        args.dry_run,
                        log_path=capture_dir / "capture.log",
                    )
                except BenchmarkCommandError as error:
                    if not args.dry_run:
                        _append_failed_config(
                            failed_path,
                            {
                                "config_id": (
                                    f"capture_{_model_slug(args.model)}_"
                                    f"chunk{chunk_size}_upstream{upstream_tokens}"
                                ),
                                "stage": "capture",
                                "reason": _failure_reason(error),
                                "returncode": error.returncode,
                                "command": " ".join(error.cmd),
                                "error_tail": error.output[-2000:],
                            },
                        )
                    print(f"capture failed; continuing: {error}", flush=True)
                    continue
                if not args.dry_run:
                    capture_meta_path.write_text(
                        json.dumps(
                            {
                                "capture_fingerprint": capture_fingerprint,
                                "model": str(Path(args.model).expanduser().resolve()),
                                "source_revision": source_revision,
                                "chunk_size": chunk_size,
                                "upstream_tokens": upstream_tokens,
                            },
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )

            for upstream_tps in upstream_tps_values:
                tps_label = (
                    "live"
                    if args.live_agent_a
                    else "captured"
                    if upstream_tps is None
                    else f"{upstream_tps:g}"
                )
                for prefix_tokens in _split_ints(args.downstream_prefix_tokens):
                    for concurrency in _split_ints(args.concurrency):
                        experiment_fingerprint = _experiment_fingerprint(
                            args,
                            capture_fingerprint=capture_fingerprint,
                            prefix_tokens=prefix_tokens,
                            concurrency=concurrency,
                            tps_label=tps_label,
                            modes=modes,
                            source_revision=source_revision,
                        )
                        mode_states: dict[str, dict[str, Any]] = {}
                        for mode in modes:
                            run_dir = (
                                root
                                / f"mode={mode}"
                                / f"chunk={chunk_size}"
                                / f"upstream={upstream_tokens}"
                                / f"tps={tps_label}"
                                / f"prefix={prefix_tokens}"
                                / f"concurrency={concurrency}"
                            )
                            replay_path = run_dir / "replay.jsonl"
                            warmup_path = run_dir / "warmup.jsonl"
                            trace_path = run_dir / "runtime_trace.jsonl"
                            config_id = _config_id(
                                args.model,
                                chunk_size,
                                upstream_tokens,
                                prefix_tokens,
                                concurrency,
                                tps_label,
                                mode,
                            ) + f"_{experiment_fingerprint}"
                            context = {
                                "experiment_fingerprint": experiment_fingerprint,
                                "source_revision": source_revision,
                                "config_id_base": config_id,
                                "run_dir": str(run_dir),
                                "git_commit": git_commit,
                                "model": args.model,
                                "matrix_mode": mode,
                                "matrix_chunk_size": chunk_size,
                                "matrix_upstream_tokens": upstream_tokens,
                                "matrix_upstream_tps": tps_label,
                                "matrix_prefix_tokens": prefix_tokens,
                                "matrix_concurrency": concurrency,
                            }
                            summary_key = tuple(
                                str(context[field]) for field in GROUP_FIELDS
                            )
                            if not args.resume and not args.dry_run:
                                for path in (replay_path, warmup_path, trace_path):
                                    if path.exists():
                                        path.unlink()
                            formal_complete = (
                                _complete_repeats(
                                    replay_path,
                                    args.repeats,
                                    concurrency,
                                    require_prompt_tokens=args.validate_correctness,
                                    experiment_fingerprint=experiment_fingerprint,
                                )
                                if args.resume
                                else set()
                            )
                            warmup_complete = (
                                _complete_repeats(
                                    warmup_path,
                                    args.warmup_repeats,
                                    concurrency,
                                    require_prompt_tokens=args.validate_correctness,
                                    experiment_fingerprint=experiment_fingerprint,
                                )
                                if args.resume
                                else set()
                            )
                            if (
                                args.trace_runtime
                                and mode == "iasip"
                                and not trace_path.exists()
                            ):
                                formal_complete.clear()
                                warmup_complete.clear()
                            mode_states[mode] = {
                                "run_dir": run_dir,
                                "replay_path": replay_path,
                                "warmup_path": warmup_path,
                                "trace_path": trace_path,
                                "config_id": config_id,
                                "context": context,
                                "summary_key": summary_key,
                                "formal_complete": formal_complete,
                                "warmup_complete": warmup_complete,
                            }
                            if not args.dry_run:
                                run_dir.mkdir(parents=True, exist_ok=True)

                        full_schedule = _build_mode_schedule(
                            modes,
                            args.warmup_repeats,
                            args.repeats,
                            randomize=args.randomize_order,
                            seed=f"{args.random_seed}:{experiment_fingerprint}",
                        )
                        missing_schedule = [
                            item
                            for item in full_schedule
                            if int(item["repeat"])
                            not in mode_states[str(item["mode"])][
                                "warmup_complete"
                                if item["warmup"]
                                else "formal_complete"
                            ]
                        ]
                        pair_dir = root / "execution_plans" / experiment_fingerprint
                        schedule_path = pair_dir / "missing_schedule.json"
                        if not args.dry_run:
                            pair_dir.mkdir(parents=True, exist_ok=True)
                            (pair_dir / "full_schedule.json").write_text(
                                json.dumps(full_schedule, indent=2), encoding="utf-8"
                            )

                        run_error: BenchmarkCommandError | None = None
                        if missing_schedule:
                            attempt_id = uuid.uuid4().hex[:8]
                            if not args.dry_run:
                                schedule_path.write_text(
                                    json.dumps(missing_schedule, indent=2),
                                    encoding="utf-8",
                                )
                            baseline_state = mode_states.get("baseline")
                            iasip_state = mode_states.get("iasip")
                            default_state = next(iter(mode_states.values()))
                            cmd = [
                                sys.executable,
                                "benchmarks/flashagents/replay_upstream.py",
                                *common,
                                "--capture",
                                str(capture_path),
                                "--schedule-json",
                                str(schedule_path),
                                "--attempt-id",
                                attempt_id,
                                "--experiment-fingerprint",
                                experiment_fingerprint,
                                "--downstream-prefix-tokens",
                                str(prefix_tokens),
                                "--concurrency",
                                str(concurrency),
                                "--b-max-tokens",
                                str(args.b_max_tokens),
                                "--output",
                                str(default_state["replay_path"]),
                                "--warmup-output",
                                str(default_state["warmup_path"]),
                            ]
                            if baseline_state:
                                cmd.extend(
                                    [
                                        "--baseline-output",
                                        str(baseline_state["replay_path"]),
                                        "--baseline-warmup-output",
                                        str(baseline_state["warmup_path"]),
                                        "--baseline-config-id",
                                        baseline_state["config_id"],
                                    ]
                                )
                            if iasip_state:
                                cmd.extend(
                                    [
                                        "--iasip-output",
                                        str(iasip_state["replay_path"]),
                                        "--iasip-warmup-output",
                                        str(iasip_state["warmup_path"]),
                                        "--iasip-config-id",
                                        iasip_state["config_id"],
                                    ]
                                )
                            if args.validate_correctness:
                                cmd.append("--record-prompt-token-ids")
                            if args.live_agent_a:
                                cmd.append("--live-agent-a")
                            if upstream_tps is not None:
                                cmd.extend(["--upstream-tps", str(upstream_tps)])
                            env = None
                            if args.trace_runtime and iasip_state:
                                env = os.environ.copy()
                                env["VLLM_FLASHAGENTS_TRACE_PATH"] = str(
                                    iasip_state["trace_path"]
                                )
                            try:
                                _run(
                                    cmd,
                                    args.dry_run,
                                    env=env,
                                    log_path=pair_dir / f"attempt-{attempt_id}.log",
                                )
                            except BenchmarkCommandError as error:
                                run_error = error
                                if not args.dry_run:
                                    _append_failed_config(
                                        failed_path,
                                        {
                                            "experiment_fingerprint": (
                                                experiment_fingerprint
                                            ),
                                            "config_id": (
                                                f"experiment_{experiment_fingerprint}"
                                            ),
                                            "stage": "replay",
                                            "reason": _failure_reason(error),
                                            "returncode": error.returncode,
                                            "command": " ".join(error.cmd),
                                            "error_tail": error.output[-2000:],
                                        },
                                    )
                                print(
                                    "experiment attempt failed; preserving completed "
                                    f"samples: {experiment_fingerprint}",
                                    flush=True,
                                )
                        else:
                            print(
                                f"resume: all samples present {experiment_fingerprint}",
                                flush=True,
                            )

                        if not args.dry_run:
                            for mode, state in mode_states.items():
                                rows = _read_jsonl(state["replay_path"])
                                expected_rows = args.repeats * concurrency
                                complete = len(rows) == expected_rows
                                if complete and mode == "iasip":
                                    rows = _enrich_rows_with_trace(
                                        rows, state["trace_path"]
                                    )
                                for row in rows:
                                    for field in TRACE_SUMMARY_FIELDS:
                                        row.setdefault(field, None)
                                if complete:
                                    _remove_summary_group(
                                        summary_path, state["summary_key"]
                                    )
                                    _append_summary_rows(
                                        summary_path, rows, state["context"]
                                    )
                                    completed_counts[state["summary_key"]] = len(rows)
                                _write_status(
                                    state["run_dir"],
                                    {
                                        "config_id": state["config_id"],
                                        "experiment_fingerprint": (
                                            experiment_fingerprint
                                        ),
                                        "status": (
                                            "success" if complete else "failed"
                                        ),
                                        "formal_samples": len(rows),
                                        "warmup_samples": len(
                                            _read_jsonl(state["warmup_path"])
                                        ),
                                        "expected_formal_samples": expected_rows,
                                        "attempt_failed": run_error is not None,
                                    },
                                )

                        if args.validate_correctness:
                            baseline_dir = (
                                root
                                / "mode=baseline"
                                / f"chunk={chunk_size}"
                                / f"upstream={upstream_tokens}"
                                / f"tps={tps_label}"
                                / f"prefix={prefix_tokens}"
                                / f"concurrency={concurrency}"
                            )
                            iasip_dir = (
                                root
                                / "mode=iasip"
                                / f"chunk={chunk_size}"
                                / f"upstream={upstream_tokens}"
                                / f"tps={tps_label}"
                                / f"prefix={prefix_tokens}"
                                / f"concurrency={concurrency}"
                            )
                            validate_cmd = [
                                sys.executable,
                                "benchmarks/flashagents/validate_correctness.py",
                                "--baseline-jsonl",
                                str(baseline_dir / "replay.jsonl"),
                                "--iasip-jsonl",
                                str(iasip_dir / "replay.jsonl"),
                            ]
                            if args.trace_runtime:
                                validate_cmd.extend(
                                    [
                                        "--trace-jsonl",
                                        str(iasip_dir / "runtime_trace.jsonl"),
                                    ]
                                )
                            try:
                                _run(
                                    validate_cmd,
                                    args.dry_run,
                                    log_path=iasip_dir / "validation.log",
                                )
                            except BenchmarkCommandError as error:
                                if not args.dry_run:
                                    _append_failed_config(
                                        failed_path,
                                        {
                                            "config_id": (
                                                f"validation_chunk{chunk_size}_"
                                                f"upstream{upstream_tokens}_"
                                                f"prefix{prefix_tokens}_"
                                                f"concurrency{concurrency}_"
                                                f"tps{tps_label}"
                                            ),
                                            "stage": "validation",
                                            "reason": _failure_reason(error),
                                            "returncode": error.returncode,
                                            "command": " ".join(error.cmd),
                                            "error_tail": error.output[-2000:],
                                        },
                                    )
                                print(
                                    "correctness validation failed; continuing",
                                    flush=True,
                                )

    if not args.dry_run:
        from benchmarks.flashagents.report_results import build_report

        build_report(summary_path, root)
    print(f"summary: {summary_path}")
    print(f"aggregate: {aggregate_path}")
    print(f"failed_configs: {failed_path}")


if __name__ == "__main__":
    main()
