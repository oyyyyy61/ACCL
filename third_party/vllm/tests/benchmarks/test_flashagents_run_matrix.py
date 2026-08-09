# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import csv
import json
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.flashagents.replay_upstream import (
    _collect_live_a,
    _live_a_tpot_ms,
    _run_live_iasip,
)
from benchmarks.flashagents.report_results import (
    aggregate_rows,
    build_report,
    comparison_rows,
    finite_float,
    p95,
)
from benchmarks.flashagents.run_matrix import (
    BenchmarkCommandError,
    _append_failed_config,
    _append_summary_rows,
    _apply_preset,
    _build_mode_schedule,
    _capture_fingerprint,
    _complete_repeats,
    _completed_summary_counts,
    _config_id,
    _enrich_rows_with_trace,
    _failure_reason,
    _remove_summary_group,
)


def test_trace_metrics_include_static_prefix_and_actual_overlap(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    rows = [
        {
            "event": "flashagents_chunk_enqueue",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "chunk_seqno": 0,
            "chunk_enqueue_at": 100.0,
            "source": "static_prefix",
        },
        {
            "event": "flashagents_chunk_scheduled",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "chunk_scheduled_at": 100.01,
        },
        {
            "event": "flashagents_chunk_completed",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "chunk_scheduled_at": 100.01,
            "chunk_completed_at": 100.03,
            "scheduler_queue_ms": 10.0,
            "num_gpu_blocks": 4,
        },
        {
            "event": "flashagents_prefill_step_completed",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "step_scheduled_at": 100.01,
            "step_completed_at": 100.02,
        },
        {
            "event": "flashagents_chunk_scheduled",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "chunk_scheduled_at": 100.08,
        },
        {
            "event": "flashagents_chunk_completed",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "chunk_scheduled_at": 100.08,
            "chunk_completed_at": 100.12,
            "scheduler_queue_ms": 2.0,
            "num_gpu_blocks": 8,
        },
        {
            "event": "flashagents_prefill_step_completed",
            "request_id": "request-internal",
            "stream_session_id": "request",
            "step_scheduled_at": 100.08,
            "step_completed_at": 100.10,
        },
    ]
    trace_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    [result] = _enrich_rows_with_trace(
        [
            {
                "request_id": "request",
                "benchmark_start_time_s": 100.0,
                "t_B_session_created_ms": 0.0,
                "t_A_done_ms": 100.0,
            }
        ],
        trace_path,
    )

    assert result["gpu_steps"] == 2
    assert result["scheduler_queue_ms"] == 12.0
    assert result["prefill_gpu_time_ms"] == pytest.approx(30.0)
    assert result["kv_cache_peak_blocks"] == 8
    assert result["actual_overlap_ms"] == pytest.approx(30.0)


def test_summary_schema_expands_and_resume_counts_groups(tmp_path) -> None:
    summary_path = tmp_path / "summary.csv"
    context = {
        "experiment_fingerprint": "fingerprint-a",
        "run_dir": "run",
        "matrix_mode": "iasip",
        "matrix_chunk_size": 128,
        "matrix_upstream_tokens": 512,
        "matrix_upstream_tps": "50",
        "matrix_prefix_tokens": 2000,
        "matrix_concurrency": 1,
    }
    _append_summary_rows(summary_path, [{"request_id": "r0"}], context)
    _append_summary_rows(
        summary_path, [{"request_id": "r1", "actual_overlap_ms": 42.0}], context,
    )

    with summary_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["actual_overlap_ms"] == ""
    assert rows[1]["actual_overlap_ms"] == "42.0"
    assert _completed_summary_counts(summary_path) == {
        ("fingerprint-a", "iasip", "128", "512", "50", "2000", "1"): 2
    }
    _remove_summary_group(
        summary_path,
        ("fingerprint-a", "iasip", "128", "512", "50", "2000", "1"),
    )
    assert _completed_summary_counts(summary_path) == {}


def test_mode_schedule_interleaves_each_repeat_deterministically() -> None:
    schedule = _build_mode_schedule(
        ["baseline", "iasip"], 1, 3, randomize=True, seed="fixed"
    )
    assert schedule == _build_mode_schedule(
        ["baseline", "iasip"], 1, 3, randomize=True, seed="fixed"
    )
    assert len(schedule) == 8
    for offset in range(0, len(schedule), 2):
        pair = schedule[offset : offset + 2]
        assert {item["mode"] for item in pair} == {"baseline", "iasip"}
        assert pair[0]["repeat"] == pair[1]["repeat"]
        assert pair[0]["warmup"] == pair[1]["warmup"]


def test_resume_keeps_only_complete_matching_fingerprint_repeats(tmp_path) -> None:
    replay_path = tmp_path / "replay.jsonl"
    rows = [
        {"experiment_fingerprint": "current", "repeat": 0, "request_id": "a"},
        {"experiment_fingerprint": "current", "repeat": 0, "request_id": "b"},
        {"experiment_fingerprint": "current", "repeat": 1, "request_id": "c"},
        {"experiment_fingerprint": "old", "repeat": 1, "request_id": "d"},
    ]
    replay_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    assert _complete_repeats(
        replay_path,
        expected_repeats=2,
        concurrency=2,
        experiment_fingerprint="current",
    ) == {0}
    retained = [json.loads(line) for line in replay_path.read_text().splitlines()]
    assert [row["request_id"] for row in retained] == ["a", "b"]


def test_capture_fingerprint_changes_with_model_and_semantic_args() -> None:
    args = Namespace(
        model="/models/a",
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        enforce_eager=False,
        ignore_eos=False,
        extra_arg=[],
    )
    first = _capture_fingerprint(args, 128, 512, "source")
    args.model = "/models/b"
    assert _capture_fingerprint(args, 128, 512, "source") != first
    args.model = "/models/a"
    args.max_model_len = 8192
    assert _capture_fingerprint(args, 128, 512, "source") != first


def test_live_a_tpot_uses_decode_interval_after_first_token() -> None:
    assert _live_a_tpot_ms(10.0, 50.0, 5) == 10.0
    assert _live_a_tpot_ms(None, 50.0, 5) is None
    assert _live_a_tpot_ms(10.0, 50.0, 1) is None


@pytest.mark.asyncio
async def test_live_a_streams_ordered_chunks_and_final_remainder() -> None:
    class FakeEngine:
        prompt = None

        async def generate(self, prompt, sampling_params, request_id):
            self.prompt = prompt
            for token_ids in ([1], [1, 2, 3], [1, 2, 3, 4, 5]):
                yield SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=token_ids)]
                )

    chunks = []

    async def on_chunk(token_ids, final):
        chunks.append((token_ids, final))

    engine = FakeEngine()
    trace = await _collect_live_a(
        engine,
        Namespace(seed=0),
        {
            "prompt": "agent a",
            "chunk_size": 2,
            "output_token_ids": [0] * 5,
        },
        "live-a",
        start_s=0.0,
        on_chunk=on_chunk,
    )

    assert engine.prompt["cache_salt"] == "live-a"
    assert trace.token_ids == [1, 2, 3, 4, 5]
    assert chunks == [([1, 2], False), ([3, 4], False), ([5], True)]


@pytest.mark.asyncio
async def test_live_iasip_feeds_actual_a_chunks_to_existing_b_request(
    monkeypatch,
) -> None:
    class FakeEngine:
        start_stream_prefill = AsyncMock(return_value=object())
        append_stream_prefill = AsyncMock()

        async def generate(self, prompt, sampling_params, request_id):
            for token_ids in ([1, 2], [1, 2, 3]):
                yield SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=token_ids)]
                )

    async def collect_b(*_args, **_kwargs):
        return 20.0, 30.0, [7], False

    monkeypatch.setattr(
        "benchmarks.flashagents.replay_upstream._collect_b_queue", collect_b
    )
    engine = FakeEngine()
    metric = await _run_live_iasip(
        engine,
        Namespace(
            b_max_tokens=1,
            seed=0,
            ignore_eos=True,
            concurrency=1,
            record_prompt_token_ids=True,
        ),
        [9],
        {"prompt": "agent a", "chunk_size": 2, "output_token_ids": [0] * 3},
        "live-pair",
    )

    assert engine.start_stream_prefill.await_count == 1
    assert [call.args[1:] for call in engine.append_stream_prefill.await_args_list] == [
        ([1, 2],),
        ([3],),
    ]
    assert [
        call.kwargs["final"]
        for call in engine.append_stream_prefill.await_args_list
    ] == [False, True]
    assert metric.a_timeline_source == "live_shared_engine"
    assert metric.a_tpot_ms is not None
    assert metric.b_prompt_token_ids == [9, 1, 2, 3]


def test_matrix_presets_have_expected_sizes_and_unique_config_ids() -> None:
    args = Namespace(preset="slim")
    _apply_preset(args)
    assert args.chunk_sizes == "128,256,512"
    assert args.upstream_tokens == "512"
    assert args.downstream_prefix_tokens == "2000"

    args = Namespace(preset="full108")
    _apply_preset(args)
    count = (
        len(args.chunk_sizes.split(","))
        * len(args.upstream_tokens.split(","))
        * len(args.downstream_prefix_tokens.split(","))
        * len(args.concurrency.split(","))
        * len(args.upstream_tps.split(","))
    )
    assert count == 108
    assert _config_id("/models/Qwen3-8B", 128, 512, 2000, 4, "50", "iasip") == (
        "Qwen3-8B_chunk128_upstream512_prefix2000_concurrency4_tps50_iasip"
    )


def test_failure_manifest_preserves_prior_rows_and_classifies_oom(tmp_path) -> None:
    path = tmp_path / "failed_configs.csv"
    error = BenchmarkCommandError(["benchmark"], 137, "CUDA out of memory")
    assert _failure_reason(error) == "oom"
    _append_failed_config(
        path,
        {"config_id": "first", "stage": "replay", "reason": "oom"},
    )
    _append_failed_config(
        path,
        {
            "config_id": "second",
            "stage": "validation",
            "reason": "process_exit_1",
            "returncode": 1,
        },
    )
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["config_id"] for row in rows] == ["first", "second"]
    assert rows[1]["returncode"] == "1"


def test_report_statistics_filter_invalid_rows_and_flag_sample_mismatch(
    tmp_path,
) -> None:
    common = {
        "matrix_chunk_size": "128",
        "matrix_upstream_tokens": "512",
        "matrix_upstream_tps": "50",
        "matrix_prefix_tokens": "2000",
        "matrix_concurrency": "1",
        "t_A_done_ms": "100",
        "actual_overlap_ms": "80",
        "exposed_prefill_after_A_done_ms": "20",
        "a_tpot_ms": "20",
        "gpu_steps": "3",
        "kv_cache_peak_blocks": "40",
    }
    rows = [
        {
            **common,
            "matrix_mode": "baseline",
            "transition_ms": "100",
            "e2e_latency_ms": "200",
            "t_B_first_ms": "130",
        },
        {
            **common,
            "matrix_mode": "baseline",
            "transition_ms": "110",
            "e2e_latency_ms": "220",
            "t_B_first_ms": "140",
        },
        {
            **common,
            "matrix_mode": "baseline",
            "transition_ms": "nan",
            "e2e_latency_ms": "inf",
            "t_B_first_ms": "missing",
        },
        {
            **common,
            "matrix_mode": "iasip",
            "transition_ms": "80",
            "e2e_latency_ms": "160",
            "t_B_first_ms": "115",
        },
        {
            **common,
            "matrix_mode": "iasip",
            "transition_ms": "1",
            "e2e_latency_ms": "1",
            "warmup": "true",
        },
        {
            **common,
            "matrix_mode": "iasip",
            "transition_ms": "1",
            "status": "failed",
        },
    ]

    aggregates = aggregate_rows(rows)
    baseline = next(row for row in aggregates if row["matrix_mode"] == "baseline")
    assert baseline["samples"] == 3
    assert baseline["transition_ms_samples"] == 2
    assert baseline["transition_ms_median"] == 105
    assert baseline["transition_ms_p95"] == 110
    assert baseline["transition_ms_std"] == pytest.approx(7.0710678119)
    assert baseline["hidden_prefill_ratio_median"] == pytest.approx(0.8)

    comparisons, warnings = comparison_rows(aggregates)
    assert comparisons[0]["transition_ms_speedup"] == pytest.approx(105 / 80)
    assert comparisons[0]["transition_ms_latency_reduction"] == pytest.approx(
        25 / 105
    )
    assert any("sample count mismatch" in warning for warning in warnings)
    assert finite_float("nan") is None
    assert finite_float("inf") is None
    assert p95(list(range(1, 21))) == 19

    summary = tmp_path / "input.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with summary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "report"
    build_report(summary, output)
    assert {path.name for path in output.iterdir()} == {
        "summary.csv",
        "aggregate.csv",
        "comparison.md",
        "failed_configs.csv",
    }
    comparison = (output / "comparison.md").read_text()
    assert "Statistical fallacy scan" in comparison
    assert "sample count mismatch" in comparison
