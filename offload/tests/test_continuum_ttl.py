import json
from pathlib import Path
from types import SimpleNamespace

from offload.benchmarks.continuum_ttl.config import prefill_profile_token_sizes
from offload.benchmarks.continuum_ttl.runner import (
    _comparisons,
    _native_reload_cost_model,
    _native_transfer_summary,
    _natural_prefix_calibration,
    _resolve_static_ttl,
    _seed_controller,
    _summarize_phase,
    _trim_prompt,
)
from offload.benchmarks.continuum_ttl.workloads import (
    build_history_observations,
    build_program_traces,
    estimate_memoryfulness,
)
from offload.core.continuum_ttl import (
    ContinuumTTLConfig,
    ContinuumTTLController,
    PrefillCostModel,
    build_continuum_kv_params,
)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, token_ids):
        return " ".join(str(token) for token in token_ids)


def _write_records(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_continuum_cost_model_rejects_negative_net_benefit():
    controller = ContinuumTTLController(ContinuumTTLConfig(cold_start_tool_ms=100.0))

    ttl_ms, decision = controller.select_ttl_ms(
        tool_name="shell",
        prefill_reload_ms=10.0,
        memoryfulness=1.0,
    )

    assert ttl_ms == 0.0
    assert decision["history_source"] == "cold_start_exponential"


def test_continuum_cost_model_uses_queue_wait_and_tool_history():
    controller = ContinuumTTLController(
        ContinuumTTLConfig(
            history_threshold=2,
            cold_start_tool_ms=100.0,
            max_ttl_ms=1000.0,
        )
    )
    for duration in (40.0, 60.0, 80.0):
        controller.observe_tool_duration("shell", duration)
    controller.observe_evicted_queue_wait(300.0)

    ttl_ms, decision = controller.select_ttl_ms(
        tool_name="shell",
        prefill_reload_ms=100.0,
        memoryfulness=1.0,
    )

    assert ttl_ms in {40.0, 60.0, 80.0}
    assert ttl_ms > 0
    assert decision["history_source"] == "tool"
    assert decision["queue_wait_ms"] == 300.0


def test_continuum_cold_start_includes_continuous_exponential_optimum():
    controller = ContinuumTTLController(
        ContinuumTTLConfig(cold_start_tool_ms=100.0, max_ttl_ms=1000.0)
    )

    ttl_ms, decision = controller.select_ttl_ms(
        tool_name="shell",
        prefill_reload_ms=200.0,
        memoryfulness=1.0,
    )

    assert abs(ttl_ms - 69.314718) < 1e-5
    assert decision["candidate_count"] == 10


def test_continuum_guard_uses_natural_prefix_eviction_probability():
    controller = ContinuumTTLController(
        ContinuumTTLConfig(cold_start_tool_ms=100.0, max_ttl_ms=1000.0)
    )

    ttl_ms, decision = controller.select_ttl_ms(
        tool_name="shell",
        prefill_reload_ms=1000.0,
        memoryfulness=1.0,
        natural_prefix_eviction_probability=0.0,
    )

    assert ttl_ms == 0.0
    assert decision["raw_benefit_ms"] == 1000.0
    assert decision["benefit_ms"] == 0.0
    assert decision["natural_retention_guard_applied"] is True


def test_continuum_guard_preserves_cost_model_above_eviction_threshold():
    controller = ContinuumTTLController(
        ContinuumTTLConfig(cold_start_tool_ms=100.0, max_ttl_ms=1000.0)
    )

    ttl_ms, decision = controller.select_ttl_ms(
        tool_name="shell",
        prefill_reload_ms=1000.0,
        memoryfulness=1.0,
        natural_prefix_eviction_probability=0.8,
    )

    assert ttl_ms > 0.0
    assert decision["benefit_ms"] == 1000.0
    assert decision["natural_retention_guard_applied"] is False


def test_continuum_request_metadata_marks_last_turn():
    params = build_continuum_kv_params(
        program_id="program-1",
        program_order=3,
        turn_index=4,
        total_turns=5,
        tool_name="test",
        ttl_ms=250.0,
        mode="adaptive_ttl",
        trace_file="/tmp/continuum.jsonl",
    )

    assert params["continuum_enabled"] is True
    assert params["continuum_last_turn"] is True
    assert params["continuum_program_order"] == 3
    assert params["continuum_ttl_ms"] == 250.0


def test_prefill_cost_model_fits_context_length_curve():
    samples = [
        {"prompt_tokens": tokens, "wall_ms": 5 + 0.1 * tokens}
        for tokens in (100, 200, 400, 800)
    ]

    model = PrefillCostModel.from_profile_samples(
        samples,
        fit_mode="quadratic",
    )

    assert abs(model.estimate_ms(300) - 35.0) < 1e-6
    assert model.to_dict()["fit_mode"] == "quadratic"


def test_prefill_piecewise_profile_and_prompt_tail_preservation():
    model = PrefillCostModel.from_profile_samples(
        [
            {"prompt_tokens": 100, "wall_ms": 10.0},
            {"prompt_tokens": 200, "wall_ms": 30.0},
        ],
        fit_mode="piecewise",
    )

    assert model.estimate_ms(150) == 20.0
    assert (
        _trim_prompt(
            "a b c d e f g",
            FakeTokenizer(),
            5,
            preserve_prefix_tokens=2,
        )
        == "a b e f g"
    )


def test_history_state_round_trip_respects_sliding_window():
    controller = ContinuumTTLController(
        ContinuumTTLConfig(history_threshold=1, history_window=3)
    )
    for duration in (10.0, 20.0, 30.0, 40.0):
        controller.observe_tool_duration("shell", duration)
    controller.observe_evicted_queue_wait(25.0)

    restored = ContinuumTTLController(
        ContinuumTTLConfig(history_threshold=1, history_window=3)
    )
    restored.load_state(controller.export_state())

    assert restored.export_state()["global_tool_durations_ms"] == [20.0, 30.0, 40.0]
    assert restored.history_summary()["tool_ready"]["shell"] is True
    assert restored.average_queue_wait_ms == 25.0


def test_controller_seed_includes_independent_queue_wait_observations():
    controller = ContinuumTTLController(
        ContinuumTTLConfig(history_threshold=1, history_window=4)
    )

    lifecycle = _seed_controller(
        controller,
        history_state=None,
        warmup_observations=(),
        queue_wait_observations=(100.0, 300.0),
    )

    assert controller.average_queue_wait_ms == 200.0
    assert lifecycle["queue_wait_observations"] == 2
    assert lifecycle["after_warmup"]["evicted_queue_wait_samples"] == 2


def test_static_ttl_cost_model_resolves_one_fixed_threshold():
    args = SimpleNamespace(
        static_ttl_mode="cost_model",
        static_ttl_ms=50.0,
        static_ttl_reference_tokens=100,
        base_prompt_tokens=100,
        history_threshold=100,
        history_window=512,
        tool_mean_ms=100.0,
        max_ttl_ms=1000.0,
    )

    ttl_ms, resolution = _resolve_static_ttl(
        args=args,
        prefill_cost_model=PrefillCostModel.from_ms_per_token(2.0),
    )

    assert ttl_ms > 0
    assert resolution["mode"] == "cost_model"


def test_prefill_profile_sizes_include_clamped_maximum():
    assert prefill_profile_token_sizes("256,512,4096", 1024) == (
        256,
        512,
        1024,
    )


def test_comparisons_isolate_ttl_gain_over_program_fcfs():
    def phase(name, job_ms, p95_ms, steps, cache, queue):
        return {
            "name": name,
            "summary": {
                "job_completion_ms_mean": job_ms,
                "job_completion_ms_p95": p95_ms,
                "steps_per_minute": steps,
                "cache_hit_ratio": cache,
                "queue_wait_ms_mean": queue,
            },
        }

    comparisons = _comparisons(
        [
            phase("vanilla_vllm", 100.0, 200.0, 10.0, 0.1, None),
            phase("program_fcfs", 80.0, 160.0, 12.0, 0.2, 20.0),
            phase("adaptive_ttl", 40.0, 80.0, 24.0, 0.6, 5.0),
        ]
    )

    direct = comparisons["adaptive_ttl_vs_program_fcfs"]
    assert direct["job_completion_speedup"] == 2.0
    assert direct["cache_hit_ratio_delta"] == 0.4
    assert direct["queue_wait_ms_delta"] == -15.0

    without_vanilla = _comparisons(
        [
            phase("program_fcfs", 80.0, 160.0, 12.0, 0.2, 20.0),
            phase("static_ttl", 40.0, 80.0, 24.0, 0.6, 5.0),
        ]
    )
    assert (
        without_vanilla["static_ttl_vs_program_fcfs"]["job_completion_speedup"] == 2.0
    )


def test_native_transfer_summary_reports_completed_keys_and_spans(tmp_path):
    trace = tmp_path / "native.jsonl"
    _write_records(
        trace,
        [
            {
                "event": "lookup",
                "request_id": "r1",
                "time": 1.0,
                "gpu_hit_tokens": 16,
                "native_load_hit_tokens": 32,
            },
            {
                "event": "load_scheduled",
                "request_id": "r1",
                "time": 1.1,
                "native_load_keys": 2,
            },
            {
                "event": "load_complete",
                "request_id": "r1",
                "time": 1.125,
                "native_load_completed_keys": 2,
            },
        ],
    )

    summary = _native_transfer_summary(trace)

    assert summary is not None
    assert summary["cpu_load_hit_tokens"] == 32
    assert summary["load_completed_keys"] == 2
    assert abs(summary["load_span_ms_mean"] - 25.0) < 1e-6
    assert summary["load_span_ms_total"] == 25.0
    assert summary["load_span_ms_per_completed_key"] == 12.5


def test_native_reload_cost_model_scales_request_path_span_by_block_size():
    model, metadata = _native_reload_cost_model(
        {
            "load_completed_keys": 4,
            "load_span_ms_total": 32.0,
        },
        block_size=16,
    )

    assert model is not None
    assert model.estimate_ms(64) == 32.0
    assert metadata["ms_per_block"] == 8.0


def test_native_reload_cost_model_applies_sensitivity_multiplier():
    model, metadata = _native_reload_cost_model(
        {
            "load_completed_keys": 4,
            "load_span_ms_total": 32.0,
        },
        block_size=16,
        multiplier=2.0,
    )

    assert model is not None
    assert model.estimate_ms(64) == 64.0
    assert metadata["measured_ms_per_block"] == 8.0
    assert metadata["cost_multiplier"] == 2.0
    assert metadata["ms_per_block"] == 16.0


def test_native_reload_cost_model_reports_missing_reference():
    model, metadata = _native_reload_cost_model(None, block_size=16)

    assert model is None
    assert metadata["available"] is False


def test_phase_summary_attributes_pin_residency_recompute_and_queue_wait():
    stats = {
        "pin_events": 2,
        "reuse_unpins": 1,
        "pinned_block_ms": 1000.0,
        "reuse_pinned_block_ms": 400.0,
    }
    programs = [
        {
            "program_id": "program-1",
            "job_completion_ms": 100.0,
            "requests": [
                {
                    "prompt_tokens": 100,
                    "cached_tokens": 0,
                    "wall_ms": 50.0,
                    "queue_wait_ms": 10.0,
                    "initial_queue_wait_ms": 10.0,
                    "preemption_stall_ms": 0.0,
                    "preemption_count": 0,
                    "scheduler_wait_ms": 10.0,
                    "post_first_schedule_wall_ms": 40.0,
                    "prefill_ms": 20.0,
                    "ttl_ms": 10.0,
                    "prior_kv_outcome": "first_turn",
                    "recomputed_prior_tokens": 0,
                    "continuum_stats": None,
                },
                {
                    "prompt_tokens": 120,
                    "cached_tokens": 20,
                    "wall_ms": 50.0,
                    "queue_wait_ms": 5.0,
                    "initial_queue_wait_ms": 5.0,
                    "preemption_stall_ms": 15.0,
                    "preemption_count": 1,
                    "scheduler_wait_ms": 20.0,
                    "post_first_schedule_wall_ms": 45.0,
                    "prefill_ms": 30.0,
                    "ttl_ms": 0.0,
                    "prior_kv_outcome": "forced",
                    "recomputed_prior_tokens": 80,
                    "continuum_stats": stats,
                },
            ],
        }
    ]

    summary = _summarize_phase(programs, wall_ms=100.0)
    diagnostics = summary["diagnostics"]

    assert diagnostics["pin"]["wasted_pinned_block_ms"] == 600.0
    assert diagnostics["pin"]["wasted_pinned_block_ms_fraction"] == 0.6
    assert diagnostics["recompute"]["tokens_after_forced_or_pressure"] == 80
    assert diagnostics["queue"]["preemption_count"] == 1
    assert diagnostics["queue"]["preemption_stall_ms_total"] == 15.0


def test_natural_prefix_calibration_measures_continuation_retention():
    phase = {
        "program_results": [
            {
                "requests": [
                    {"prompt_tokens": 100, "cached_tokens": 0},
                    {"prompt_tokens": 120, "cached_tokens": 80},
                    {"prompt_tokens": 140, "cached_tokens": 30},
                ]
            }
        ]
    }

    calibration = _natural_prefix_calibration(phase)

    assert calibration["samples"] == 2
    assert calibration["retention_fraction_mean"] == 0.525
    assert calibration["eviction_probability"] == 0.475


def test_agentrix_replay_builds_poisson_multi_turn_programs(tmp_path: Path):
    dataset = tmp_path / "agencybench.jsonl"
    _write_records(
        dataset,
        [
            {
                "category": "Backend",
                "scenario": "one",
                "subtask_count": 2,
                "subtask1": "build and compile service",
                "subtask2": "run tests",
            },
            {
                "category": "Frontend",
                "scenario": "two",
                "subtask_count": 2,
                "subtask1": "inspect files",
                "subtask2": "edit page",
            },
        ],
    )

    traces = build_program_traces(
        data_dir=dataset,
        tokenizer=FakeTokenizer(),
        program_count=2,
        turns=4,
        arrival_rate_jps=2.0,
        tool_mean_ms=100.0,
        tool_cv=0.5,
        base_prompt_tokens=20,
        turn_prompt_tokens=8,
        seed=7,
    )

    assert len(traces) == 2
    assert all(trace.total_turns == 4 for trace in traces)
    assert traces[0].arrival_offset_ms == 0.0
    assert traces[1].arrival_offset_ms > 0.0
    assert abs(estimate_memoryfulness(traces) - 1.0) < 1e-9


def test_swebench_replay_uses_task_records_and_staged_tools(tmp_path: Path):
    dataset = tmp_path / "swebench_verified.jsonl"
    _write_records(
        dataset,
        [
            {
                "repo": "example/project",
                "instance_id": "example__project-1",
                "base_commit": "abc123",
                "problem_statement": "A nested model returns the wrong result.",
                "FAIL_TO_PASS": '["tests/test_model.py::test_nested"]',
                "PASS_TO_PASS": '["tests/test_model.py::test_simple"]',
            },
            {
                "repo": "example/project",
                "instance_id": "example__project-2",
                "base_commit": "def456",
                "problem_statement": "A parser mishandles an empty value.",
                "FAIL_TO_PASS": '["tests/test_parser.py::test_empty"]',
                "PASS_TO_PASS": "[]",
            },
        ],
    )

    traces = build_program_traces(
        data_dir=dataset,
        tokenizer=FakeTokenizer(),
        program_count=2,
        turns=6,
        arrival_rate_jps=2.0,
        tool_mean_ms=100.0,
        tool_cv=0.5,
        base_prompt_tokens=40,
        turn_prompt_tokens=12,
        seed=7,
        dataset_kind="swebench",
    )

    assert len(traces) == 2
    assert all(trace.total_turns == 6 for trace in traces)
    assert all(trace.program_id.startswith("swebench-") for trace in traces)
    assert set(traces[0].tool_names) == {"filesystem", "search", "test", "edit"}
    assert "SWE-Bench Verified" in traces[0].base_prompt


def test_history_warmup_excludes_measured_agentrix_records(tmp_path: Path):
    dataset = tmp_path / "agencybench.jsonl"
    _write_records(
        dataset,
        [
            {
                "category": "Backend",
                "scenario": "one",
                "subtask_count": 2,
                "subtask1": "build service",
                "subtask2": "run tests",
            },
            {
                "category": "Frontend",
                "scenario": "two",
                "subtask_count": 2,
                "subtask1": "inspect files",
                "subtask2": "edit page",
            },
        ],
    )

    observations = build_history_observations(
        data_dir=dataset,
        program_count=3,
        turns=4,
        tool_mean_ms=100.0,
        tool_cv=0.5,
        seed=9,
        excluded_source_indices={0},
    )

    assert len(observations) == 9
    assert {observation.source_index for observation in observations} == {1}


def test_queue_calibration_reuses_only_excluded_split_records(tmp_path: Path):
    dataset = tmp_path / "agencybench.jsonl"
    _write_records(
        dataset,
        [
            {
                "category": "Backend",
                "scenario": "one",
                "subtask_count": 1,
                "subtask1": "build service",
            },
            {
                "category": "Frontend",
                "scenario": "two",
                "subtask_count": 1,
                "subtask1": "inspect files",
            },
        ],
    )

    traces = build_program_traces(
        data_dir=dataset,
        tokenizer=FakeTokenizer(),
        program_count=3,
        turns=2,
        arrival_rate_jps=2.0,
        tool_mean_ms=100.0,
        tool_cv=0.5,
        base_prompt_tokens=20,
        turn_prompt_tokens=8,
        seed=7,
        excluded_source_indices={0},
        allow_record_reuse=True,
        program_id_namespace="calibration-",
    )

    assert len(traces) == 3
    assert {trace.source_index for trace in traces} == {1}
    assert len({trace.program_id for trace in traces}) == 3
