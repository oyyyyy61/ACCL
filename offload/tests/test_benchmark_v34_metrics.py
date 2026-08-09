import json

import pytest

from offload.benchmarks.benchmark_v34_metrics import (
    build_v34_benchmark_metrics,
    mean_v34_metrics,
)
from offload.benchmarks.dag_policy.admission import selective_native_offload_labels
from offload.benchmarks.dag_policy.application_metadata import (
    build_ttl_only_application_metadata,
)
from offload.benchmarks.dag_policy.concurrent import (
    build_concurrent_workload_summary,
    concurrent_workload_prefetch_limit,
    concurrent_workload_stable_request_id,
    should_prefetch_concurrent_workload_before_repeat,
)
from offload.benchmarks.dag_policy.config import (
    build_concurrent_workload_configs,
    build_llm_kwargs,
    concurrent_workload_execution_batch_size,
    filter_concurrent_workload_phase_specs,
    filter_phase_specs_for_vllm_profile,
    native_kv_transfer_params_enabled,
    should_use_ssd_tier,
)
from offload.benchmarks.dag_policy.models import (
    DAGNode,
    RequestMetric,
    SidecarEvent,
    WorkflowSpec,
)
from offload.benchmarks.dag_policy.native_trace import (
    read_native_trace,
    summarize_native_trace,
)
from offload.benchmarks.dag_policy.phase_runner import (
    build_cache_pollution_prompt,
    should_run_cache_pollution,
)
from offload.benchmarks.dag_policy.prefetch import (
    apply_admitted_prefetch_budget,
    apply_secondary_promotion_guard,
    build_scheduler_prefetch_inputs,
    critical_prefetch_budget_blocks,
)
from offload.benchmarks.dag_policy.request_utils import (
    native_block_labels_for_prompt,
    native_block_tier_distribution_for_prompt,
)
from offload.benchmarks.dag_policy.ssd_tier import BenchmarkSSDTier
from offload.benchmarks.dag_policy.summaries import (
    aggregate_pressure_audit,
    build_comparisons,
    build_pressure_audit,
    mean_phase_summary,
    summarize,
)
from offload.benchmarks.dag_policy.workloads import (
    build_workflow,
    load_concurrent_workload_requests,
)
from offload.core.types import SegmentType


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, token_ids):
        return " ".join(token_ids)


def request(**kwargs):
    base = dict(
        phase="p",
        node_id="n",
        agent_id="a",
        deps=(),
        prompt_tokens=32,
        cached_tokens=16,
        computed_prompt_tokens=16,
        e2e_latency_ms=10.0,
        ttft_ms=None,
        output_tokens=1,
    )
    base.update(kwargs)
    return RequestMetric(**base)


def sidecar(**kwargs):
    base = dict(
        request_id="r",
        node_id="n",
        logical_blocks=2,
        preloaded_from=(),
        preloaded_blocks=1,
        policy_actions={"OFFLOAD": 1, "FINAL_RECLAIM": 1},
        shared_policy_actions={"KEEP": 1},
        offloaded_blocks=2,
        reloaded_blocks=1,
        d2h_ms=1.25,
        h2d_ms=2.5,
        preload_h2d_ms=0.75,
        blocking_h2d_ms=0.75,
        payload_verified=True,
    )
    base.update(kwargs)
    return SidecarEvent(**base)


def test_pressure_audit_is_not_applicable_without_native_offload_phases():
    case = {
        "phases": [
            {"name": "baseline_vllm", "summary": {}},
            {"name": "shared_prefix_only", "summary": {}},
            {"name": "ttl_only_policy", "summary": {}},
        ]
    }

    audit = build_pressure_audit(case, type("Args", (), {})())
    aggregate = aggregate_pressure_audit([{"pressure_audit": audit}])

    assert audit == {
        "applicable": False,
        "reason": "native offload pressure phases were not run",
        "missing_phases": ["cpu_offload_preload_policy"],
    }
    assert aggregate["total_cases"] == 1
    assert aggregate["applicable_cases"] == 0
    assert aggregate["valid_pressure_cases"] == 0


def test_vllm_010_disables_native_request_metadata():
    current = type("Args", (), {"vllm_api_profile": "current"})()
    legacy = type("Args", (), {"vllm_api_profile": "v0.10"})()

    assert native_kv_transfer_params_enabled(current) is True
    assert native_kv_transfer_params_enabled(legacy) is False


def _ttl_workflow():
    return WorkflowSpec(
        record={},
        shared_text="shared",
        shared_token_count=64,
        l0_token_count=16,
        nodes=[],
    )


def _ttl_node():
    return DAGNode(
        node_id="planner",
        agent_id="planner",
        node_type="planner",
        deps=(),
        segment_type=SegmentType.L1,
    )


def test_scheduler_prefetch_metadata_guards_secondary_promotion(tmp_path):
    args = type(
        "Args",
        (),
        {
            "max_model_len": 128,
            "prefetch_output_tokens": 1,
            "block_size": 16,
            "native_prefetch_secondary_promotion_blocks": 0,
        },
    )()
    workflow = WorkflowSpec(
        record={},
        shared_text="shared prefix tokens",
        shared_token_count=32,
        l0_token_count=16,
        nodes=[],
    )

    _, params = build_scheduler_prefetch_inputs(
        phase="cpu_offload_background_prefetch_policy",
        target_node=_ttl_node(),
        workflow=workflow,
        tokenizer=FakeTokenizer(),
        args=args,
        native_min_offload_tokens=0,
        native_max_offload_tokens=64,
        trace_file=tmp_path / "trace.jsonl",
        allowed_offload_labels=["l0", "l1"],
    )

    assert params["dedupe_secondary_promotion"] is True
    assert params["max_secondary_promotion_blocks"] == 0
    assert params["disable_secondary_promotion"] is True


def test_secondary_promotion_guard_sets_dedupe_budget_and_disable_flag():
    params = {}
    apply_secondary_promotion_guard(params, max_blocks=3)
    assert params["dedupe_secondary_promotion"] is True
    assert params["max_secondary_promotion_blocks"] == 3
    assert params["disable_secondary_promotion"] is False

    apply_secondary_promotion_guard(params, max_blocks=0)
    assert params["max_secondary_promotion_blocks"] == 0
    assert params["disable_secondary_promotion"] is True


def test_admitted_prefetch_budget_caps_native_promotion_budget():
    params = {}
    args = type(
        "Args",
        (),
        {"native_prefetch_secondary_promotion_blocks": 16},
    )()

    apply_admitted_prefetch_budget(params, args=args, admitted_blocks=5)
    assert params["max_secondary_promotion_blocks"] == 5
    assert params["disable_secondary_promotion"] is False

    apply_admitted_prefetch_budget(params, args=args, admitted_blocks=0)
    assert params["max_secondary_promotion_blocks"] == 0
    assert params["disable_secondary_promotion"] is True


def test_cost_aware_prefetch_budget_caps_exposed_work():
    params = {}
    args = type(
        "Args",
        (),
        {
            "native_prefetch_secondary_promotion_blocks": 0,
            "native_prefetch_cost_aware_admission": True,
            "native_prefetch_profile_ms_per_block": 2.0,
            "native_prefetch_benefit_ms_per_block": None,
            "native_prefetch_max_exposed_ms": 5.0,
            "native_prefetch_require_positive_net_benefit": False,
            "overlap_prefetch_with_tool_gap": False,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
        },
    )()

    budget = apply_admitted_prefetch_budget(params, args=args, admitted_blocks=10)

    assert budget == 2
    assert params["max_secondary_promotion_blocks"] == 2
    assert params["disable_secondary_promotion"] is False


def test_cost_aware_prefetch_budget_uses_overlap_gap():
    params = {}
    args = type(
        "Args",
        (),
        {
            "native_prefetch_secondary_promotion_blocks": 0,
            "native_prefetch_cost_aware_admission": True,
            "native_prefetch_profile_ms_per_block": 2.0,
            "native_prefetch_benefit_ms_per_block": None,
            "native_prefetch_max_exposed_ms": 1.0,
            "native_prefetch_require_positive_net_benefit": False,
            "overlap_prefetch_with_tool_gap": True,
            "overlap_tool_ms": None,
            "surrogate_tool_ms": None,
            "predicted_tool_ms": 5.0,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
        },
    )()

    budget = apply_admitted_prefetch_budget(params, args=args, admitted_blocks=10)

    assert budget == 3
    assert params["max_secondary_promotion_blocks"] == 3
    assert params["disable_secondary_promotion"] is False


def test_cost_aware_prefetch_budget_can_skip_when_net_negative():
    params = {}
    args = type(
        "Args",
        (),
        {
            "native_prefetch_secondary_promotion_blocks": 0,
            "native_prefetch_cost_aware_admission": True,
            "native_prefetch_profile_ms_per_block": 2.0,
            "native_prefetch_benefit_ms_per_block": 1.0,
            "native_prefetch_max_exposed_ms": 8.0,
            "native_prefetch_require_positive_net_benefit": True,
            "overlap_prefetch_with_tool_gap": False,
        },
    )()

    budget = apply_admitted_prefetch_budget(params, args=args, admitted_blocks=10)

    assert budget == 0
    assert params["max_secondary_promotion_blocks"] == 0
    assert params["disable_secondary_promotion"] is True


def test_selective_offload_skips_when_gpu_pressure_low():
    args = type(
        "Args",
        (),
        {
            "native_selective_offload": True,
            "gpu_pressure": 0.4,
            "native_selective_min_gpu_pressure": 0.85,
            "native_selective_min_next_use_distance": 1,
            "profiled_recompute_ms_per_block": None,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
            "native_selective_restore_ms_per_block": 0.1,
            "native_selective_max_blocks": 0,
            "native_selective_require_contiguous_prefix": False,
        },
    )()
    nodes = [
        DAGNode("planner", "planner", "planner", ()),
        DAGNode("agent_1", "agent_1", "branch", ("planner",)),
    ]

    labels = selective_native_offload_labels(
        args=args,
        nodes=nodes,
        node_index=0,
        segment_types=[SegmentType.L0, SegmentType.L1, SegmentType.L1],
        allowed_offload_labels=["l0", "l1"],
    )

    assert labels == ["skip", "skip", "skip"]


def test_softmax_block_tier_aggregation_uses_mixed_token_coverage():
    highest_labels = native_block_labels_for_prompt(
        prompt_tokens=16,
        block_size=16,
        l0_token_count=1,
        shared_token_count=16,
        local_segment_type=SegmentType.L2_RESUME,
        aggregation="highest",
    )
    softmax_labels = native_block_labels_for_prompt(
        prompt_tokens=16,
        block_size=16,
        l0_token_count=1,
        shared_token_count=16,
        local_segment_type=SegmentType.L2_RESUME,
        aggregation="softmax",
    )
    distribution = native_block_tier_distribution_for_prompt(
        prompt_tokens=16,
        block_size=16,
        l0_token_count=1,
        shared_token_count=16,
        local_segment_type=SegmentType.L2_RESUME,
        aggregation="softmax",
    )

    assert highest_labels == ["l0"]
    assert softmax_labels == ["l1"]
    assert distribution[0]["token_counts"] == {"l0": 1, "l1": 15}
    assert distribution[0]["effective_label"] == "l1"


def test_fanout_reuse_admission_keeps_near_shared_l1_candidate():
    args = type(
        "Args",
        (),
        {
            "native_selective_offload": True,
            "gpu_pressure": 0.95,
            "native_selective_min_gpu_pressure": 0.85,
            "native_selective_min_next_use_distance": 3,
            "native_selective_max_next_use_distance": 0,
            "profiled_recompute_ms_per_block": None,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
            "native_selective_restore_ms_per_block": 0.1,
            "native_selective_min_benefit_ms_per_block": 0.0,
            "native_selective_l0_offload_pressure_threshold": 0.98,
            "native_selective_near_next_use_penalty_ms": 0.0,
            "native_selective_max_blocks": 0,
            "native_selective_require_contiguous_prefix": False,
            "native_fanout_reuse_admission": True,
        },
    )()
    nodes = [
        DAGNode("planner", "planner", "planner", ()),
        DAGNode("agent_1", "agent_1", "branch", ("planner",)),
        DAGNode("agent_2", "agent_2", "branch", ("planner",)),
        DAGNode("reviewer", "reviewer", "reviewer", ("agent_1", "agent_2")),
    ]

    labels = selective_native_offload_labels(
        args=args,
        nodes=nodes,
        node_index=0,
        segment_types=[SegmentType.L1],
        allowed_offload_labels=["l1"],
    )

    assert labels == ["l1"]


def test_selective_offload_keeps_contiguous_critical_prefix():
    args = type(
        "Args",
        (),
        {
            "native_selective_offload": True,
            "gpu_pressure": 0.95,
            "native_selective_min_gpu_pressure": 0.85,
            "native_selective_min_next_use_distance": 1,
            "profiled_recompute_ms_per_block": None,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
            "native_selective_restore_ms_per_block": 0.1,
            "native_selective_max_blocks": 2,
            "native_selective_require_contiguous_prefix": True,
        },
    )()
    nodes = [
        DAGNode("planner", "planner", "planner", ()),
        DAGNode("agent_1", "agent_1", "branch", ("planner",)),
        DAGNode("reviewer", "reviewer", "reviewer", ("agent_1",)),
    ]

    labels = selective_native_offload_labels(
        args=args,
        nodes=nodes,
        node_index=0,
        segment_types=[
            SegmentType.L0,
            SegmentType.L1,
            SegmentType.L1,
            SegmentType.L2_RESUME,
        ],
        allowed_offload_labels=["l0", "l1"],
    )

    assert labels == ["l0", "l1", "skip", "skip"]


def test_critical_prefetch_topk_caps_promotion_budget():
    args = type(
        "Args",
        (),
        {
            "native_prefetch_critical_topk_blocks": 2,
            "native_prefetch_critical_min_benefit_ms_per_block": 0.0,
            "native_prefetch_profile_ms_per_block": 1.5,
            "native_prefetch_benefit_ms_per_block": None,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
        },
    )()
    critical = critical_prefetch_budget_blocks(
        args=args,
        segment_types=[
            SegmentType.L0,
            SegmentType.L1,
            SegmentType.L1,
            SegmentType.L2_RESUME,
        ],
        allowed_offload_labels=["l0", "l1"],
    )
    params = {}
    budget_args = type(
        "BudgetArgs",
        (),
        {
            "native_prefetch_secondary_promotion_blocks": 0,
            "native_prefetch_cost_aware_admission": False,
        },
    )()

    budget = apply_admitted_prefetch_budget(
        params,
        args=budget_args,
        admitted_blocks=8,
        critical_blocks=critical,
    )

    assert critical == 2
    assert budget == 2
    assert params["max_secondary_promotion_blocks"] == 2


def test_critical_prefetch_topk_skips_protected_l0_blocks():
    args = type(
        "Args",
        (),
        {
            "native_prefetch_critical_topk_blocks": 2,
            "native_prefetch_critical_min_benefit_ms_per_block": 0.0,
            "native_prefetch_profile_ms_per_block": 1.5,
            "native_prefetch_benefit_ms_per_block": None,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "block_size": 16,
        },
    )()

    critical = critical_prefetch_budget_blocks(
        args=args,
        segment_types=[
            SegmentType.L0,
            SegmentType.L0,
            SegmentType.L1,
            SegmentType.L1,
            SegmentType.L2_RESUME,
        ],
        allowed_offload_labels=["l1"],
    )

    assert critical == 2


def test_benchmark_ssd_tier_demotes_and_warms_for_prefetch_space():
    args = type(
        "Args",
        (),
        {
            "block_size": 16,
            "sidecar_cpu_blocks": 4,
            "ssd_tier_cpu_blocks": 4,
            "ssd_tier_high_watermark": 0.5,
            "ssd_tier_low_watermark": 0.25,
            "ssd_tier_prefetch_reserve_blocks": 1,
            "ssd_tier_demote_lead_nodes": 2,
            "ssd_tier_warmup_lead_nodes": 1,
            "ssd_tier_write_ms_per_block": 0.05,
            "ssd_tier_read_ms_per_block": 0.08,
        },
    )()
    nodes = [
        DAGNode("planner", "planner", "planner", ()),
        DAGNode("agent_1", "agent_1", "branch", ("planner",)),
        DAGNode("agent_2", "agent_2", "branch", ("planner",)),
        DAGNode("reviewer", "reviewer", "reviewer", ("agent_1", "agent_2")),
    ]
    tier = BenchmarkSSDTier(
        args=args,
        nodes=nodes,
        native_max_offload_tokens=64,
    )

    tier.observe_store(node=nodes[1], node_index=1, blocks=3)
    assert tier.summary()["ssd_demote_blocks"] == 3

    assert tier.admit_prefetch(node_index=1, prefetch_blocks=2) == 2
    tier.before_node(2)
    summary = tier.summary()

    assert summary["prefetch_admitted"] == 1
    assert summary["prefetch_admitted_blocks"] == 2
    assert summary["prefetch_admitted_after_ssd_demote"] == 1
    assert summary["prefetch_skipped_no_cpu_space"] == 0
    assert summary["ssd_warmup_blocks"] == 3
    assert summary["ssd_read_ms"] > 0
    assert summary["cpu_final_blocks"] <= summary["cpu_capacity_blocks"]
    assert summary["cpu_occupancy_ratio"] <= 1.0
    assert summary["ssd_capacity_saved_blocks"] == 3
    assert summary["ssd_capacity_benefit_ms"] > 0


def test_benchmark_ssd_tier_partially_admits_oversized_prefetch():
    args = type(
        "Args",
        (),
        {
            "block_size": 16,
            "sidecar_cpu_blocks": 4,
            "ssd_tier_cpu_blocks": 4,
            "ssd_tier_high_watermark": 1.0,
            "ssd_tier_low_watermark": 1.0,
            "ssd_tier_prefetch_reserve_blocks": 1,
            "ssd_tier_demote_lead_nodes": 2,
            "ssd_tier_warmup_lead_nodes": 1,
            "ssd_tier_write_ms_per_block": 0.05,
            "ssd_tier_read_ms_per_block": 0.08,
        },
    )()
    tier = BenchmarkSSDTier(
        args=args,
        nodes=[DAGNode("planner", "planner", "planner", ())],
        native_max_offload_tokens=64,
    )

    admitted = tier.admit_prefetch(node_index=0, prefetch_blocks=10)
    summary = tier.summary()

    assert admitted == 3
    assert summary["prefetch_requested_blocks"] == 10
    assert summary["prefetch_admitted_blocks"] == 3
    assert summary["prefetch_skipped_no_cpu_space"] == 0


def test_cpu_capacity_limited_tier_counts_evicted_recompute():
    args = type(
        "Args",
        (),
        {
            "block_size": 16,
            "sidecar_cpu_blocks": 4,
            "ssd_tier_cpu_blocks": 4,
            "ssd_tier_high_watermark": 0.5,
            "ssd_tier_low_watermark": 0.25,
            "ssd_tier_prefetch_reserve_blocks": 1,
            "ssd_tier_demote_lead_nodes": 1,
            "ssd_tier_warmup_lead_nodes": 1,
            "ssd_tier_write_ms_per_block": 0.05,
            "ssd_tier_read_ms_per_block": 0.08,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "profiled_recompute_ms_per_block": None,
        },
    )()
    nodes = [
        DAGNode("planner", "planner", "planner", ()),
        DAGNode("agent_1", "agent_1", "branch", ("planner",)),
        DAGNode("reviewer", "reviewer", "reviewer", ("agent_1",)),
    ]
    tier = BenchmarkSSDTier(
        args=args,
        nodes=nodes,
        native_max_offload_tokens=64,
        enable_ssd=False,
    )

    tier.observe_store(node=nodes[1], node_index=1, blocks=3)
    tier.before_node(2)
    summary = tier.summary()

    assert summary["enabled"] is False
    assert summary["cpu_capacity_limited"]
    assert summary["cpu_only_evicted_blocks"] == 3
    assert summary["cpu_capacity_limited_miss_blocks"] == 3
    assert summary["cpu_capacity_limited_recompute_ms"] > 0
    assert summary["ssd_final_blocks"] == 0


def test_ssd_tier_file_io_mode_writes_and_reads(tmp_path):
    args = type(
        "Args",
        (),
        {
            "block_size": 16,
            "sidecar_cpu_blocks": 4,
            "sidecar_block_bytes": 128,
            "ssd_tier_cpu_blocks": 4,
            "ssd_tier_high_watermark": 0.5,
            "ssd_tier_low_watermark": 0.25,
            "ssd_tier_prefetch_reserve_blocks": 1,
            "ssd_tier_demote_lead_nodes": 1,
            "ssd_tier_warmup_lead_nodes": 1,
            "ssd_tier_write_ms_per_block": 0.05,
            "ssd_tier_read_ms_per_block": 0.08,
            "ssd_tier_io_mode": "file",
            "ssd_tier_io_dir": str(tmp_path),
            "ssd_tier_io_bytes_per_block": 128,
            "ttl_cost_prefill_ms_per_token": 0.1,
            "profiled_recompute_ms_per_block": None,
        },
    )()
    nodes = [
        DAGNode("planner", "planner", "planner", ()),
        DAGNode("agent_1", "agent_1", "branch", ("planner",)),
        DAGNode("reviewer", "reviewer", "reviewer", ("agent_1",)),
    ]
    tier = BenchmarkSSDTier(
        args=args,
        nodes=nodes,
        native_max_offload_tokens=64,
    )

    tier.observe_store(node=nodes[1], node_index=1, blocks=3)
    assert list(tmp_path.glob("*.kv"))
    tier.before_node(2)
    summary = tier.summary()

    assert summary["ssd_file_write_ms"] >= 0
    assert summary["ssd_file_read_ms"] >= 0
    assert summary["ssd_capacity_saved_blocks"] == 3


def test_ssd_tier_policy_scope_can_target_preload_policy_only():
    args = type(
        "Args",
        (),
        {
            "ssd_tier_enabled": True,
            "ssd_tier_policy_scope": "preload_policy",
        },
    )()

    assert should_use_ssd_tier(
        args=args,
        phase="cpu_offload_preload_policy",
        background_prefetch=False,
    )
    assert not should_use_ssd_tier(
        args=args,
        phase="cpu_offload_background_prefetch_policy",
        background_prefetch=True,
    )


def test_build_llm_kwargs_enables_native_fs_tiering_for_ssd_path(tmp_path):
    args = type(
        "Args",
        (),
        {
            "model": "m",
            "dtype": "bfloat16",
            "max_model_len": 1024,
            "gpu_memory_utilization": 0.8,
            "load_format": None,
            "num_gpu_blocks_override": 128,
            "kv_offloading_size": 1.0,
            "ssd_tier_enabled": True,
            "ssd_tier_io_dir": str(tmp_path),
            "ssd_tier_cpu_blocks": 96,
            "block_size": 16,
            "native_ssd_tier_read_threads": 3,
            "native_ssd_tier_write_threads": 5,
        },
    )()

    kwargs = build_llm_kwargs(args)
    extra = kwargs["kv_transfer_config"]["kv_connector_extra_config"]

    assert kwargs["kv_offloading_size"] == 1.0
    assert kwargs["kv_transfer_config"]["kv_connector"] == "OffloadingConnector"
    assert extra["spec_name"] == "TieringOffloadingSpec"
    assert extra["primary_tier_num_blocks"] == 96
    assert extra["secondary_tiers"] == [
        {
            "type": "fs",
            "root_dir": str(tmp_path.resolve()),
            "n_read_threads": 3,
            "n_write_threads": 5,
        }
    ]


def test_gpu_block_override_rejects_null_block_capacity_boundary():
    args = type(
        "Args",
        (),
        {
            "max_model_len": 1024,
            "block_size": 16,
            "num_gpu_blocks_override": 64,
        },
    )()

    with pytest.raises(
        ValueError,
        match=(
            r"leaves only 63 allocatable blocks.*reserves one null block.*"
            r"can require 64 blocks"
        ),
    ):
        build_llm_kwargs(args)


def test_gpu_block_override_accepts_capacity_headroom():
    args = type(
        "Args",
        (),
        {
            "model": "m",
            "dtype": "bfloat16",
            "max_model_len": 1024,
            "block_size": 16,
            "num_gpu_blocks_override": 128,
            "gpu_memory_utilization": 0.8,
            "load_format": None,
            "kv_offloading_size": 0.0,
        },
    )()

    assert build_llm_kwargs(args)["num_gpu_blocks_override"] == 128


def test_build_llm_kwargs_enables_strict_lifecycle_connector():
    args = type(
        "Args",
        (),
        {
            "model": "m",
            "dtype": "bfloat16",
            "max_model_len": 1024,
            "gpu_memory_utilization": 0.8,
            "load_format": None,
            "num_gpu_blocks_override": 128,
            "kv_offloading_size": 1.0,
            "ssd_tier_enabled": False,
            "lifecycle_accounting": True,
        },
    )()

    kwargs = build_llm_kwargs(args)

    assert kwargs["kv_transfer_config"] == {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "lifecycle_accounting_enabled": True,
        },
    }


def test_native_fs_tiering_preserves_strict_lifecycle_switch(tmp_path):
    args = type(
        "Args",
        (),
        {
            "model": "m",
            "dtype": "bfloat16",
            "max_model_len": 1024,
            "gpu_memory_utilization": 0.8,
            "load_format": None,
            "num_gpu_blocks_override": 128,
            "kv_offloading_size": 1.0,
            "ssd_tier_enabled": True,
            "ssd_tier_io_dir": str(tmp_path),
            "ssd_tier_cpu_blocks": 96,
            "block_size": 16,
            "native_ssd_tier_read_threads": 3,
            "native_ssd_tier_write_threads": 5,
            "lifecycle_accounting": True,
        },
    )()

    kwargs = build_llm_kwargs(args)

    extra = kwargs["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["lifecycle_accounting_enabled"] is True


def test_vllm_010_profile_disables_native_offload_kwargs():
    args = type(
        "Args",
        (),
        {
            "model": "m",
            "dtype": "bfloat16",
            "max_model_len": 1024,
            "gpu_memory_utilization": 0.8,
            "load_format": None,
            "num_gpu_blocks_override": 128,
            "kv_offloading_size": 0.0,
            "ssd_tier_enabled": False,
            "vllm_api_profile": "v0.10",
        },
    )()

    kwargs = build_llm_kwargs(args)

    assert "kv_offloading_size" not in kwargs
    assert "kv_transfer_config" not in kwargs
    assert "attention_backend" not in kwargs


def test_vllm_010_profile_rejects_native_offload_and_filters_phases():
    args = type(
        "Args",
        (),
        {
            "model": "m",
            "dtype": "bfloat16",
            "max_model_len": 1024,
            "gpu_memory_utilization": 0.8,
            "load_format": None,
            "num_gpu_blocks_override": 128,
            "kv_offloading_size": 1.0,
            "ssd_tier_enabled": False,
            "vllm_api_profile": "v0.10",
        },
    )()

    with pytest.raises(ValueError, match="no native kv_offloading_size"):
        build_llm_kwargs(args)

    phases = filter_phase_specs_for_vllm_profile(
        [
            ("baseline_vllm",),
            ("shared_prefix_only",),
            ("cpu_offload_preload_policy",),
            ("cpu_offload_background_prefetch_policy",),
            ("ttl_only_policy",),
        ],
        args,
    )
    assert [phase[0] for phase in phases] == [
        "baseline_vllm",
        "shared_prefix_only",
    ]


def test_native_trace_summary_counts_fs_tier_events(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    rows = [
        {
            "event": "fs_store_scheduled",
            "trace_id": "r1",
            "fs_store_blocks": 4,
        },
        {
            "event": "fs_store_complete",
            "trace_id": "r1",
            "fs_store_blocks": 4,
            "fs_store_success": True,
        },
        {
            "event": "fs_load_scheduled",
            "trace_id": "r1",
            "fs_load_blocks": 2,
        },
        {
            "event": "fs_load_complete",
            "trace_id": "r1",
            "fs_load_blocks": 2,
            "fs_load_success": False,
        },
        {
            "event": "store_prefix_cache_evict_requested",
            "trace_id": "r1",
            "native_store_prefix_cache_evict_blocks": 3,
            "native_store_lease_protected_blocks": 2,
        },
    ]
    trace_file.write_text(
        "\n".join(json.dumps(row) for row in rows),
        encoding="utf-8",
    )

    native_trace = read_native_trace(trace_file)
    summary = summarize_native_trace(native_trace)

    assert summary["native_fs_store_scheduled_jobs"] == 1
    assert summary["native_fs_store_completed_blocks"] == 4
    assert summary["native_fs_load_scheduled_blocks"] == 2
    assert summary["native_fs_load_failed_jobs"] == 1
    assert native_trace["r1"]["native_store_prefix_cache_evict_blocks"] == 3
    assert native_trace["r1"]["native_store_lease_protected_blocks"] == 2
    assert summary["native_store_prefix_cache_evict_blocks"] == 3
    assert summary["native_store_lease_protected_blocks"] == 2


def test_ttl_only_metadata_renews_l1_ttl_with_cost_model_at_request_start():
    metadata = build_ttl_only_application_metadata(
        phase="ttl_only_policy",
        workflow=_ttl_workflow(),
        node=_ttl_node(),
        request_id="ttl:req",
        prompt_token_count=64,
        segment_types=[
            SegmentType.L0,
            SegmentType.L1,
            SegmentType.L1,
            SegmentType.L1,
        ],
        block_size=16,
        predicted_tool_ms=300.0,
        gpu_pressure=0.9,
        current_time_ms=1000.0,
    )

    l1_segments = [
        segment for segment in metadata["kv_segments"] if segment["task_tier"] == "l1"
    ]
    l1_intents = [
        intent
        for intent in metadata["kv_policy_intents"]
        if intent["task_tier"] == "l1"
    ]

    assert {segment["ttl_state"] for segment in l1_segments} == {"ttl_protected"}
    assert metadata["ttl_model"] == "cost_benefit"
    assert all(segment["ttl_duration"] > 0 for segment in l1_segments)
    assert {intent["action"] for intent in l1_intents} == {"keep_gpu_protected"}


def test_ttl_only_metadata_can_reproduce_expired_l1_after_tool_wait():
    metadata = build_ttl_only_application_metadata(
        phase="ttl_only_policy",
        workflow=_ttl_workflow(),
        node=_ttl_node(),
        request_id="ttl:req",
        prompt_token_count=64,
        segment_types=[
            SegmentType.L0,
            SegmentType.L1,
            SegmentType.L1,
            SegmentType.L1,
        ],
        block_size=16,
        predicted_tool_ms=300.0,
        gpu_pressure=0.9,
        current_time_ms=1000.0,
        ttl_only_duration_ms=300.0,
        ttl_only_refresh_at="after_tool_wait",
    )

    l1_segments = [
        segment for segment in metadata["kv_segments"] if segment["task_tier"] == "l1"
    ]
    l1_intents = [
        intent
        for intent in metadata["kv_policy_intents"]
        if intent["task_tier"] == "l1"
    ]

    assert {segment["ttl_state"] for segment in l1_segments} == {"offload_eligible"}
    assert metadata["ttl_model"] == "fixed"
    assert {segment["ttl_duration"] for segment in l1_segments} == {300.0}
    assert {intent["action"] for intent in l1_intents} == {"offload_request"}


def test_build_v34_benchmark_metrics_exposes_phase_4_to_8_sections():
    metrics = build_v34_benchmark_metrics(
        requests=[request()],
        sidecar_events=[sidecar()],
        prefetch_requests=[
            request(
                scheduler_prefetch_started=True,
                scheduler_prefetch_completed=False,
                scheduler_prefetch_loaded_tokens=16,
            )
        ],
        overlap_events=[{"exposed_prefetch_ms": 3.0}],
        block_size=16,
        sidecar_block_bytes=256,
    )

    assert metrics["phase4_transfer"]["d2h_blocks"] == 2
    assert metrics["phase4_transfer"]["copy_bytes"] == 1024
    assert metrics["phase5_correctness"]["kv_checksum_mismatch_count"] == 0
    assert metrics["phase6_ready_gate"]["request_before_ready_count"] == 1
    assert metrics["phase7_prefetch"]["late_prefetch_count"] == 1
    assert metrics["phase8_reclaim"]["final_reclaim_count"] == 1
    assert metrics["three_level_hit_ratio"]["required_blocks"] >= 2


def test_summarize_includes_v34_metrics():
    summary = summarize(
        [request()],
        [sidecar()],
        wall_ms=11.0,
        prefetch_metrics=[],
        overlap_events=[],
        block_size=16,
        sidecar_block_bytes=256,
    )

    assert "v34_metrics" in summary
    assert summary["v34_metrics"]["phase4_transfer"]["d2h_blocks"] == 2
    assert summary["v34_metrics"]["phase8_reclaim"]["duplicate_cleanup_count"] == 1


def test_summarize_includes_ssd_adjusted_wall():
    summary = summarize(
        [request()],
        [],
        wall_ms=100.0,
        ssd_tier_summary={
            "enabled": True,
            "ssd_write_ms": 3.0,
            "ssd_read_ms": 8.0,
            "ssd_critical_restore_ms": 2.0,
            "ssd_capacity_benefit_ms": 20.0,
        },
    )

    assert summary["ssd_tier_transfer_ms"] == 11.0
    assert summary["ssd_tier_conservative_exposed_ms"] == 5.0
    assert summary["ssd_tier_capacity_benefit_ms"] == 20.0
    assert summary["ssd_adjusted_workflow_wall_ms"] == 105.0
    assert summary["ssd_net_adjusted_workflow_wall_ms"] == 85.0


def test_summarize_includes_gap_normalized_prefetch_metrics():
    summary = summarize(
        [request()],
        [],
        wall_ms=250.0,
        prefetch_metrics=[
            request(
                prefetch_mode="scheduler",
                scheduler_prefetch_started=True,
                scheduler_prefetch_completed=True,
                scheduler_prefetch_loaded_tokens=32,
                e2e_latency_ms=20.0,
            )
        ],
        overlap_events=[
            {
                "prefetch_completed": True,
                "prefetch_wall_ms": 20.0,
                "tool_gap_wall_ms": 100.0,
                "overlap_ms": 18.0,
                "exposed_prefetch_ms": 2.0,
                "wall_saved_ms": 18.0,
            }
        ],
    )

    assert summary["gap_normalized_workflow_wall_ms"] == 150.0
    assert summary["net_wall_after_overlap_ms"] == 150.0
    assert summary["prefetch_completion_ratio"] == 1.0
    assert summary["prefetch_hidden_ms"] == 18.0
    assert summary["prefetch_exposed_ms"] == 2.0


def test_summarize_counts_sequential_prefetch_as_exposed():
    summary = summarize(
        [request()],
        [],
        wall_ms=120.0,
        prefetch_metrics=[
            request(
                prefetch_mode="scheduler",
                scheduler_prefetch_started=True,
                scheduler_prefetch_completed=True,
                e2e_latency_ms=7.5,
            )
        ],
        overlap_events=[],
    )

    assert summary["gap_normalized_workflow_wall_ms"] == 120.0
    assert summary["prefetch_hidden_ms"] == 0.0
    assert summary["prefetch_exposed_ms"] == 7.5


def test_summarize_counts_coalesced_scheduler_prefetch_reuse():
    summary = summarize(
        [request()],
        [],
        wall_ms=120.0,
        prefetch_metrics=[
            request(
                prefetch_mode="scheduler",
                scheduler_prefetch_started=True,
                scheduler_prefetch_completed=True,
                scheduler_prefetch_coalesced=True,
                scheduler_prefetch_reason="coalesced with in-flight prefetch",
                scheduler_prefetch_loaded_tokens=32,
            )
        ],
    )

    assert summary["native_scheduler_prefetch_coalesced"] == 1
    assert summary["prefetch_coalesced_load_reuse"] == 1
    assert summary["prefetch_completed_load"] == 0
    assert summary["prefetch_outcome_counts"] == {"coalesced_load_reuse": 1}


def test_mean_phase_summary_includes_prefetch_cost_budget_fields():
    result = mean_phase_summary(
        [
            {
                "phases": [
                    {
                        "name": "cpu_offload_background_prefetch_policy",
                        "summary": {
                            "ssd_tier": {
                                "prefetch_admitted_blocks": 20,
                                "prefetch_cost_budget_blocks": 8,
                                "prefetch_cost_capped_events": 2,
                                "prefetch_skipped_cost_budget": 1,
                                "prefetch_estimated_transfer_ms": 12.0,
                                "prefetch_estimated_hidden_ms": 5.0,
                                "prefetch_estimated_exposed_ms": 7.0,
                                "prefetch_estimated_benefit_ms": 10.0,
                                "prefetch_critical_budget_blocks": 6,
                                "prefetch_critical_capped_events": 1,
                            }
                        },
                    }
                ]
            }
        ],
        "cpu_offload_background_prefetch_policy",
    )

    assert result["ssd_tier_prefetch_admitted_blocks_mean"] == 20
    assert result["ssd_tier_prefetch_cost_budget_blocks_mean"] == 8
    assert result["ssd_tier_prefetch_cost_capped_events_mean"] == 2
    assert result["ssd_tier_prefetch_skipped_cost_budget_mean"] == 1
    assert result["ssd_tier_prefetch_estimated_transfer_ms_mean"] == 12.0
    assert result["ssd_tier_prefetch_estimated_hidden_ms_mean"] == 5.0
    assert result["ssd_tier_prefetch_estimated_exposed_ms_mean"] == 7.0
    assert result["ssd_tier_prefetch_estimated_benefit_ms_mean"] == 10.0
    assert result["ssd_tier_prefetch_critical_budget_blocks_mean"] == 6
    assert result["ssd_tier_prefetch_critical_capped_events_mean"] == 1


def test_mean_v34_metrics_flattens_nested_numeric_values():
    first = {
        "phase4_transfer": {"d2h_blocks": 2},
        "three_level_hit_ratio": {"gpu_hit_ratio": 0.5},
    }
    second = {
        "phase4_transfer": {"d2h_blocks": 4},
        "three_level_hit_ratio": {"gpu_hit_ratio": 0.25},
    }

    result = mean_v34_metrics([first, second])

    assert result["v34_phase4_transfer_d2h_blocks_mean"] == 3.0
    assert result["v34_three_level_hit_ratio_gpu_hit_ratio_mean"] == 0.375


def test_cache_pollution_prompt_and_phase_gate():
    args = type(
        "Args",
        (),
        {
            "cache_pollution_tokens": 32,
            "cache_pollution_requests": 1,
            "cache_pollution_phases": "shared_prefix_only",
        },
    )()
    workflow = WorkflowSpec(
        record={"id": "case-0"},
        shared_text="shared prefix",
        shared_token_count=16,
        l0_token_count=4,
        nodes=[],
        cache_pollution_texts=(
            " ".join(f"agencybench_token_{index}" for index in range(40)),
        ),
    )
    prompt = build_cache_pollution_prompt(
        workflow=workflow,
        request_sequence_index=0,
        tokenizer=FakeTokenizer(),
        target_tokens=32,
    )

    assert should_run_cache_pollution("shared_prefix_only", args)
    assert not should_run_cache_pollution("baseline_vllm", args)
    assert len(FakeTokenizer().encode(prompt, add_special_tokens=False)) == 32


def test_concurrent_workload_grid_level_overrides_fixed_values():
    args = type(
        "Args",
        (),
        {
            "concurrent_workload_sweep": "low,medium,high,extreme",
            "concurrent_workload_level": "custom",
            "concurrent_workload_concurrency": 99,
            "concurrent_workload_prompt_tokens": 99,
        },
    )()

    configs = build_concurrent_workload_configs(args, [42])

    assert configs == [
        {"level": "low", "concurrency": 1, "prompt_tokens": 768, "gpu_blocks": 256},
        {"level": "medium", "concurrency": 2, "prompt_tokens": 768, "gpu_blocks": 256},
        {"level": "high", "concurrency": 4, "prompt_tokens": 768, "gpu_blocks": 256},
        {
            "level": "extreme",
            "concurrency": 4,
            "prompt_tokens": 1024,
            "gpu_blocks": 128,
        },
    ]


def test_concurrent_workload_phase_filter_selects_requested_phase():
    args = type(
        "Args",
        (),
        {
            "concurrent_workload_phases": ("cpu_offload_background_prefetch_policy"),
        },
    )()
    phase_specs = [
        ("baseline_vllm", None, None, False, "none"),
        ("cpu_offload_background_prefetch_policy", 0, None, True, "full"),
    ]

    filtered = filter_concurrent_workload_phase_specs(phase_specs, args)

    assert filtered == [
        ("cpu_offload_background_prefetch_policy", 0, None, True, "full")
    ]


def test_concurrent_workload_requests_use_agentrix_data_directory(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "agentboard.jsonl").write_text(
        json.dumps(
            {
                "domain": "blockworld",
                "instruction": "Move blocks using stack and unstack actions.",
                "examples": ["Goal: b1 is on b2. Observation: b1 is clear."],
                "task": "pddl_vanilla_prompt",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (data_dir / "swebench_verified.jsonl").write_text(
        json.dumps(
            {
                "repo": "demo/repo",
                "instance_id": "demo-1",
                "base_commit": "abc",
                "problem_statement": "Fix the failing parser regression.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    texts, source_indices = load_concurrent_workload_requests(
        data_dir,
        tokenizer=FakeTokenizer(),
        min_subtasks=3,
        target_tokens=9,
        count=2,
        seed=2,
    )

    assert len(texts) == 2
    assert sorted(source_indices) == [0, 1]
    assert all(
        len(FakeTokenizer().encode(text, add_special_tokens=False)) <= 9
        for text in texts
    )
    assert any("parser" in text for text in texts)
    assert any("blocks" in text or "Goal:" in text for text in texts)


def test_concurrent_workload_summary_reports_throughput_and_percentiles():
    metrics = [
        request(prompt_tokens=10, output_tokens=2, e2e_latency_ms=10.0),
        request(prompt_tokens=10, output_tokens=2, e2e_latency_ms=20.0),
        request(prompt_tokens=10, output_tokens=2, e2e_latency_ms=30.0),
    ]

    summary = build_concurrent_workload_summary(
        metrics=metrics,
        wall_ms=1000.0,
        batch_events=[{"wall_ms": 1000.0}],
        concurrency=3,
        source_indices=(4, 5, 6),
        repeat=1,
    )

    assert summary["main_metric_scope"] == "concurrent_workload"
    assert summary["workload_requests_per_second"] == 3.0
    assert summary["workload_tokens_per_second"] == 36.0
    assert summary["workload_p50_e2e_latency_ms"] == 20.0
    assert summary["workload_p95_e2e_latency_ms"] == 29.0
    assert summary["concurrent_workload_execution_batch_size"] == 3
    assert summary["concurrent_workload_execution_batch_capped"] is False
    assert summary["concurrent_workload_source_indices"] == [4, 5, 6]


def test_concurrent_workload_execution_batch_size_caps_logical_concurrency():
    args = type(
        "Args",
        (),
        {
            "concurrent_workload_concurrency": 4,
            "concurrent_workload_execution_batch_size": 1,
        },
    )()

    assert concurrent_workload_execution_batch_size(args) == 1

    args.concurrent_workload_execution_batch_size = 0
    assert concurrent_workload_execution_batch_size(args) == 4

    args.concurrent_workload_execution_batch_size = 8
    assert concurrent_workload_execution_batch_size(args) == 4


def test_concurrent_workload_summary_reports_capped_execution_batch():
    summary = build_concurrent_workload_summary(
        metrics=[request(prompt_tokens=10, output_tokens=2, e2e_latency_ms=10.0)],
        wall_ms=1000.0,
        batch_events=[{"wall_ms": 1000.0}],
        concurrency=4,
        execution_batch_size=1,
        source_indices=(4,),
        repeat=1,
    )

    assert summary["concurrent_workload_concurrency"] == 4
    assert summary["concurrent_workload_execution_batch_size"] == 1
    assert summary["concurrent_workload_execution_batch_capped"] is True


def test_concurrent_workload_prefetch_only_runs_for_repeated_background_phase():
    args = type(
        "Args",
        (),
        {"concurrent_workload_prefetch_before_repeat": True},
    )()

    assert not should_prefetch_concurrent_workload_before_repeat(
        phase="cpu_offload_background_prefetch_policy",
        args=args,
        repeat_index=0,
        native_offload_enabled=True,
    )
    assert should_prefetch_concurrent_workload_before_repeat(
        phase="cpu_offload_background_prefetch_policy",
        args=args,
        repeat_index=1,
        native_offload_enabled=True,
    )
    assert not should_prefetch_concurrent_workload_before_repeat(
        phase="shared_prefix_only",
        args=args,
        repeat_index=1,
        native_offload_enabled=True,
    )
    assert not should_prefetch_concurrent_workload_before_repeat(
        phase="cpu_offload_background_prefetch_policy",
        args=args,
        repeat_index=1,
        native_offload_enabled=False,
    )


def test_concurrent_workload_prefetch_limit_defaults_to_batch_size():
    args = type(
        "Args",
        (),
        {"concurrent_workload_prefetch_max_requests": 0},
    )()

    assert concurrent_workload_prefetch_limit(args=args, request_count=4) == 4

    args.concurrent_workload_prefetch_max_requests = 2
    assert concurrent_workload_prefetch_limit(args=args, request_count=4) == 2
    assert concurrent_workload_prefetch_limit(args=args, request_count=1) == 1


def test_concurrent_workload_stable_request_id_uses_source_identity():
    node = DAGNode(
        node_id="workload_0",
        agent_id="agentrix_concurrent",
        node_type="concurrent_request",
        deps=(),
        segment_type=SegmentType.L1,
    )

    assert (
        concurrent_workload_stable_request_id(
            phase="cpu_offload_background_prefetch_policy",
            node=node,
            source_index=7,
        )
        == "cpu_offload_background_prefetch_policy:workload_0:source7"
    )


def test_build_workflow_groups_all_agencybench_subtasks_into_dag_branches():
    record = {
        "category": "planning",
        "scenario": "complete every listed task",
        "scenario_id": "case-1",
        "subtask_count": 5,
        "subtask1": "Query: collect requirements",
        "subtask2": "Query: draft plan",
        "subtask3": "Query: execute plan",
        "subtask4": "Query: verify result",
        "subtask5": "Query: report status",
    }

    workflow = build_workflow(
        record,
        tokenizer=FakeTokenizer(),
        target_shared_tokens=128,
        branches=2,
    )
    branch_text = "\n\n".join(
        node.segment_text for node in workflow.nodes if node.node_type == "branch"
    )

    assert sum(1 for node in workflow.nodes if node.node_type == "branch") == 2
    for index in range(1, 6):
        assert record[f"subtask{index}"] in branch_text
    assert "report status" in branch_text


def test_build_workflow_adapts_swebench_record_into_dag_input():
    record = {
        "repo": "sympy/sympy",
        "instance_id": "sympy-1",
        "base_commit": "abc123",
        "problem_statement": "Fix Rational string division.",
        "FAIL_TO_PASS": '["test_issue"]',
        "PASS_TO_PASS": '["test_existing"]',
    }

    workflow = build_workflow(
        record,
        tokenizer=FakeTokenizer(),
        target_shared_tokens=128,
        branches=2,
    )
    branch_text = "\n\n".join(
        node.segment_text for node in workflow.nodes if node.node_type == "branch"
    )

    assert "sympy/sympy" in workflow.shared_text
    assert "sympy-1" in workflow.shared_text
    assert "Fix Rational string division." in branch_text
    assert '["test_issue"]' in branch_text
    assert '["test_existing"]' in branch_text
    assert workflow.nodes[-1].node_type == "reviewer"


def test_output_consistency_guardrail_detects_phase_mismatch():
    from offload.benchmarks.dag_policy.guardrails import (
        build_output_consistency_guardrail,
        output_digest_by_node,
    )

    baseline = output_digest_by_node({"planner": "plan", "agent_1": "answer"})
    matching = output_digest_by_node({"planner": "plan", "agent_1": "answer"})
    mismatched = output_digest_by_node({"planner": "plan", "agent_1": "changed"})

    audit = build_output_consistency_guardrail(
        [
            {"name": "baseline_vllm", "output_digest_by_node": baseline},
            {"name": "shared_prefix_only", "output_digest_by_node": matching},
            {
                "name": "cpu_offload_background_prefetch_policy",
                "output_digest_by_node": mismatched,
            },
        ]
    )

    assert not audit["valid_output_consistency"]
    assert audit["phase_results"]["shared_prefix_only"]["passed"]
    assert not audit["phase_results"]["cpu_offload_background_prefetch_policy"][
        "passed"
    ]
    assert audit["phase_results"]["cpu_offload_background_prefetch_policy"][
        "mismatched_nodes"
    ] == ["agent_1"]


def test_final_accuracy_guardrail_preserves_relative_acc_vs_vanilla():
    from offload.benchmarks.dag_policy.guardrails import (
        build_final_accuracy_guardrail,
        build_output_consistency_guardrail,
        output_digest_by_node,
    )

    baseline = output_digest_by_node({"planner": "plan", "agent_1": "answer"})
    phases = [
        {"name": "baseline_vllm", "output_digest_by_node": baseline},
        {"name": "shared_prefix_only", "output_digest_by_node": dict(baseline)},
        {"name": "cpu_offload_preload_policy", "output_digest_by_node": dict(baseline)},
    ]
    case = {
        "dag_input_fidelity_audit": {"valid_dag_input_fidelity": True},
        "output_consistency_guardrail": build_output_consistency_guardrail(phases),
        "phases": phases,
    }

    audit = build_final_accuracy_guardrail(case)

    assert audit["valid_final_accuracy_guardrail"]
    assert audit["relative_acc_preserved"]
    assert audit["acc_delta_vs_vanilla"] == 0.0
    assert not audit["absolute_accuracy_scored"]
    assert audit["phase_accuracy"]["shared_prefix_only"]["equal_to_vanilla"]


def test_final_accuracy_guardrail_fails_on_output_mismatch():
    from offload.benchmarks.dag_policy.guardrails import (
        build_final_accuracy_guardrail,
        build_output_consistency_guardrail,
        output_digest_by_node,
    )

    phases = [
        {
            "name": "baseline_vllm",
            "output_digest_by_node": output_digest_by_node({"planner": "plan"}),
        },
        {
            "name": "cpu_offload_background_prefetch_policy",
            "output_digest_by_node": output_digest_by_node({"planner": "changed"}),
        },
    ]
    case = {
        "dag_input_fidelity_audit": {"valid_dag_input_fidelity": True},
        "output_consistency_guardrail": build_output_consistency_guardrail(phases),
        "phases": phases,
    }

    audit = build_final_accuracy_guardrail(case)

    assert not audit["valid_final_accuracy_guardrail"]
    assert audit["acc_delta_vs_vanilla"] is None
    assert audit["failures"] == ["final_output_consistency_failed"]
    assert not audit["phase_accuracy"]["cpu_offload_background_prefetch_policy"][
        "equal_to_vanilla"
    ]


def test_final_accuracy_guardrail_uses_reviewer_final_output_for_acc():
    from offload.benchmarks.dag_policy.guardrails import (
        build_final_accuracy_guardrail,
        build_output_consistency_guardrail,
        output_digest_by_node,
    )

    phases = [
        {
            "name": "baseline_vllm",
            "output_digest_by_node": output_digest_by_node(
                {"planner": "plan", "agent_1": "draft", "reviewer": "final"}
            ),
        },
        {
            "name": "shared_prefix_only",
            "output_digest_by_node": output_digest_by_node(
                {"planner": "changed", "agent_1": "changed", "reviewer": "final"}
            ),
        },
    ]
    output_audit = build_output_consistency_guardrail(phases)
    case = {
        "dag_input_fidelity_audit": {"valid_dag_input_fidelity": True},
        "output_consistency_guardrail": output_audit,
        "phases": phases,
    }

    audit = build_final_accuracy_guardrail(case)

    assert not output_audit["valid_output_consistency"]
    assert output_audit["valid_final_output_consistency"]
    assert audit["valid_final_accuracy_guardrail"]
    assert audit["phase_accuracy"]["shared_prefix_only"][
        "final_output_equal_to_vanilla"
    ]
    assert not audit["phase_accuracy"]["shared_prefix_only"][
        "intermediate_output_equal_to_vanilla"
    ]


def test_agentrix_dag_adapter_renders_original_prompt_and_compares_output():
    from offload.benchmarks.agentrix_dag_adapter import (
        build_original_vs_dag_output_guardrail,
        render_original_agentrix_prompt,
    )

    record = {
        "version": "v2",
        "category": "Backend",
        "scenario": "scenario1",
        "scenario_id": 1,
        "subtask_count": 2,
        "subtask1": "Build login.",
        "subtask2": "Add friends.",
    }

    prompt = render_original_agentrix_prompt(record)
    audit = build_original_vs_dag_output_guardrail(
        original_output="same answer",
        dag_outputs_by_node={"reviewer": "same answer"},
    )
    normalized = build_original_vs_dag_output_guardrail(
        original_output=" Same   Answer ",
        dag_outputs_by_node={"reviewer": "same answer"},
    )
    semantic = build_original_vs_dag_output_guardrail(
        original_output="Plan all subtasks.",
        dag_outputs_by_node={"reviewer": "Complete every subtask."},
        semantic_evaluator={
            "name": "llm_judge",
            "equivalent": True,
            "confidence": 0.91,
            "reason": "same task-level answer",
        },
    )
    mismatch = build_original_vs_dag_output_guardrail(
        original_output="same answer",
        dag_outputs_by_node={"reviewer": "different answer"},
    )

    assert "Build login." in prompt
    assert "Add friends." in prompt
    assert "Final answer contract" in prompt
    assert audit["valid_original_dag_output_equivalence"]
    assert normalized["valid_original_dag_output_equivalence"]
    assert normalized["normalized_match"]
    assert semantic["valid_original_dag_output_equivalence"]
    assert semantic["semantic_equivalent"]
    assert not mismatch["valid_original_dag_output_equivalence"]
    assert mismatch["failures"] == ["original_dag_output_mismatch"]


def test_final_accuracy_guardrail_fails_on_original_dag_mismatch():
    from offload.benchmarks.dag_policy.guardrails import (
        build_final_accuracy_guardrail,
        build_output_consistency_guardrail,
        output_digest_by_node,
    )

    baseline = output_digest_by_node({"reviewer": "dag answer"})
    phases = [
        {"name": "baseline_vllm", "output_digest_by_node": baseline},
        {"name": "shared_prefix_only", "output_digest_by_node": dict(baseline)},
    ]
    case = {
        "dag_input_fidelity_audit": {"valid_dag_input_fidelity": True},
        "output_consistency_guardrail": build_output_consistency_guardrail(phases),
        "original_vs_dag_output_guardrail": {
            "comparison": "original_prompt_output_vs_dag_final_output",
            "valid_original_dag_output_equivalence": False,
        },
    }

    audit = build_final_accuracy_guardrail(case)

    assert not audit["valid_final_accuracy_guardrail"]
    assert audit["adapter_output_equivalence_valid"] is False
    assert "original_dag_output_mismatch" in audit["failures"]


def test_comparisons_include_cpu_dram_offloading_baseline():
    def phase(name, workflow_wall_ms, cache_hit_ratio=0.0):
        return {
            "name": name,
            "summary": {
                "workflow_wall_ms": workflow_wall_ms,
                "gap_normalized_workflow_wall_ms": workflow_wall_ms,
                "foreground_sum_e2e_latency_ms": workflow_wall_ms,
                "total_computed_prompt_tokens": 100,
                "cache_hit_ratio": cache_hit_ratio,
            },
        }

    comparisons = build_comparisons(
        [
            phase("baseline_vllm", 100.0),
            phase("shared_prefix_only", 80.0, cache_hit_ratio=0.2),
            phase("cpu_dram_offloading_baseline", 70.0, cache_hit_ratio=0.3),
            phase("cpu_capacity_limited_baseline", 90.0, cache_hit_ratio=0.25),
            phase("ttl_only_policy", 60.0, cache_hit_ratio=0.4),
            phase("cpu_offload_preload_policy", 50.0, cache_hit_ratio=0.5),
            phase("cpu_offload_background_prefetch_policy", 45.0, cache_hit_ratio=0.6),
        ]
    )

    assert (
        comparisons["cpu_dram_offloading_vs_baseline"]["workflow_wall_speedup"]
        == 1.4286
    )
    assert comparisons["policy_vs_cpu_dram_offloading"]["workflow_wall_speedup"] == 1.4
    assert (
        comparisons["background_prefetch_vs_cpu_dram_offloading"][
            "workflow_wall_speedup"
        ]
        == 1.5556
    )
    assert comparisons["ttl_only_vs_baseline"]["workflow_wall_speedup"] == 1.6667
    assert (
        comparisons["ttl_only_vs_cpu_dram_offloading"]["workflow_wall_speedup"]
        == 1.1667
    )
    assert comparisons["policy_vs_ttl_only"]["workflow_wall_speedup"] == 1.2
    assert comparisons["policy_vs_cpu_capacity_limited"]["workflow_wall_speedup"] == 1.8


def test_comparisons_include_gap_normalized_speedup():
    def phase(name, workflow_wall_ms, gap_wall_ms):
        return {
            "name": name,
            "summary": {
                "workflow_wall_ms": workflow_wall_ms,
                "gap_normalized_workflow_wall_ms": gap_wall_ms,
                "total_computed_prompt_tokens": 100,
                "cache_hit_ratio": 0.0,
            },
        }

    phases = [
        phase("baseline_vllm", 100.0, 100.0),
        phase("shared_prefix_only", 80.0, 80.0),
        phase("cpu_offload_preload_policy", 70.0, 70.0),
        {
            "name": "cpu_offload_background_prefetch_policy",
            "summary": {
                "workflow_wall_ms": 250.0,
                "gap_normalized_workflow_wall_ms": 50.0,
                "total_computed_prompt_tokens": 50,
                "cache_hit_ratio": 0.5,
            },
        },
    ]

    comparisons = build_comparisons(phases)

    assert (
        comparisons["background_prefetch_vs_baseline"]["workflow_wall_speedup"] == 0.4
    )
    assert (
        comparisons["background_prefetch_vs_baseline"][
            "gap_normalized_workflow_wall_speedup"
        ]
        == 2.0
    )
