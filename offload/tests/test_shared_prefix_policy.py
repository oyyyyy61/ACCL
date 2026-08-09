import json
import os
from pathlib import Path

import pytest

from offload import (
    BenchmarkSegment,
    SegmentAction,
    SegmentType,
    SharedPrefixPolicy,
    SharedPrefixPolicyConfig,
    build_agencybench_segments,
    estimate_shared_prefix_savings,
    load_tokenizer,
    map_segments_to_token_blocks,
)
from offload.core.types import KVBlockEntry, KVLocation

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = Path(
    os.environ.get(
        "ACCL_TEST_TOKENIZER_PATH",
        REPOSITORY_ROOT / "models/Qwen3-0.6B",
    )
).expanduser()
DATA_ROOT = Path(
    os.environ.get("ACCL_DATA_ROOT", REPOSITORY_ROOT / "datasets")
).expanduser()
AGENCYBENCH_JSONL = DATA_ROOT / "agencybench_v2.jsonl"


def _tokenizer():
    if not TOKENIZER_PATH.is_dir():
        pytest.skip(f"optional Qwen3-0.6B tokenizer is unavailable: {TOKENIZER_PATH}")
    pytest.importorskip("transformers")
    return load_tokenizer(str(TOKENIZER_PATH))


def _entry(
    logical_block_id: int,
    segment_type: SegmentType,
    ref_count: int,
) -> KVBlockEntry:
    return KVBlockEntry(
        request_id="req0",
        agent_id="planner",
        logical_block_id=logical_block_id,
        location=KVLocation.GPU,
        gpu_block_id=logical_block_id,
        cpu_block_id=None,
        segment_type=segment_type,
        ref_count=ref_count,
    )


def _agency_record() -> dict[str, object]:
    with AGENCYBENCH_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record.get("subtask_count", 0) or 0) >= 3:
                return record
    raise RuntimeError("no AgencyBench record found")


def test_shared_prefix_policy_always_protects_l0_until_workflow_finished():
    policy = SharedPrefixPolicy()
    entry = _entry(0, SegmentType.L0, ref_count=32)

    active = policy.decide(entry, recompute_cost_tokens=2048)
    finished = policy.decide(entry, workflow_finished=True)

    assert active.action_hint == SegmentAction.PROTECT
    assert active.shared_score == 1.0
    assert finished.action_hint == SegmentAction.MARK_RECLAIMABLE


def test_shared_prefix_policy_protects_high_fanout_l1():
    policy = SharedPrefixPolicy()
    entry = _entry(1, SegmentType.L1, ref_count=8)

    decision = policy.decide(entry, recompute_cost_tokens=2048)

    assert decision.action_hint == SegmentAction.PROTECT
    assert decision.shared_score >= 0.85


def test_shared_prefix_policy_offloads_l1_under_pressure_when_score_is_medium():
    policy = SharedPrefixPolicy(
        SharedPrefixPolicyConfig(
            protect_threshold=0.9,
            keep_gpu_threshold=0.65,
            high_pressure_threshold=0.8,
        )
    )
    entry = _entry(1, SegmentType.L1, ref_count=2)

    low_pressure = policy.decide(entry, gpu_pressure=0.2)
    high_pressure = policy.decide(entry, gpu_pressure=0.95)

    assert low_pressure.action_hint == SegmentAction.KEEP_GPU
    assert high_pressure.action_hint == SegmentAction.OFFLOAD_CPU


def test_shared_prefix_policy_marks_medium_l1_eligible_without_pressure():
    policy = SharedPrefixPolicy(
        SharedPrefixPolicyConfig(
            protect_threshold=0.95,
            keep_gpu_threshold=0.9,
            offload_threshold=0.35,
            high_pressure_threshold=0.8,
        )
    )
    entry = _entry(1, SegmentType.L1, ref_count=2)

    decision = policy.decide(entry, gpu_pressure=0.2)

    assert decision.action_hint == SegmentAction.OFFLOAD_ELIGIBLE


def test_shared_prefix_policy_does_not_claim_l2_cache():
    policy = SharedPrefixPolicy()
    entry = _entry(2, SegmentType.L2_RESUME, ref_count=1)

    decision = policy.decide(entry, recompute_cost_tokens=4096)

    assert decision.action_hint == SegmentAction.KEEP_GPU
    assert decision.shared_score == 0.0


def test_shared_prefix_savings_uses_real_tokenizer_blocks():
    record = _agency_record()
    segments = build_agencybench_segments(record, active_subtask_index=2)
    mapping = map_segments_to_token_blocks(
        segments,
        _tokenizer(),
        block_size=16,
    )
    savings = estimate_shared_prefix_savings(
        mapping,
        reuse_count=int(record["subtask_count"]) - 1,
    )

    assert savings.shared_token_count > 0
    assert savings.protected_block_count > 0
    assert savings.saved_recompute_tokens == savings.baseline_recompute_tokens
    assert savings.saved_ratio == 1.0


def test_shared_prefix_savings_counts_only_l0_l1_segments():
    mapping = map_segments_to_token_blocks(
        [
            BenchmarkSegment("l0", "global", SegmentType.L0),
            BenchmarkSegment("l1", "agent role", SegmentType.L1),
            BenchmarkSegment("l2", "local task", SegmentType.L2_RESUME),
        ],
        _tokenizer(),
        block_size=16,
    )
    expected_shared_tokens = sum(
        span.token_count
        for span in mapping.segment_spans
        if span.segment_type in {SegmentType.L0, SegmentType.L1}
    )

    savings = estimate_shared_prefix_savings(mapping, reuse_count=3)

    assert savings.shared_token_count == expected_shared_tokens
    assert savings.baseline_recompute_tokens == expected_shared_tokens * 3
