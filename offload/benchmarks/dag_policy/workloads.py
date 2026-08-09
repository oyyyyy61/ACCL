"""Agentrix record loading and DAG workload construction."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from offload.benchmarks.benchmark_layering import (
    BenchmarkSegment,
    build_agencybench_segments,
)
from offload.benchmarks.dag_policy.models import DAGNode, WorkflowSpec
from offload.core.types import SegmentType


def load_agency_record(
    path: Path, sample_index: int, min_subtasks: int
) -> dict[str, Any]:
    if path.is_dir():
        records = load_agentrix_workload_records(
            path,
            min_subtasks=min_subtasks,
            excluded_agencybench_index=None,
        )
        if sample_index < len(records):
            return records[sample_index][1]
        raise RuntimeError(f"no Agentrix record at index {sample_index}: {path}")

    matches: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            is_agencybench = "subtask_count" in record and any(
                f"subtask{index}" in record for index in range(1, 6)
            )
            if (
                not is_agencybench
                or int(record.get("subtask_count", 0) or 0) >= min_subtasks
            ):
                matches.append(record)
            if len(matches) > sample_index:
                return matches[sample_index]
    raise RuntimeError(f"no Agentrix record at filtered index {sample_index}")


def load_cache_pollution_texts(
    path: Path,
    *,
    tokenizer: Any,
    min_subtasks: int,
    sample_index: int,
    target_tokens: int,
    count: int,
) -> tuple[str, ...]:
    if count <= 0:
        return ()
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open(encoding="utf-8") as handle:
        filtered_index = 0
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record.get("subtask_count", 0) or 0) < min_subtasks:
                continue
            records.append((filtered_index, record))
            filtered_index += 1
    if len(records) <= 1:
        raise RuntimeError(
            "cache pollution requires at least two usable Agentrix benchmark records"
        )

    ordered_records = records[sample_index + 1 :] + records[:sample_index]
    texts: list[str] = []
    for _, record in ordered_records:
        try:
            segments = build_agencybench_segments(
                record,
                active_subtask_index=2,
                dead_subtask_index=int(record["subtask_count"]),
            )
        except (KeyError, ValueError):
            continue
        source_text = "\n\n".join(
            segment.text for segment in segments if segment.text.strip()
        )
        if not source_text.strip():
            continue
        texts.append(fit_text_to_tokens(source_text, target_tokens, tokenizer))
        if len(texts) >= count:
            return tuple(texts)
    raise RuntimeError(
        f"only found {len(texts)} Agentrix benchmark pollution prompts, need {count}"
    )


def load_concurrent_workload_requests(
    path: Path,
    *,
    tokenizer: Any,
    min_subtasks: int,
    target_tokens: int,
    count: int,
    seed: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    if count <= 0:
        return (), ()
    records = load_agentrix_workload_records(
        path,
        min_subtasks=min_subtasks,
        excluded_agencybench_index=None,
    )
    if not records:
        raise RuntimeError("concurrent workload requires usable Agentrix records")

    rng = random.Random(seed)
    ordered_records = records[:]
    rng.shuffle(ordered_records)
    prompts: list[str] = []
    source_indices: list[int] = []
    cursor = 0
    while len(prompts) < count:
        source_index, record = ordered_records[cursor % len(ordered_records)]
        cursor += 1
        source_text = agentrix_record_to_workload_text(record)
        if not source_text.strip():
            continue
        prompts.append(fit_text_to_tokens(source_text, target_tokens, tokenizer))
        source_indices.append(source_index)
        if cursor > len(ordered_records) * max(2, count + 1):
            break
    if len(prompts) < count:
        raise RuntimeError(
            f"only found {len(prompts)} Agentrix workload prompts, need {count}"
        )
    return tuple(prompts), tuple(source_indices)


def load_agentrix_workload_records(
    path: Path,
    *,
    min_subtasks: int,
    excluded_agencybench_index: int | None,
) -> list[tuple[int, dict[str, Any]]]:
    jsonl_paths = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    if not jsonl_paths:
        raise FileNotFoundError(f"no Agentrix benchmark JSONL files found: {path}")
    records: list[tuple[int, dict[str, Any]]] = []
    global_index = 0
    for jsonl_path in jsonl_paths:
        agency_filtered_index = 0
        with jsonl_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{jsonl_path}:{line_number}: invalid JSON"
                    ) from exc
                is_agencybench = "subtask_count" in record and any(
                    f"subtask{index}" in record for index in range(1, 6)
                )
                if is_agencybench:
                    if int(record.get("subtask_count", 0) or 0) < min_subtasks:
                        continue
                    source_index = global_index
                    global_index += 1
                    if agency_filtered_index == excluded_agencybench_index:
                        agency_filtered_index += 1
                        continue
                    agency_filtered_index += 1
                else:
                    source_index = global_index
                    global_index += 1
                records.append((source_index, record))
    return records


def agentrix_record_to_workload_text(record: dict[str, Any]) -> str:
    if "problem_statement" in record:
        return "\n\n".join(
            str(record.get(key, "") or "")
            for key in (
                "repo",
                "instance_id",
                "base_commit",
                "problem_statement",
                "FAIL_TO_PASS",
                "PASS_TO_PASS",
            )
            if str(record.get(key, "") or "").strip()
        )
    parts = [
        str(record.get("category", "") or ""),
        str(record.get("scenario", "") or ""),
        str(record.get("scenario_id", "") or ""),
    ]
    subtask_count = int(record.get("subtask_count", 0) or 0)
    parts.extend(
        str(record.get(f"subtask{index}", "") or "")
        for index in range(1, subtask_count + 1)
        if str(record.get(f"subtask{index}", "") or "").strip()
    )
    text = "\n\n".join(part for part in parts if part.strip())
    if text.strip():
        return text
    return "\n\n".join(flatten_agentrix_text_values(record))


def flatten_agentrix_text_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        texts: list[str] = []
        for item in value:
            texts.extend(flatten_agentrix_text_values(item))
        return texts
    if isinstance(value, dict):
        texts = []
        preferred_keys = (
            "instruction",
            "examples",
            "goal",
            "query",
            "question",
            "task",
            "task_id",
            "domain",
            "agent",
        )
        seen = set()
        for key in preferred_keys:
            if key in value:
                texts.extend(flatten_agentrix_text_values(value[key]))
                seen.add(key)
        for key, item in value.items():
            if key not in seen:
                texts.extend(flatten_agentrix_text_values(item))
        return texts
    return []


def build_workflow(
    record: dict[str, Any],
    tokenizer: Any,
    target_shared_tokens: int,
    branches: int,
) -> WorkflowSpec:
    if "problem_statement" in record:
        return build_swebench_workflow(
            record=record,
            tokenizer=tokenizer,
            target_shared_tokens=target_shared_tokens,
            branches=branches,
        )
    if not (
        "subtask_count" in record
        and any(f"subtask{index}" in record for index in range(1, 6))
    ):
        return build_generic_agentrix_workflow(
            record=record,
            tokenizer=tokenizer,
            target_shared_tokens=target_shared_tokens,
            branches=branches,
        )
    return build_agencybench_workflow(
        record=record,
        tokenizer=tokenizer,
        target_shared_tokens=target_shared_tokens,
        branches=branches,
    )


def build_agencybench_workflow(
    *,
    record: dict[str, Any],
    tokenizer: Any,
    target_shared_tokens: int,
    branches: int,
) -> WorkflowSpec:
    segments = build_agencybench_segments(
        record,
        active_subtask_index=2,
        dead_subtask_index=None,
        mark_dead_subtask=False,
    )
    shared_segments = [
        segment
        for segment in segments
        if segment.segment_type in {SegmentType.L0, SegmentType.L1}
    ]
    shared_seed = "\n\n".join(segment.text for segment in shared_segments)
    shared_text = fit_text_to_tokens(shared_seed, target_shared_tokens, tokenizer)
    shared_token_count = len(tokenizer.encode(shared_text, add_special_tokens=False))
    l0_token_count = min(
        len(tokenizer.encode(shared_segments[0].text, add_special_tokens=False)),
        shared_token_count,
    )

    l2_segments = [
        segment
        for segment in segments
        if segment.segment_type
        in {SegmentType.L2_HISTORY, SegmentType.L2_RESUME, SegmentType.L2_DEAD}
    ]
    if not l2_segments:
        raise RuntimeError("record has no usable branch segments")
    branch_groups = group_segments_for_dag_branches(l2_segments, branches)

    nodes = [
        DAGNode(
            node_id="planner",
            agent_id="planner",
            node_type="planner",
            deps=(),
            segment_type=SegmentType.L1,
        )
    ]
    for index, group in enumerate(branch_groups, 1):
        segment_type = strongest_branch_segment_type(group)
        segment_text = "\n\n".join(
            f"{segment.name}:\n{segment.text}" for segment in group
        )
        nodes.append(
            DAGNode(
                node_id=f"agent_{index}",
                agent_id=f"agent_{index}",
                node_type="branch",
                deps=("planner",),
                segment_text=segment_text,
                segment_type=segment_type,
            )
        )
    nodes.append(
        DAGNode(
            node_id="reviewer",
            agent_id="reviewer",
            node_type="reviewer",
            deps=tuple(node.node_id for node in nodes if node.node_type == "branch"),
            segment_type=SegmentType.L2_RESUME,
        )
    )
    return WorkflowSpec(
        record=record,
        shared_text=shared_text,
        shared_token_count=shared_token_count,
        l0_token_count=l0_token_count,
        nodes=nodes,
    )


def build_swebench_workflow(
    *,
    record: dict[str, Any],
    tokenizer: Any,
    target_shared_tokens: int,
    branches: int,
) -> WorkflowSpec:
    shared_seed = "\n".join(
        item
        for item in (
            "Agentrix software-repair DAG workflow.",
            f"repo={record.get('repo', '')}",
            f"instance_id={record.get('instance_id', '')}",
            f"base_commit={record.get('base_commit', '')}",
            "Analyze root cause, affected behavior, validation plan, and fix strategy.",
        )
        if item.strip()
    )
    shared_text = fit_text_to_tokens(shared_seed, target_shared_tokens, tokenizer)
    shared_token_count = len(tokenizer.encode(shared_text, add_special_tokens=False))
    l0_token_count = min(max(1, shared_token_count // 2), shared_token_count)
    segments = [
        BenchmarkSegment(
            "problem_statement",
            str(record.get("problem_statement", "") or ""),
            SegmentType.L2_RESUME,
        ),
        BenchmarkSegment(
            "fail_to_pass",
            str(record.get("FAIL_TO_PASS", "") or ""),
            SegmentType.L2_RESUME,
        ),
        BenchmarkSegment(
            "pass_to_pass",
            str(record.get("PASS_TO_PASS", "") or ""),
            SegmentType.L2_HISTORY,
        ),
    ]
    segments = [segment for segment in segments if segment.text.strip()]
    if not segments:
        segments = [
            BenchmarkSegment(
                "record_payload",
                agentrix_record_to_workload_text(record),
                SegmentType.L2_RESUME,
            )
        ]
    return workflow_from_branch_segments(
        record=record,
        shared_text=shared_text,
        shared_token_count=shared_token_count,
        l0_token_count=l0_token_count,
        branch_segments=segments,
        branches=branches,
    )


def build_generic_agentrix_workflow(
    *,
    record: dict[str, Any],
    tokenizer: Any,
    target_shared_tokens: int,
    branches: int,
) -> WorkflowSpec:
    shared_seed = "\n".join(
        str(record.get(key, "") or "")
        for key in ("domain", "agent", "task", "task_id")
        if str(record.get(key, "") or "").strip()
    )
    if not shared_seed.strip():
        shared_seed = "Agentrix generic DAG workflow."
    shared_text = fit_text_to_tokens(shared_seed, target_shared_tokens, tokenizer)
    shared_token_count = len(tokenizer.encode(shared_text, add_special_tokens=False))
    l0_token_count = min(max(1, shared_token_count // 2), shared_token_count)
    payloads = flatten_agentrix_text_values(record)
    branch_segments = [
        BenchmarkSegment(f"payload_{index}", text, SegmentType.L2_RESUME)
        for index, text in enumerate(payloads, 1)
        if text.strip()
    ]
    if not branch_segments:
        branch_segments = [
            BenchmarkSegment(
                "record_payload",
                json.dumps(record, ensure_ascii=False, sort_keys=True),
                SegmentType.L2_RESUME,
            )
        ]
    return workflow_from_branch_segments(
        record=record,
        shared_text=shared_text,
        shared_token_count=shared_token_count,
        l0_token_count=l0_token_count,
        branch_segments=branch_segments,
        branches=branches,
    )


def workflow_from_branch_segments(
    *,
    record: dict[str, Any],
    shared_text: str,
    shared_token_count: int,
    l0_token_count: int,
    branch_segments: list[BenchmarkSegment],
    branches: int,
) -> WorkflowSpec:
    if not branch_segments:
        raise RuntimeError("DAG workflow requires at least one branch segment")
    branch_groups = group_segments_for_dag_branches(branch_segments, branches)
    nodes = [DAGNode("planner", "planner", "planner", (), segment_type=SegmentType.L1)]
    for index, group in enumerate(branch_groups, 1):
        nodes.append(
            DAGNode(
                node_id=f"agent_{index}",
                agent_id=f"agent_{index}",
                node_type="branch",
                deps=("planner",),
                segment_text="\n\n".join(
                    f"{segment.name}:\n{segment.text}" for segment in group
                ),
                segment_type=strongest_branch_segment_type(group),
            )
        )
    nodes.append(
        DAGNode(
            node_id="reviewer",
            agent_id="reviewer",
            node_type="reviewer",
            deps=tuple(node.node_id for node in nodes if node.node_type == "branch"),
            segment_type=SegmentType.L2_RESUME,
        )
    )
    return WorkflowSpec(
        record=record,
        shared_text=shared_text,
        shared_token_count=shared_token_count,
        l0_token_count=l0_token_count,
        nodes=nodes,
    )


def group_segments_for_dag_branches(
    segments: list[BenchmarkSegment],
    branches: int,
) -> list[list[BenchmarkSegment]]:
    branch_count = min(max(1, int(branches)), len(segments))
    groups: list[list[BenchmarkSegment]] = [[] for _ in range(branch_count)]
    for index, segment in enumerate(segments):
        group_index = min(branch_count - 1, index * branch_count // len(segments))
        groups[group_index].append(segment)
    return [group for group in groups if group]


def strongest_branch_segment_type(segments: list[BenchmarkSegment]) -> SegmentType:
    types = {segment.segment_type for segment in segments}
    if SegmentType.L2_RESUME in types:
        return SegmentType.L2_RESUME
    if SegmentType.L2_HISTORY in types:
        return SegmentType.L2_HISTORY
    if SegmentType.L2_DEAD in types:
        return SegmentType.L2_DEAD
    return SegmentType.L2_RESUME


def fit_text_to_tokens(text: str, target_tokens: int, tokenizer: Any) -> str:
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        raise ValueError("cannot fit an empty shared prefix")
    if len(token_ids) >= target_tokens:
        return tokenizer.decode(token_ids[:target_tokens])
    separator_ids = tokenizer.encode(
        "\n\n--- shared prefix continuation ---\n\n",
        add_special_tokens=False,
    )
    repeated: list[int] = []
    while len(repeated) < target_tokens:
        if repeated:
            repeated.extend(separator_ids)
        repeated.extend(token_ids)
    return tokenizer.decode(repeated[:target_tokens])
