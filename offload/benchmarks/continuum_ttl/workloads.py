"""Build deterministic multi-turn Agentrix replay traces."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from offload.benchmarks.continuum_ttl.models import (
    ProgramTrace,
    ToolHistoryObservation,
)
from offload.benchmarks.dag_policy.workloads import (
    fit_text_to_tokens,
    load_agentrix_workload_records,
)


def build_program_traces(
    *,
    data_dir: Path,
    tokenizer: Any,
    program_count: int,
    turns: int,
    arrival_rate_jps: float,
    tool_mean_ms: float,
    tool_cv: float,
    base_prompt_tokens: int,
    turn_prompt_tokens: int,
    seed: int,
    dataset_kind: str = "agencybench",
    excluded_source_indices: set[int] | None = None,
    allow_record_reuse: bool = False,
    program_id_namespace: str = "",
) -> tuple[ProgramTrace, ...]:
    excluded = excluded_source_indices or set()
    records = [
        item
        for item in _load_records(data_dir, dataset_kind=dataset_kind)
        if item[0] not in excluded
    ]
    if not records:
        raise RuntimeError("no Agentrix records remain after applying exclusions")
    if len(records) < program_count and not allow_record_reuse:
        raise RuntimeError(
            f"Agentrix data has {len(records)} {dataset_kind} records, "
            f"need {program_count}"
        )
    rng = random.Random(seed)
    rng.shuffle(records)
    arrival_ms = 0.0
    traces: list[ProgramTrace] = []
    selected = [records[index % len(records)] for index in range(program_count)]
    for order, (source_index, record) in enumerate(selected):
        if order > 0:
            arrival_ms += rng.expovariate(max(1e-9, arrival_rate_jps)) * 1000.0
        reuse_index = order // len(records)
        reuse_suffix = f"-replica-{reuse_index}" if reuse_index else ""
        program_id = (
            f"{program_id_namespace}{dataset_kind}-{source_index:04d}{reuse_suffix}"
        )
        base_seed = _base_seed(program_id, record, dataset_kind=dataset_kind)
        base_prompt = fit_text_to_tokens(
            base_seed,
            max(1, base_prompt_tokens),
            tokenizer,
        )
        instructions: list[str] = []
        tool_names: list[str] = []
        tool_durations: list[float] = []
        for turn_index in range(turns):
            raw_instruction, tool_name = _turn_instruction(
                record,
                turn_index,
                dataset_kind=dataset_kind,
            )
            instruction = fit_text_to_tokens(
                raw_instruction,
                max(1, turn_prompt_tokens),
                tokenizer,
            )
            instructions.append(instruction)
            tool_names.append(tool_name)
            tool_durations.append(
                _sample_lognormal_ms(rng, mean_ms=tool_mean_ms, cv=tool_cv)
            )
        traces.append(
            ProgramTrace(
                program_id=program_id,
                program_order=order,
                source_index=source_index,
                arrival_offset_ms=arrival_ms,
                base_prompt=base_prompt,
                turn_instructions=tuple(instructions),
                tool_names=tuple(tool_names),
                tool_durations_ms=tuple(tool_durations),
            )
        )
    return tuple(traces)


def build_history_observations(
    *,
    data_dir: Path,
    program_count: int,
    turns: int,
    tool_mean_ms: float,
    tool_cv: float,
    seed: int,
    dataset_kind: str = "agencybench",
    excluded_source_indices: set[int] | None = None,
) -> tuple[ToolHistoryObservation, ...]:
    if program_count <= 0 or turns <= 1:
        return ()
    excluded = excluded_source_indices or set()
    records = [
        item
        for item in _load_records(data_dir, dataset_kind=dataset_kind)
        if item[0] not in excluded
    ]
    if not records:
        raise RuntimeError("no Agentrix calibration records remain after split")
    rng = random.Random(seed)
    rng.shuffle(records)
    observations: list[ToolHistoryObservation] = []
    for program_index in range(program_count):
        source_index, record = records[program_index % len(records)]
        for turn_index in range(turns - 1):
            instruction, tool_name = _turn_instruction(
                record,
                turn_index,
                dataset_kind=dataset_kind,
            )
            observations.append(
                ToolHistoryObservation(
                    tool_name=tool_name,
                    duration_ms=_sample_lognormal_ms(
                        rng,
                        mean_ms=tool_mean_ms,
                        cv=tool_cv,
                    ),
                    source_index=source_index,
                    warmup_program_index=program_index,
                    turn_index=turn_index,
                )
            )
    return tuple(observations)


def estimate_memoryfulness(traces: tuple[ProgramTrace, ...]) -> float:
    completed: list[float] = []
    remaining: list[float] = []
    for trace in traces:
        for turn_index in range(trace.total_turns):
            completed.append(float(turn_index))
            remaining.append(float(trace.total_turns - turn_index))
    if len(completed) < 2:
        return 0.0
    mean_completed = sum(completed) / len(completed)
    mean_remaining = sum(remaining) / len(remaining)
    numerator = sum(
        (left - mean_completed) * (right - mean_remaining)
        for left, right in zip(completed, remaining)
    )
    left_norm = math.sqrt(sum((value - mean_completed) ** 2 for value in completed))
    right_norm = math.sqrt(sum((value - mean_remaining) ** 2 for value in remaining))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return max(-1.0, min(1.0, -(numerator / (left_norm * right_norm))))


def _base_seed(
    program_id: str,
    record: dict[str, Any],
    *,
    dataset_kind: str,
) -> str:
    if dataset_kind == "swebench":
        fields = (
            f"Program ID: {program_id}",
            "Agentrix SWE-Bench Verified software-repair task.",
            f"Repository: {record.get('repo', 'unknown')}",
            f"Instance: {record.get('instance_id', 'unknown')}",
            f"Base commit: {record.get('base_commit', 'unknown')}",
            f"Problem statement:\n{record.get('problem_statement', '')}",
            f"Fail-to-pass tests: {record.get('FAIL_TO_PASS', '')}",
            f"Pass-to-pass tests: {record.get('PASS_TO_PASS', '')}",
            (
                "Act as a multi-turn software repair agent. Preserve prior context "
                "while inspecting, editing, testing, and reviewing the fix."
            ),
        )
        return "\n".join(str(field) for field in fields if str(field).strip())
    return (
        f"Program ID: {program_id}\n"
        f"Agentrix category: {record.get('category', 'unknown')}\n"
        f"Scenario: {record.get('scenario', record.get('scenario_id', 'unknown'))}\n"
        "Act as a multi-turn software agent. Preserve the complete prior context, "
        "reason about the current subtask, invoke the indicated external tool, "
        "and continue when its result arrives.\n"
    )


def _load_records(
    data_dir: Path,
    *,
    dataset_kind: str,
) -> list[tuple[int, dict[str, Any]]]:
    if dataset_kind not in {"agencybench", "swebench"}:
        raise ValueError(f"unsupported Continuum dataset kind: {dataset_kind}")
    return [
        (index, record)
        for index, record in load_agentrix_workload_records(
            data_dir,
            min_subtasks=1,
            excluded_agencybench_index=None,
        )
        if _record_matches_dataset(record, dataset_kind)
    ]


def _record_matches_dataset(record: dict[str, Any], dataset_kind: str) -> bool:
    if dataset_kind == "swebench":
        return bool(record.get("problem_statement") and record.get("instance_id"))
    return int(record.get("subtask_count", 0) or 0) > 0 and any(
        f"subtask{index}" in record
        for index in range(1, int(record.get("subtask_count", 0) or 0) + 1)
    )


def _turn_instruction(
    record: dict[str, Any],
    turn_index: int,
    *,
    dataset_kind: str,
) -> tuple[str, str]:
    if dataset_kind == "agencybench":
        available_turns = int(record.get("subtask_count", 0) or 0)
        source_turn = turn_index % available_turns + 1
        instruction = str(record.get(f"subtask{source_turn}", ""))
        return (
            instruction or f"Continue Agentrix task turn {source_turn}.",
            _tool_name(instruction, turn_index),
        )

    instance_id = str(record.get("instance_id", "this task"))
    failing_tests = str(record.get("FAIL_TO_PASS", "") or "the failing tests")
    stages = (
        (
            f"Inspect the issue for {instance_id} and identify relevant "
            "repository files.",
            "filesystem",
        ),
        (
            "Search the codebase for the symbols and behavior described in the issue.",
            "search",
        ),
        (f"Run or inspect the targeted failing tests: {failing_tests}", "test"),
        ("Edit the implementation to address the diagnosed root cause.", "edit"),
        ("Run the targeted tests and the relevant regression tests.", "test"),
        (
            "Inspect the resulting diff and verify edge cases before completion.",
            "filesystem",
        ),
    )
    return stages[turn_index % len(stages)]


def _tool_name(instruction: str, turn_index: int) -> str:
    lowered = instruction.lower()
    for needle, name in (
        ("test", "test"),
        ("compile", "compile"),
        ("build", "build"),
        ("search", "search"),
        ("query", "query"),
        ("file", "filesystem"),
    ):
        if needle in lowered:
            return name
    return ("inspect", "edit", "shell")[turn_index % 3]


def _sample_lognormal_ms(
    rng: random.Random,
    *,
    mean_ms: float,
    cv: float,
) -> float:
    mean = max(1.0, mean_ms)
    variance_ratio = max(0.0, cv) ** 2
    sigma_sq = math.log1p(variance_ratio)
    mu = math.log(mean) - sigma_sq / 2.0
    return max(1.0, rng.lognormvariate(mu, math.sqrt(sigma_sq)))
