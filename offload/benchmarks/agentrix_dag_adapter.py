"""Agentrix dataset to LangGraph DAG adapter utilities."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from offload.benchmarks.benchmark_layering import (
    BenchmarkSegment,
    audit_agencybench_dag_input_fidelity,
    build_agencybench_segments,
)
from offload.benchmarks.dag_policy.models import DAGNode, WorkflowSpec
from offload.benchmarks.dag_policy.workloads import (
    agentrix_record_to_workload_text,
    fit_text_to_tokens,
    flatten_agentrix_text_values,
)
from offload.core.types import SegmentType


FINAL_ANSWER_CONTRACT = """\

Final answer contract:
- Produce the final answer for the benchmark task.
- Preserve all explicit requirements from the source task.
- If the source task asks for code, files, JSON, commands, or patches, output the requested deliverable itself.
- Do not replace a requested deliverable with a plan, summary, analysis, or implementation strategy.
- Do not mention DAG branches, planner output, reviewer output, cache, or adapter internals.
- Keep the answer concise and directly usable.

Final answer:
"""


AGENCYBENCH_SHARED_EXCERPT_CHARS = 220
AGENCYBENCH_PRIORITY_LEADING_CHARS = 180
AGENCYBENCH_REQUIREMENT_EXCERPT_CHARS = 220
AGENCYBENCH_FINAL_REQUIREMENT_EXCERPT_CHARS = 420
AGENCYBENCH_REVIEWER_FINAL_SOURCE_CHARS = 300
AGENCYBENCH_REVIEWER_CURRENT_SOURCE_CHARS = 180
AGENCYBENCH_REVIEWER_CONSTRAINT_CHARS = 120
AGENCYBENCH_BRANCH_MEDIUM_LEADING_CHARS = 240
AGENCYBENCH_BRANCH_MEDIUM_CONSTRAINT_CHARS = 360
AGENCYBENCH_BRANCH_COMPACT_LEADING_CHARS = 120
AGENCYBENCH_BRANCH_COMPACT_CONSTRAINT_CHARS = 240

REVIEWER_REQUIREMENT_KEYWORDS = (
    "deliverables",
    "final artifact",
    "final answer",
    "must",
    "required",
    "requires",
    "evaluator",
    "grading",
    "score",
    "schema",
    "report",
    "keys",
    "cli",
    "accept",
    "output",
)


def compact_shared_excerpt(text: str, max_chars: int) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip()


def split_requirement_units(text: str) -> list[str]:
    normalized = " ".join(str(text or "").split())
    if not normalized:
        return []
    return [
        unit.strip()
        for unit in re.split(r"(?<=[。.!?])\s+|(?=\bDeliverables:\b)", normalized)
        if unit.strip()
    ]


def extract_reviewer_requirement_excerpt(text: str, max_chars: int) -> str:
    units = split_requirement_units(text)
    selected = [
        unit
        for unit in units
        if any(keyword in unit.lower() for keyword in REVIEWER_REQUIREMENT_KEYWORDS)
    ]
    if not selected:
        selected = units[:2]
    normalized = " ".join(selected)
    lower = normalized.lower()
    focus_patterns = (
        "following keys",
        "must contain",
        "includes **all",
        "include all",
        "deliverables:",
        "evaluator",
    )
    focus_positions = [
        lower.find(pattern) for pattern in focus_patterns if lower.find(pattern) >= 0
    ]
    if focus_positions:
        start = max(0, min(focus_positions) - 80)
        return compact_shared_excerpt(normalized[start:], max_chars)
    return compact_shared_excerpt(normalized, max_chars)


def build_priority_segment_excerpt(
    segment: BenchmarkSegment,
    *,
    leading_chars: int = AGENCYBENCH_PRIORITY_LEADING_CHARS,
    requirement_chars: int = AGENCYBENCH_REQUIREMENT_EXCERPT_CHARS,
) -> str:
    leading = compact_shared_excerpt(segment.text, leading_chars)
    requirements = extract_reviewer_requirement_excerpt(
        segment.text,
        requirement_chars,
    )
    if requirements and requirements not in leading:
        return f"{leading} Key constraints: {requirements}"
    return leading


def build_agencybench_reviewer_priority_block(
    l2_segments: list[BenchmarkSegment],
) -> str:
    resume_segments = [
        segment for segment in l2_segments if segment.segment_type == SegmentType.L2_RESUME
    ]
    current_segment = resume_segments[0] if resume_segments else l2_segments[0]
    final_segment = l2_segments[-1]
    parts = ["Reviewer priority source:"]
    parts.append(
        f"final_deliverable_subtask={final_segment.name}\n"
        f"{build_priority_segment_excerpt(final_segment, leading_chars=140, requirement_chars=AGENCYBENCH_FINAL_REQUIREMENT_EXCERPT_CHARS)}"
    )
    if final_segment.name != current_segment.name:
        parts.append(
            f"current_or_active_subtask={current_segment.name}\n"
            f"{build_priority_segment_excerpt(current_segment, leading_chars=140, requirement_chars=160)}"
        )
    return "\n\n".join(part for part in parts if part.strip())


def is_agencybench_record(record: dict[str, Any]) -> bool:
    return "subtask_count" in record and any(
        f"subtask{index}" in record for index in range(1, 6)
    )


def build_agencybench_reviewer_suffix(record: dict[str, Any]) -> str:
    segments = build_agencybench_segments(
        record,
        active_subtask_index=2,
        dead_subtask_index=None,
        mark_dead_subtask=False,
    )
    l2_segments = [
        segment
        for segment in segments
        if segment.segment_type
        in {SegmentType.L2_HISTORY, SegmentType.L2_RESUME, SegmentType.L2_DEAD}
    ]
    if not l2_segments:
        return render_original_agentrix_task(record)
    resume_segments = [
        segment for segment in l2_segments if segment.segment_type == SegmentType.L2_RESUME
    ]
    current_segment = resume_segments[0] if resume_segments else l2_segments[0]
    final_segment = l2_segments[-1]
    constraints = []
    constraint_segments = [final_segment]
    if current_segment.name != final_segment.name:
        constraint_segments.append(current_segment)
    for segment in constraint_segments:
        excerpt = extract_reviewer_requirement_excerpt(
            segment.text,
            AGENCYBENCH_REVIEWER_CONSTRAINT_CHARS,
        )
        if excerpt:
            constraints.append(f"- {segment.name}: {excerpt}")
    parts = [
        "Reviewer compact source digest:",
        (
            f"final_deliverable_source={final_segment.name}\n"
            f"{build_priority_segment_excerpt(final_segment, leading_chars=90, requirement_chars=AGENCYBENCH_REVIEWER_FINAL_SOURCE_CHARS)}"
        ),
    ]
    if current_segment.name != final_segment.name:
        parts.append(
            f"current_or_active_source={current_segment.name}\n"
            f"{build_priority_segment_excerpt(current_segment, leading_chars=70, requirement_chars=AGENCYBENCH_REVIEWER_CURRENT_SOURCE_CHARS)}"
        )
    if constraints:
        parts.append(
            "Essential deliverable and grading constraints:\n" + "\n".join(constraints)
        )
    return "\n\n".join(part for part in parts if part.strip())


def parse_branch_segment_text(segment_text: str) -> list[BenchmarkSegment]:
    pattern = re.compile(r"(?m)^(l2_subtask_\d+):\n")
    matches = list(pattern.finditer(segment_text))
    if not matches:
        text = segment_text.strip()
        return [BenchmarkSegment("branch_source", text, SegmentType.L2_RESUME)] if text else []
    segments: list[BenchmarkSegment] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(segment_text)
        text = segment_text[start:end].strip()
        if text:
            segments.append(
                BenchmarkSegment(match.group(1), text, SegmentType.L2_RESUME)
            )
    return segments


def build_agencybench_branch_source_digest(
    segment_text: str,
    *,
    leading_chars: int,
    constraint_chars: int,
) -> str:
    segments = parse_branch_segment_text(segment_text)
    if not segments:
        return ""
    parts = ["Branch-local source digest:"]
    for segment in segments:
        leading = compact_shared_excerpt(segment.text, leading_chars)
        constraints = extract_reviewer_requirement_excerpt(
            segment.text,
            constraint_chars,
        )
        if constraints and constraints not in leading:
            parts.append(
                f"{segment.name}:\n{leading}\nKey constraints: {constraints}"
            )
        else:
            parts.append(f"{segment.name}:\n{leading}")
    return "\n\n".join(parts)


def build_agencybench_shared_seed(
    shared_segments: list[BenchmarkSegment],
    l2_segments: list[BenchmarkSegment],
) -> str:
    """Build a source-bearing shared prefix for AgencyBench DAG cache reuse.

    The previous seed only contained generic workflow text plus scenario ids,
    which made a 512-token shared prefix mostly low-signal when repeated to the
    target length. This seed keeps the same source record content, but moves
    task-bearing subtask excerpts ahead of the full subtask bodies so reviewer
    cache hits are anchored to the real task.
    """

    parts = [segment.text for segment in shared_segments if segment.text.strip()]
    priority_block = build_agencybench_reviewer_priority_block(l2_segments)
    if priority_block:
        parts.append(priority_block)
    excerpts = []
    for segment in l2_segments:
        excerpt = compact_shared_excerpt(segment.text, AGENCYBENCH_SHARED_EXCERPT_CHARS)
        if excerpt:
            excerpts.append(f"{segment.name} excerpt:\n{excerpt}")
    if excerpts:
        parts.append("Task-bearing subtask excerpts:\n" + "\n\n".join(excerpts))
    full_subtasks = [
        f"{segment.name} full source:\n{segment.text}"
        for segment in l2_segments
        if segment.text.strip()
    ]
    if full_subtasks:
        parts.append("Full source subtasks:\n" + "\n\n".join(full_subtasks))
    return "\n\n".join(part for part in parts if part.strip())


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
    l2_segments = [
        segment
        for segment in segments
        if segment.segment_type
        in {SegmentType.L2_HISTORY, SegmentType.L2_RESUME, SegmentType.L2_DEAD}
    ]
    if not l2_segments:
        raise RuntimeError("record has no usable branch segments")
    shared_seed = build_agencybench_shared_seed(shared_segments, l2_segments)
    shared_text = fit_text_to_tokens(shared_seed, target_shared_tokens, tokenizer)
    shared_token_count = len(tokenizer.encode(shared_text, add_special_tokens=False))
    l0_token_count = min(
        len(tokenizer.encode(shared_segments[0].text, add_special_tokens=False)),
        shared_token_count,
    )
    return workflow_from_branch_segments(
        record=record,
        shared_text=shared_text,
        shared_token_count=shared_token_count,
        l0_token_count=l0_token_count,
        branch_segments=l2_segments,
        branches=branches,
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
    nodes = [
        DAGNode("planner", "planner", "planner", (), segment_type=SegmentType.L1)
    ]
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


def build_workflow_input_fidelity_audit(workflow: WorkflowSpec) -> dict[str, object]:
    return audit_agencybench_dag_input_fidelity(
        workflow.record,
        shared_text=workflow.shared_text,
        branch_texts=[
            node.segment_text for node in workflow.nodes if node.node_type == "branch"
        ],
    )


def render_original_agentrix_prompt(record: dict[str, Any]) -> str:
    return append_final_answer_contract(render_original_agentrix_task(record))


def render_original_agentrix_task(record: dict[str, Any]) -> str:
    if "problem_statement" in record:
        return (
            "你正在分析一个真实软件缺陷。\n\n"
            f"仓库：{record.get('repo', '')}\n"
            f"基础提交：{record.get('base_commit', '')}\n"
            f"实例：{record.get('instance_id', '')}\n\n"
            f"问题描述：\n{record.get('problem_statement', '')}\n\n"
            f"FAIL_TO_PASS：\n{record.get('FAIL_TO_PASS', '')}\n\n"
            f"PASS_TO_PASS：\n{record.get('PASS_TO_PASS', '')}\n\n"
            "请分析根因、影响范围、验证方法，并提出修复方案。不要修改真实仓库。"
        )
    if "subtask_count" in record:
        subtasks = [
            record.get(f"subtask{index}", "")
            for index in range(1, int(record.get("subtask_count", 5)) + 1)
            if record.get(f"subtask{index}")
        ]
        return (
            "请分析以下长程 Agent 场景，规划完成所有子任务的可靠步骤。\n\n"
            f"类别：{record.get('category', '')}\n"
            f"场景：{record.get('scenario', '')}\n"
            f"场景 ID：{record.get('scenario_id', '')}\n\n"
            + "\n\n".join(
                f"子任务 {index}：\n{text}"
                for index, text in enumerate(subtasks, 1)
            )
        )
    if "domain" in record or "tools" in record:
        return (
            "You are operating in an AgentBoard environment.\n\n"
            f"Task family: {record.get('task', '')}\n"
            f"Domain: {record.get('domain', '')}\n\n"
            f"Agent instructions:\n{record.get('instruction', '')}\n\n"
            f"Available tools:\n{json.dumps(record.get('tools', []), ensure_ascii=False)}\n\n"
            f"Demonstrations:\n{json.dumps(record.get('examples', []), ensure_ascii=False)}\n\n"
            "Plan the next reliable actions while respecting the environment rules."
        )
    if "agent" in record or "task_id" in record:
        return (
            "You are solving an AppWorld task with stateful applications and APIs.\n\n"
            f"Agent: {record.get('agent', '')}\n"
            f"Task ID: {record.get('task_id', '')}\n\n"
            f"Instructions:\n{record.get('instruction', '')}\n\n"
            "Produce a concise, verifiable action plan before executing API calls."
        )
    return agentrix_record_to_workload_text(record)


def append_final_answer_contract(prompt: str) -> str:
    return prompt.rstrip() + "\n\n" + FINAL_ANSWER_CONTRACT


def render_source_authoritative_shared_prompt(workflow: WorkflowSpec) -> str:
    if is_agencybench_record(workflow.record):
        return append_final_answer_contract(
            workflow.shared_text.rstrip()
            + "\n\n"
            + build_agencybench_reviewer_suffix(workflow.record)
        )
    branch_text = "\n\n".join(
        node.segment_text
        for node in workflow.nodes
        if node.node_type == "branch" and node.segment_text.strip()
    )
    if branch_text:
        return append_final_answer_contract(
            workflow.shared_text.rstrip() + "\n\n" + branch_text
        )
    return append_final_answer_contract(workflow.shared_text)


def render_dag_prompt(
    *,
    workflow: WorkflowSpec,
    node: DAGNode,
    outputs_by_node: dict[str, str],
    reviewer_source_only: bool = False,
    reviewer_shared_prefix: bool = False,
    reviewer_shared_source: bool = False,
    branch_prompt_mode: str = "full",
    branch_compact_leading_chars: int | None = None,
    branch_compact_constraint_chars: int | None = None,
) -> str:
    if node.node_type == "planner":
        return (
            workflow.shared_text
            + "\n\nPlanner agent: identify the execution order and shared context."
        )
    if node.node_type == "branch":
        planner = outputs_by_node.get("planner", "")
        branch_text = node.segment_text
        if is_agencybench_record(workflow.record) and branch_prompt_mode != "full":
            if branch_prompt_mode == "compact":
                default_leading = AGENCYBENCH_BRANCH_COMPACT_LEADING_CHARS
                default_constraints = AGENCYBENCH_BRANCH_COMPACT_CONSTRAINT_CHARS
            else:
                default_leading = AGENCYBENCH_BRANCH_MEDIUM_LEADING_CHARS
                default_constraints = AGENCYBENCH_BRANCH_MEDIUM_CONSTRAINT_CHARS
            branch_text = build_agencybench_branch_source_digest(
                node.segment_text,
                leading_chars=branch_compact_leading_chars or default_leading,
                constraint_chars=branch_compact_constraint_chars or default_constraints,
            )
        return (
            workflow.shared_text
            + "\n\nPlanner output:\n"
            + planner
            + "\n\nBranch-local subtask:\n"
            + branch_text
            + "\n\nAgent response:"
        )
    if reviewer_source_only:
        if reviewer_shared_source:
            return render_source_authoritative_shared_prompt(workflow)
        if reviewer_shared_prefix:
            return append_final_answer_contract(
                workflow.shared_text.rstrip()
                + "\n\n"
                + render_original_agentrix_task(workflow.record)
            )
        return render_original_agentrix_prompt(workflow.record)

    branch_outputs = "\n".join(
        f"{node_id}: {text}" for node_id, text in sorted(outputs_by_node.items())
    )
    reviewer_prompt = (
        render_original_agentrix_task(workflow.record)
        + "\n\nDAG intermediate notes for verification:\n"
        + branch_outputs
        + "\n\nUse the source task above as the authority. The notes may help, "
        "but the final answer must follow the same contract as the flat prompt."
    )
    return append_final_answer_contract(reviewer_prompt)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_for_equivalence(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_original_vs_dag_output_guardrail(
    *,
    original_output: str,
    dag_outputs_by_node: dict[str, str],
    dag_final_node_id: str = "reviewer",
    semantic_evaluator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dag_output = dag_outputs_by_node.get(dag_final_node_id, "")
    exact_match = text_digest(original_output) == text_digest(dag_output)
    normalized_match = (
        normalize_for_equivalence(original_output)
        == normalize_for_equivalence(dag_output)
    )
    semantic_equivalent = (
        bool(semantic_evaluator.get("equivalent"))
        if isinstance(semantic_evaluator, dict)
        else None
    )
    equivalent = exact_match or normalized_match or bool(semantic_equivalent)
    failures = [] if equivalent else ["original_dag_output_mismatch"]
    return {
        "comparison": "original_prompt_output_vs_dag_final_output",
        "dag_final_node_id": dag_final_node_id,
        "valid_original_dag_output_equivalence": equivalent,
        "exact_match": exact_match,
        "normalized_match": normalized_match,
        "semantic_equivalent": semantic_equivalent,
        "semantic_evaluator": semantic_evaluator,
        "original_output_digest": text_digest(original_output),
        "dag_output_digest": text_digest(dag_output),
        "original_output_chars": len(original_output),
        "dag_output_chars": len(dag_output),
        "original_output_preview": original_output[:240],
        "dag_output_preview": dag_output[:240],
        "failures": failures,
    }
