"""Prompt segment annotator that builds SegmentMeta during request construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from offload.integrations.adapters import (
    agencybench_program_id,
    segment_meta_from_segments,
)
from offload.benchmarks.benchmark_layering import BenchmarkSegment, build_agencybench_segments
from offload.core.schema import ProgramState, SegmentMeta
from offload.integrations.token_mapping import TokenBlockMapping, map_segments_to_token_blocks
from offload.core.types import SegmentType


@dataclass(frozen=True)
class PromptAnnotation:
    program_state: ProgramState
    request_id: str
    segments: list[SegmentMeta]
    token_mapping: TokenBlockMapping


class PromptSegmentAnnotator:
    """Converts semantic prompt segments into token/block-aligned SegmentMeta."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        block_size: int = 16,
        separator: str = "\n\n",
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.separator = separator

    def annotate_segments(
        self,
        segments: list[BenchmarkSegment],
        *,
        program_state: ProgramState,
        request_id: str,
        active_subtask_index: int = 2,
        dead_subtask_index: int | None = None,
        subtask_count: int | None = None,
    ) -> PromptAnnotation:
        token_mapping = map_segments_to_token_blocks(
            segments,
            self.tokenizer,
            self.block_size,
            separator=self.separator,
        )
        metas = segment_meta_from_segments(
            segments,
            program_id=program_state.program_id,
            request_id=request_id,
            token_mapping=token_mapping,
            active_subtask_index=active_subtask_index,
            dead_subtask_index=dead_subtask_index,
            subtask_count=subtask_count,
        )
        for meta in metas:
            meta.ttl_epoch = program_state.ttl_epoch_for(meta.segment_id)
            if meta.task_tier == SegmentType.L0 and meta.content_hash:
                program_state.current_l0_hashes.add(meta.content_hash)
        return PromptAnnotation(
            program_state=program_state,
            request_id=request_id,
            segments=metas,
            token_mapping=token_mapping,
        )

    def annotate_agencybench_record(
        self,
        record: dict[str, Any],
        *,
        program_state: ProgramState | None = None,
        request_id: str | None = None,
        active_subtask_index: int = 2,
        dead_subtask_index: int | None = None,
    ) -> PromptAnnotation:
        if dead_subtask_index is None:
            dead_subtask_index = int(record.get("subtask_count", 0) or 0)
        if program_state is None:
            program_state = ProgramState(program_id=agencybench_program_id(record))
        segments = build_agencybench_segments(
            record,
            active_subtask_index=active_subtask_index,
            dead_subtask_index=dead_subtask_index,
        )
        scenario_id = str(record.get("scenario_id") or "").strip()
        return self.annotate_segments(
            segments,
            program_state=program_state,
            request_id=request_id or f"agencybench-request:{scenario_id}",
            active_subtask_index=active_subtask_index,
            dead_subtask_index=dead_subtask_index,
            subtask_count=int(record.get("subtask_count", 0) or 0),
        )
