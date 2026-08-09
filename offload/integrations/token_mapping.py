"""Map semantic text segments to tokenizer and KV block boundaries."""

from dataclasses import dataclass
from math import ceil
from typing import Any

from offload.benchmarks.benchmark_layering import BenchmarkSegment
from offload.core.types import SegmentType


_SEGMENT_PRIORITY = {
    SegmentType.L0: 0,
    SegmentType.L1: 1,
    SegmentType.L2_RESUME: 2,
    SegmentType.L2_HISTORY: 3,
    SegmentType.L2_DEAD: 4,
}


@dataclass(frozen=True)
class SegmentTokenSpan:
    name: str
    segment_type: SegmentType
    start_token: int
    end_token: int
    start_char: int
    end_char: int

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token


@dataclass(frozen=True)
class LogicalBlockSpan:
    logical_block_id: int
    start_token: int
    end_token: int
    primary_segment_type: SegmentType
    segment_types: tuple[SegmentType, ...]
    covered_tokens_by_segment: dict[str, int]

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token


@dataclass(frozen=True)
class TokenBlockMapping:
    full_text: str
    token_ids: list[int]
    segment_spans: list[SegmentTokenSpan]
    block_spans: list[LogicalBlockSpan]


def load_tokenizer(tokenizer_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
        local_files_only=True,
    )


def map_segments_to_token_blocks(
    segments: list[BenchmarkSegment],
    tokenizer: Any,
    block_size: int,
    separator: str = "\n\n",
) -> TokenBlockMapping:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if not segments:
        raise ValueError("segments must not be empty")

    owned_texts = [
        segment.text + (separator if index + 1 < len(segments) else "")
        for index, segment in enumerate(segments)
    ]
    full_text = "".join(owned_texts)
    char_spans: list[tuple[int, int]] = []
    cursor = 0
    for text in owned_texts:
        start = cursor
        cursor += len(text)
        char_spans.append((start, cursor))

    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    token_segment_indices = _assign_tokens_to_segments(offsets, char_spans)
    segment_spans = _build_segment_token_spans(
        segments,
        char_spans,
        token_segment_indices,
    )
    block_spans = _build_block_spans(
        segments,
        token_segment_indices,
        len(token_ids),
        block_size,
    )
    return TokenBlockMapping(
        full_text=full_text,
        token_ids=token_ids,
        segment_spans=segment_spans,
        block_spans=block_spans,
    )


def block_segment_types(block_spans: list[LogicalBlockSpan]) -> list[SegmentType]:
    return [block.primary_segment_type for block in block_spans]


def _assign_tokens_to_segments(
    offsets: list[tuple[int, int]],
    char_spans: list[tuple[int, int]],
) -> list[int]:
    token_segment_indices: list[int] = []
    segment_index = 0
    for start_char, end_char in offsets:
        if start_char == end_char:
            token_segment_indices.append(segment_index)
            continue
        while (
            segment_index + 1 < len(char_spans)
            and start_char >= char_spans[segment_index][1]
        ):
            segment_index += 1
        if not (char_spans[segment_index][0] <= start_char < char_spans[segment_index][1]):
            raise RuntimeError(
                f"token offset {start_char}:{end_char} is outside segment spans"
            )
        token_segment_indices.append(segment_index)
    return token_segment_indices


def _build_segment_token_spans(
    segments: list[BenchmarkSegment],
    char_spans: list[tuple[int, int]],
    token_segment_indices: list[int],
) -> list[SegmentTokenSpan]:
    spans: list[SegmentTokenSpan] = []
    for index, segment in enumerate(segments):
        token_indices = [
            token_index
            for token_index, token_segment_index in enumerate(token_segment_indices)
            if token_segment_index == index
        ]
        if token_indices:
            start_token = min(token_indices)
            end_token = max(token_indices) + 1
        else:
            insertion_point = next(
                (
                    token_index
                    for token_index, token_segment_index in enumerate(token_segment_indices)
                    if token_segment_index > index
                ),
                len(token_segment_indices),
            )
            start_token = insertion_point
            end_token = insertion_point
        start_char, end_char = char_spans[index]
        spans.append(
            SegmentTokenSpan(
                name=segment.name,
                segment_type=segment.segment_type,
                start_token=start_token,
                end_token=end_token,
                start_char=start_char,
                end_char=end_char,
            )
        )
    return spans


def _build_block_spans(
    segments: list[BenchmarkSegment],
    token_segment_indices: list[int],
    num_tokens: int,
    block_size: int,
) -> list[LogicalBlockSpan]:
    block_spans: list[LogicalBlockSpan] = []
    for block_id in range(ceil(num_tokens / block_size)):
        start_token = block_id * block_size
        end_token = min(start_token + block_size, num_tokens)
        covered: dict[str, int] = {}
        segment_types: list[SegmentType] = []
        for token_index in range(start_token, end_token):
            segment = segments[token_segment_indices[token_index]]
            covered[segment.name] = covered.get(segment.name, 0) + 1
            if segment.segment_type not in segment_types:
                segment_types.append(segment.segment_type)
        primary_segment_type = min(
            segment_types,
            key=lambda segment_type: _SEGMENT_PRIORITY[segment_type],
        )
        block_spans.append(
            LogicalBlockSpan(
                logical_block_id=block_id,
                start_token=start_token,
                end_token=end_token,
                primary_segment_type=primary_segment_type,
                segment_types=tuple(segment_types),
                covered_tokens_by_segment=covered,
            )
        )
    return block_spans
