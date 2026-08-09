"""Data models for Continuum trace replay."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProgramTrace:
    program_id: str
    program_order: int
    source_index: int
    arrival_offset_ms: float
    base_prompt: str
    turn_instructions: tuple[str, ...]
    tool_names: tuple[str, ...]
    tool_durations_ms: tuple[float, ...]

    @property
    def total_turns(self) -> int:
        return len(self.turn_instructions)


@dataclass(frozen=True)
class ToolHistoryObservation:
    tool_name: str
    duration_ms: float
    source_index: int
    warmup_program_index: int
    turn_index: int
