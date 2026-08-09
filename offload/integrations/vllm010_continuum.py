"""Continuum scheduler integration for the official vLLM 0.10.x V1 engine."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


@dataclass
class _PinnedProgram:
    program_id: str
    program_order: int
    request: Any
    deadline_mono: float
    pinned_mono: float
    ttl_ms: float
    block_count: int
    turn_index: int
    utility_density: float


class ContinuumScheduler(Scheduler):
    """Hold finished request blocks until reuse or TTL expiration."""

    _TTL_PRIORITY_BASE = -1_000_000_000

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.continuum_pins: dict[str, _PinnedProgram] = {}
        self.continuum_stats: dict[str, int | float] = {
            "pin_events": 0,
            "pinned_blocks": 0,
            "priority_arrivals": 0,
            "resume_events": 0,
            "resume_cached_tokens": 0,
            "reuse_unpins": 0,
            "expired_unpins": 0,
            "forced_unpins": 0,
            "replaced_unpins": 0,
            "continuation_reused": 0,
            "continuation_evicted": 0,
            "preemption_output_repairs": 0,
            "pressure_unpins": 0,
            "pressure_rejected_pins": 0,
            "request_preemptions": 0,
            "preemption_stall_ms": 0.0,
            "pinned_block_ms": 0.0,
            "reuse_pinned_block_ms": 0.0,
            "expired_pinned_block_ms": 0.0,
            "forced_pinned_block_ms": 0.0,
            "replaced_pinned_block_ms": 0.0,
            "pressure_pinned_block_ms": 0.0,
            "reuse_retained_tokens": 0,
            "expired_released_tokens": 0,
            "forced_released_tokens": 0,
            "replaced_released_tokens": 0,
            "pressure_released_tokens": 0,
        }
        self._continuum_last_finish_event: dict[str, Any] = {}
        self._continuum_arrival_mono: dict[str, float] = {}
        self._continuum_queue_wait_ms: dict[str, float] = {}
        self._continuum_arrival_state: dict[str, dict[str, Any]] = {}
        self._continuum_reuse_scheduled: set[str] = set()
        self._continuum_last_release: dict[str, dict[str, Any]] = {}
        self._continuum_preemption_started_mono: dict[str, float] = {}
        self._continuum_preemption_stall_ms: dict[str, float] = {}
        self._continuum_preemption_counts: dict[str, int] = {}
        self._continuum_trace_file: str | None = None

    def add_request(self, request: Any) -> None:
        self._expire_pins()
        params = self._params(request)
        if params:
            self._continuum_arrival_mono[request.request_id] = time.monotonic()
            self._remember_trace_file(params)
            program_id = str(params["continuum_program_id"])
            program_order = int(params.get("continuum_program_order", 0))
            turn_index = int(params.get("continuum_turn_index", 0))
            pin = self.continuum_pins.get(program_id)
            pin_is_prior_turn = (
                pin is not None
                and pin.turn_index + 1 == turn_index
                and time.monotonic() <= pin.deadline_mono
            )
            arrival_status = self._arrival_status(
                program_id=program_id,
                turn_index=turn_index,
                pin_is_prior_turn=pin_is_prior_turn,
            )
            prior_release = (
                None
                if pin_is_prior_turn
                else self._matching_release(program_id, turn_index)
            )
            self._continuum_arrival_state[request.request_id] = {
                "program_id": program_id,
                "turn_index": turn_index,
                "status": arrival_status,
                "release_after_arrival": None,
                "release_detail": prior_release,
            }
            self._trace(
                "continuum_request_arrival",
                program_id=program_id,
                request_id=request.request_id,
                turn_index=turn_index,
                prior_kv_status=arrival_status,
            )
            if pin_is_prior_turn:
                request.priority = self._TTL_PRIORITY_BASE + program_order
                self.continuum_stats["priority_arrivals"] += 1
                self._trace(
                    "ttl_priority_arrival",
                    program_id=program_id,
                    request_id=request.request_id,
                    priority=request.priority,
                )
            else:
                request.priority = program_order
        super().add_request(request)

    def schedule(self):
        self._expire_pins()
        output = super().schedule()
        self._repair_preempted_scheduler_output(output)
        now = time.monotonic()
        for request_id in output.num_scheduled_tokens:
            preempted_mono = self._continuum_preemption_started_mono.pop(
                request_id,
                None,
            )
            if preempted_mono is None:
                continue
            stall_ms = max(0.0, (now - preempted_mono) * 1000.0)
            self._continuum_preemption_stall_ms[request_id] = (
                self._continuum_preemption_stall_ms.get(request_id, 0.0) + stall_ms
            )
            self.continuum_stats["preemption_stall_ms"] += stall_ms
            self._trace(
                "continuum_request_resumed",
                request_id=request_id,
                preemption_stall_ms=stall_ms,
            )
        for request in self.requests.values():
            if (
                request.status != RequestStatus.PREEMPTED
                or request.request_id in self._continuum_preemption_started_mono
                or self._params(request) is None
            ):
                continue
            self._continuum_preemption_started_mono[request.request_id] = now
            self._continuum_preemption_counts[request.request_id] = (
                self._continuum_preemption_counts.get(request.request_id, 0) + 1
            )
            self.continuum_stats["request_preemptions"] += 1
            self._trace(
                "continuum_request_preempted",
                request_id=request.request_id,
                preemption_count=self._continuum_preemption_counts[request.request_id],
            )
        for scheduled in output.scheduled_new_reqs:
            request = self.requests.get(scheduled.req_id)
            params = self._params(request) if request is not None else None
            if not params:
                continue
            arrival_mono = self._continuum_arrival_mono.pop(
                scheduled.req_id,
                None,
            )
            if arrival_mono is not None:
                self._continuum_queue_wait_ms[scheduled.req_id] = max(
                    0.0,
                    (time.monotonic() - arrival_mono) * 1000.0,
                )
            program_id = str(params["continuum_program_id"])
            pin = self.continuum_pins.get(program_id)
            turn_index = int(params.get("continuum_turn_index", 0))
            if (
                pin is None
                or pin.request.request_id == scheduled.req_id
                or pin.turn_index + 1 != turn_index
            ):
                continue
            self._continuum_reuse_scheduled.add(scheduled.req_id)
            self.continuum_stats["resume_events"] += 1
            self.continuum_stats["resume_cached_tokens"] += int(
                scheduled.num_computed_tokens
            )
            self._trace(
                "ttl_resume_scheduled",
                program_id=program_id,
                request_id=scheduled.req_id,
                cached_tokens=int(scheduled.num_computed_tokens),
            )
            self._release_pin(program_id, reason="reuse")

        if (
            output.total_num_scheduled_tokens == 0
            and self.waiting
            and self.continuum_pins
        ):
            victim = self._select_pressure_victim()
            self._release_pin(victim.program_id, reason="forced")
        return output

    def _repair_preempted_scheduler_output(self, output: Any) -> None:
        """Remove vLLM 0.10.2 priority-preemption bookkeeping leftovers."""
        preempted_ids = [
            request_id
            for request_id in output.num_scheduled_tokens
            if (request := self.requests.get(request_id)) is not None
            and request.status == RequestStatus.PREEMPTED
        ]
        for request_id in preempted_ids:
            request = self.requests[request_id]
            removed_tokens = int(output.num_scheduled_tokens.pop(request_id))
            output.total_num_scheduled_tokens -= removed_tokens
            output.scheduled_spec_decode_tokens.pop(request_id, None)
            output.scheduled_encoder_inputs.pop(request_id, None)
            request.num_computed_tokens = 0
            self.continuum_stats["preemption_output_repairs"] += 1
            self._trace(
                "preemption_output_repaired",
                request_id=request_id,
                removed_tokens=removed_tokens,
            )

    def _free_request(self, request: Any) -> dict[str, Any] | None:
        result = super()._free_request(request)
        params = self._params(request)
        if not params:
            return result
        payload = dict(result or {})
        payload["continuum_event"] = self._continuum_last_finish_event.pop(
            request.request_id,
            {"event": "not_pinned"},
        )
        payload["continuum_active_pins"] = len(self.continuum_pins)
        initial_queue_wait_ms = self._continuum_queue_wait_ms.pop(
            request.request_id,
            0.0,
        )
        payload["continuum_queue_wait_ms"] = initial_queue_wait_ms
        payload["continuum_initial_queue_wait_ms"] = initial_queue_wait_ms
        payload["continuum_preemption_stall_ms"] = (
            self._continuum_preemption_stall_ms.pop(request.request_id, 0.0)
        )
        payload["continuum_preemption_count"] = self._continuum_preemption_counts.pop(
            request.request_id,
            0,
        )
        arrival_state = self._continuum_arrival_state.pop(
            request.request_id,
            {},
        )
        turn_index = int(arrival_state.get("turn_index", 0))
        reused = request.request_id in self._continuum_reuse_scheduled
        self._continuum_reuse_scheduled.discard(request.request_id)
        prior_kv_outcome = self._prior_kv_outcome(
            turn_index=turn_index,
            reused=reused,
            arrival_state=arrival_state,
        )
        prior_kv_evicted = turn_index > 0 and prior_kv_outcome != "reused"
        if turn_index > 0:
            counter = (
                "continuation_evicted" if prior_kv_evicted else "continuation_reused"
            )
            self.continuum_stats[counter] += 1
        payload["continuum_prior_kv_outcome"] = prior_kv_outcome
        payload["continuum_prior_release"] = arrival_state.get("release_detail")
        payload["continuum_prior_kv_evicted"] = prior_kv_evicted
        payload["continuum_continuation_was_pinned"] = (
            arrival_state.get("status") == "active"
        )
        payload["continuum_stats"] = dict(self.continuum_stats)
        self._continuum_arrival_mono.pop(request.request_id, None)
        self._continuum_preemption_started_mono.pop(request.request_id, None)
        return payload

    def _free_blocks(self, request: Any) -> None:
        params = self._params(request)
        ttl_ms = float(params.get("continuum_ttl_ms", 0.0)) if params else 0.0
        last_turn = bool(params.get("continuum_last_turn", False)) if params else True
        if not params or ttl_ms <= 0 or last_turn:
            self._continuum_last_finish_event[request.request_id] = {
                "event": "not_pinned",
                "ttl_ms": max(0.0, ttl_ms),
                "last_turn": last_turn,
            }
            if params and not last_turn:
                self._continuum_last_release[str(params["continuum_program_id"])] = {
                    "reason": "unprotected",
                    "turn_index": int(params.get("continuum_turn_index", 0)),
                    "time_mono": time.monotonic(),
                    "block_count": 0,
                    "retained_tokens": 0,
                    "residency_ms": 0.0,
                    "pinned_block_ms": 0.0,
                }
            super()._free_blocks(request)
            return

        program_id = str(params["continuum_program_id"])
        prior = self.continuum_pins.get(program_id)
        if prior is not None:
            self._release_pin(program_id, reason="replaced")
        block_ids = self.kv_cache_manager.get_block_ids(request.request_id)
        block_count = sum(len(group) for group in block_ids)
        utility_density = self._pin_utility_density(params, block_count)
        if not self._admit_pin(params, utility_density):
            self.continuum_stats["pressure_rejected_pins"] += 1
            self._continuum_last_release[program_id] = {
                "reason": "pressure",
                "turn_index": int(params.get("continuum_turn_index", 0)),
                "time_mono": time.monotonic(),
                "block_count": block_count,
                "retained_tokens": int(getattr(request, "num_computed_tokens", 0)),
                "residency_ms": 0.0,
                "pinned_block_ms": 0.0,
            }
            event = {
                "event": "pressure_rejected",
                "ttl_ms": ttl_ms,
                "last_turn": False,
            }
            self._continuum_last_finish_event[request.request_id] = event
            self._trace(
                "ttl_pressure_rejected",
                program_id=program_id,
                request_id=request.request_id,
                block_count=block_count,
                utility_density=utility_density,
            )
            super()._free_blocks(request)
            return
        pinned_mono = time.monotonic()
        pin = _PinnedProgram(
            program_id=program_id,
            program_order=int(params.get("continuum_program_order", 0)),
            request=request,
            deadline_mono=pinned_mono + ttl_ms / 1000.0,
            pinned_mono=pinned_mono,
            ttl_ms=ttl_ms,
            block_count=block_count,
            turn_index=int(params.get("continuum_turn_index", 0)),
            utility_density=utility_density,
        )
        self.continuum_pins[program_id] = pin
        self.continuum_stats["pin_events"] += 1
        self.continuum_stats["pinned_blocks"] += block_count
        event = {
            "event": "ttl_pin",
            "program_id": program_id,
            "request_id": request.request_id,
            "ttl_ms": ttl_ms,
            "block_count": block_count,
            "utility_density": utility_density,
        }
        self._continuum_last_finish_event[request.request_id] = event
        self._trace(
            "ttl_pin",
            **{key: value for key, value in event.items() if key != "event"},
        )

    def _expire_pins(self) -> None:
        now = time.monotonic()
        waiting_programs = {
            str(params["continuum_program_id"])
            for request in self.waiting
            if (params := self._params(request))
        }
        expired = [
            program_id
            for program_id, pin in self.continuum_pins.items()
            if now > pin.deadline_mono and program_id not in waiting_programs
        ]
        for program_id in expired:
            self._release_pin(program_id, reason="expired")

    def _release_pin(self, program_id: str, *, reason: str) -> None:
        pin = self.continuum_pins.pop(program_id, None)
        if pin is None:
            return
        if pin.request.request_id in self.requests:
            self.kv_cache_manager.free(pin.request)
            del self.requests[pin.request.request_id]
        released_mono = time.monotonic()
        residency_ms = max(0.0, (released_mono - pin.pinned_mono) * 1000.0)
        pinned_block_ms = residency_ms * pin.block_count
        retained_tokens = int(getattr(pin.request, "num_computed_tokens", 0))
        release_detail = {
            "reason": reason,
            "turn_index": pin.turn_index,
            "time_mono": released_mono,
            "block_count": pin.block_count,
            "retained_tokens": retained_tokens,
            "residency_ms": residency_ms,
            "pinned_block_ms": pinned_block_ms,
        }
        for waiting_request in self.waiting:
            waiting_params = self._params(waiting_request)
            if (
                waiting_params
                and str(waiting_params["continuum_program_id"]) == program_id
                and int(waiting_params.get("continuum_turn_index", 0))
                == pin.turn_index + 1
            ):
                state = self._continuum_arrival_state.get(waiting_request.request_id)
                if state is not None:
                    state["release_after_arrival"] = reason
                    state["release_detail"] = release_detail
        self._continuum_last_release[program_id] = release_detail
        counter = {
            "reuse": "reuse_unpins",
            "expired": "expired_unpins",
            "forced": "forced_unpins",
            "replaced": "replaced_unpins",
            "pressure": "pressure_unpins",
        }[reason]
        self.continuum_stats[counter] += 1
        self.continuum_stats["pinned_block_ms"] += pinned_block_ms
        self.continuum_stats[f"{reason}_pinned_block_ms"] += pinned_block_ms
        token_counter = (
            "reuse_retained_tokens"
            if reason == "reuse"
            else f"{reason}_released_tokens"
        )
        self.continuum_stats[token_counter] += retained_tokens
        self._trace(
            f"ttl_{reason}_unpin",
            program_id=program_id,
            request_id=pin.request.request_id,
            block_count=pin.block_count,
            ttl_ms=pin.ttl_ms,
            turn_index=pin.turn_index,
            utility_density=pin.utility_density,
            retained_tokens=retained_tokens,
            residency_ms=residency_ms,
            pinned_block_ms=pinned_block_ms,
        )

    def _matching_release(
        self,
        program_id: str,
        turn_index: int,
    ) -> dict[str, Any] | None:
        release = self._continuum_last_release.get(program_id)
        if release and int(release.get("turn_index", -1)) + 1 == turn_index:
            return dict(release)
        return None

    def _admit_pin(
        self,
        params: dict[str, Any],
        candidate_utility_density: float,
    ) -> bool:
        fraction = min(
            1.0,
            max(0.0, float(params.get("continuum_pin_headroom_fraction", 0.0))),
        )
        block_pool = getattr(self.kv_cache_manager, "block_pool", None)
        if fraction <= 0 or block_pool is None:
            return True
        target_free = math.ceil(int(block_pool.num_gpu_blocks) * fraction)
        while (
            int(block_pool.get_num_free_blocks()) < target_free and self.continuum_pins
        ):
            victim = self._select_pressure_victim()
            if self._residual_utility_density(victim) >= candidate_utility_density:
                break
            self._release_pin(victim.program_id, reason="pressure")
        return int(block_pool.get_num_free_blocks()) >= target_free

    @staticmethod
    def _pin_utility_density(params: dict[str, Any], block_count: int) -> float:
        decision = params.get("continuum_ttl_decision")
        reward_ms = 1.0
        if isinstance(decision, dict):
            reward_ms = max(0.0, float(decision.get("selected_reward_ms", 0.0)))
        return reward_ms / max(1, block_count)

    @staticmethod
    def _residual_utility_density(pin: _PinnedProgram) -> float:
        ttl_seconds = max(1e-9, pin.ttl_ms / 1000.0)
        remaining_fraction = min(
            1.0,
            max(0.0, (pin.deadline_mono - time.monotonic()) / ttl_seconds),
        )
        return pin.utility_density * remaining_fraction

    def _select_pressure_victim(self) -> _PinnedProgram:
        return min(
            self.continuum_pins.values(),
            key=lambda pin: (
                self._residual_utility_density(pin),
                -pin.program_order,
                pin.deadline_mono,
            ),
        )

    def _arrival_status(
        self,
        *,
        program_id: str,
        turn_index: int,
        pin_is_prior_turn: bool,
    ) -> str:
        if turn_index <= 0:
            return "first_turn"
        if pin_is_prior_turn:
            return "active"
        release = self._continuum_last_release.get(program_id)
        if release and int(release.get("turn_index", -1)) + 1 == turn_index:
            return str(release.get("reason", "unprotected"))
        return "unprotected"

    @staticmethod
    def _prior_kv_outcome(
        *,
        turn_index: int,
        reused: bool,
        arrival_state: dict[str, Any],
    ) -> str:
        if turn_index <= 0:
            return "first_turn"
        if reused:
            return "reused"
        release_after_arrival = arrival_state.get("release_after_arrival")
        if release_after_arrival:
            return str(release_after_arrival)
        status = str(arrival_state.get("status", "unprotected"))
        return "unprotected" if status == "active" else status

    @staticmethod
    def _params(request: Any) -> dict[str, Any] | None:
        if request is None:
            return None
        params = getattr(request, "kv_transfer_params", None)
        if not isinstance(params, dict) or not params.get("continuum_enabled"):
            return None
        if not params.get("continuum_program_id"):
            return None
        return params

    def _remember_trace_file(self, params: dict[str, Any]) -> None:
        trace_file = params.get("continuum_trace_file")
        if trace_file:
            self._continuum_trace_file = str(trace_file)

    def _trace(self, event: str, **payload: Any) -> None:
        if not self._continuum_trace_file:
            return
        path = Path(self._continuum_trace_file)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"time": time.time(), "event": event, **payload},
                        sort_keys=True,
                    )
                    + "\n"
                )
        except OSError:
            pass
