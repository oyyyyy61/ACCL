# P0b-1 Hard-Lease Lifecycle Amendment v1.1

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.1`
- Frozen At: `2026-07-31`
- Trigger: independent pre-execution gate review
- Execution State At Freeze: no P0b-1 conformance run performed

## 1. Terminal Event Capacity Is Reserved

The event-buffer fail-closed rule cannot prevent deadline, cancellation, or
safety cleanup. Each acquired block reserves capacity for its future terminal
event for the entire active lease lifetime.

The invariant is:

```text
retained_events + reserved_terminal_events <= event_limit
```

An acquisition of `n` block generations requires capacity for `n` acquired
events and `n` future terminal events before any reference mutation. A renewal
requires capacity for its `n` renewed events while preserving all terminal
reservations. A terminal transition converts its reservation into a retained
terminal event, so it remains executable even when the logical buffer capacity
is otherwise exhausted.

Acquisition or renewal overflow must leave the full allocator, lease, event,
sequence, statistics, and reservation state unchanged. Terminal cleanup must
still complete exactly once at the same state boundary.

## 2. Production-Boundary Witness

Fake-pool and `__new__` adapter tests can isolate call ordering but cannot alone
establish the P0b-1 production lifecycle claim. L14 therefore requires at least
one CPU-only witness that combines the real
`CurrentVLLMContinuumScheduler` lifecycle method with a real `BlockPool` hard
lease transition. The witness must show:

1. source completion acquires before the source request reference falls;
2. the detached source leaves lease-only physical occupancy;
3. an on-time continuation renews without adding a physical reference;
4. first admission or cancellation closes the exact parent handle; and
5. zero hard leases and zero terminal reservations remain at the barrier.

This witness may use a minimal scheduler fixture and may stub unrelated model
execution components. It must call the production adapter methods and the real
BlockPool APIs.

## 3. Gate Effect

The parent L13 case is replaced by the reserved-capacity invariant and atomic
overflow checks above. The parent L14 case includes the production-boundary
witness. All other scope limits and GO/HOLD rules remain unchanged.
