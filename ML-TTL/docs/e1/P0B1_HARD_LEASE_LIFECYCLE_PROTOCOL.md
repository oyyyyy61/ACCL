# P0b-1 Hard-Lease Lifecycle Protocol

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Evidence: `P0_HARD_LEASE_CONFORMANCE_VALIDATION.md`
- Protocol Version: `p0b1_hard_lease_lifecycle_v1`
- Frozen At: `2026-07-31`
- Evidence Level: CPU scheduler-lifecycle conformance
- Initial Status: `HOLD_BEFORE_EXECUTION`

## 1. Question

Can the verified P0a physical-reference primitive be attached to the Continuum
request lifecycle with bounded replay state, explicit scheduling-boundary
expiry, auditable per-generation events, and no soft-TTL confounding?

P0b-1 does not select pressure victims and does not claim an admission flip.

## 2. Effective Mechanism

### Hard-only policy intent

The hard arm uses `keep_gpu_hard_leased`. Soft TTL continues to recognize only
`keep_gpu_protected`. A hard-arm request must therefore finish with zero active
soft TTL protections for its selected blocks.

### Acquire and terminal boundaries

1. Acquire before `Scheduler._free_request()` detaches the source request. Only
   successful non-final Continuum turns are eligible.
2. Acquire one reference per unique, full, cached physical block selected by the
   hard intent. The request must still own a live reference.
3. Expire once at the start of `add_request()` and once before each scheduler
   step, using one explicit monotonic decision timestamp.
4. An on-time continuation renews the parent lease through a bounded
   arrival-to-admission interval. A late arrival cannot revive it.
5. Successful first admission releases the parent lease after the continuation
   owns its cache-hit references and before the scheduler call returns.
6. Add failure, cancellation before admission, workflow terminal, content
   invalidation, and a safety barrier each close the relevant lease once.
7. Deferred request free may retain the original request reference after hard
   acquisition. In that interval the lease has zero marginal reclaimability;
   releasing it remains safe and the deferred request ref closes later.

## 3. Bounded Handle Contract

Handles use a pool epoch and global monotonic sequence:

```text
hard-kv:<pool_epoch>:<sequence>
```

- The sequence advances only after full acquisition preflight.
- Owner IDs remain payload fields and do not require an owner-generation map.
- Active handles have a configured upper bound.
- Terminal replay uses an ordered tombstone window with a configured upper
  bound.
- A handle compacted below the issued high watermark returns a terminal no-op.
- A malformed handle, wrong epoch, or future sequence fails closed.
- Handles are never reused, so compacted replay cannot affect a newer allocation
  generation.

## 4. Event Contract

Each physical `(slot, allocation_generation)` emits an independent
`hard_kv_lease_event_v1` row. A multi-block handle therefore produces multiple
child rows.

Required fields:

```text
event_id, event_type, timestamp, lease_id, owner_request_id,
physical_slot, allocation_generation, content_handles,
acquired_at, deadline, terminal_status, reason,
set_marginal_reclaimable_blocks, free_blocks_before,
free_blocks_after, observed_free_delta
```

Event types are `acquired`, `renewed`, and `terminal`. Terminal status is
`completed` for deadline expiry and `cancelled` for admission, cancellation,
invalidation, or safety release. Duplicate/compacted replay emits no new event.
The event buffer is drained explicitly and fails closed at a configured limit.

## 5. Frozen CPU Cases

| ID | Case | Pass condition |
|---|---|---|
| L1 | hard-only intent | Selected hard blocks have active hard leases and zero soft TTL protections after source detach. |
| L2 | successful finish | Acquire precedes request-ref release; lease-only blocks remain physically unavailable. |
| L3 | abort/error/last turn | No hard lease is acquired. |
| L4 | on-time arrival | Parent lease deadline renews; no physical ref is added. |
| L5 | late arrival | Expiry occurs first and renewal reports zero. |
| L6 | first admission | Parent lease closes once after successor cache-hit refs are acquired. |
| L7 | pre-admission cancel/add failure | Parent lease closes once with the exact reason. |
| L8 | deferred free | Hard acquire remains safe while request ref is pending; expiry and later deferred detach conserve refs. |
| L9 | bounded tombstones | `cap + 1` terminal handles leave exactly `cap` tombstones and zero active leases. |
| L10 | compacted replay after slot reuse | Old handle is a no-op and the newer generation digest is unchanged. |
| L11 | malformed/wrong-epoch/future handle | Release fails before mutation. |
| L12 | per-block events | Every acquired child has one terminal; event order and free delta agree with runtime state. |
| L13 | event buffer bound | Overflow fails closed; draining preserves event order and clears retained rows. |
| L14 | existing regressions | P0a, soft TTL, GPU lifecycle, deferred free, and adapter tests pass. |

## 6. Go/No-Go

P0b-1 receives `GO` only when L1-L14 pass twice under an identical source
freeze, static checks pass, active leases are zero at every test barrier, and no
soft TTL protection is present in the hard arm.

Any reference leak, duplicate terminal, unbounded map, soft/hard double
protection, event loss, late renewal, or terminal replay mutation yields
`HOLD_P0B1`. Scheduler admission and GPU work remain paused.

## 7. Reserved P0b-2 Boundary

The later pure feasibility query is limited initially to unitary full-attention,
decoder-only, fresh waiting requests with a frozen queue head and frozen token
plan. It must compute both free-capacity and candidate-demand changes. A lease
block reused by the candidate contributes `+1 free` and `+1 required`, so it
cannot create a false admission flip.
