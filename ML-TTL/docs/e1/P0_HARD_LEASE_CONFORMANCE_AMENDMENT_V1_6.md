# P0 Hard-Lease Conformance Protocol Amendment v1.6

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent: `p0_hard_lease_conformance_v1.5`
- Amendment Version: `p0_hard_lease_conformance_v1.6`
- Frozen At: `2026-07-31`
- Trigger: independent post-pass ownership audit during P0b-1
- Prior Gate Result: `57 passed` twice under v1.5
- Gate Effect At Freeze: `HOLD_P0A_REVERIFY`; all prior repetitions are historical

## 1. Observed Contract Defect

Acquisition checked only `block.ref_cnt > 0`. After the source request detached,
an existing hard lease itself kept `ref_cnt == 1`, so that lease-only reference
could satisfy a later acquisition for another owner. This contradicts v1.1's
requirement that acquisition occur while a non-lease request reference is live.

## 2. Frozen Correction

For every selected `(physical_slot, allocation_generation)`, acquisition must
preflight the active hard-reference ledger and require:

```text
block.ref_cnt > active_hard_lease_refs(slot, generation)
```

The full selected set is validated before handle issuance, reference mutation,
event reservation, statistics, or free-queue mutation. A lease-only block must
fail with a complete state digest unchanged.

At scheduler scope, the adapter must additionally select each block from the
source request's current coordinator block table before base detach. The
BlockPool check proves the presence of at least one non-hard reference; the
scheduler mapping supplies request ownership. The low-level API does not claim
adversarial authentication of a caller-supplied owner string.

## 3. Required Cases

- Acquire from a live source request, detach the source, then attempt a second
  acquisition from the lease-only generation. It must fail atomically.
- The existing overlapping-lease case must model a live request reference at
  each acquisition boundary and retain its set-marginal release assertions.
- Idle cached, null, unhashed, foreign-pool, stale-generation, event-capacity,
  expiry, invalidation, and free-queue regressions remain mandatory.
- The P0b-1 real scheduler witness must show that selected generations occur in
  the exact source request block table at acquisition.

## 4. Reverification Rule

Any edit to `block_pool.py` or `test_hard_kv_lease.py` resets the passing count.
Static checks and the complete P0b-1 frozen CPU suite must pass in two separate
processes under one source freeze. A lease-only acquisition, partial mutation,
or scheduler acquisition outside the source block table yields `HOLD_P0A` and
keeps P0b-1/P0b-2 paused.

