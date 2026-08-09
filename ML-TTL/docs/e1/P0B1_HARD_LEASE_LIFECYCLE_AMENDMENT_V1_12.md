# P0b-1 Hard-Lease Lifecycle Amendment v1.12

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Amendment: `p0b1_hard_lease_lifecycle_v1.11`
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.12`
- Frozen At: `2026-07-31`
- Trigger: first narrow v1.11 fault-injection execution
- Observed Result: `1 failed, 6 passed, 61 deselected`
- Verification Effect: zero passing full-suite repetitions

## Failure Classification and Authorized Correction

The soft-overlap negative reached the intended path: no hard lease was issued
and base cleanup completed. Its synthetic soft-protection fixture then lacked
the `deadline` and `content_handle` fields required by the payload's normal TTL
snapshot. Classification: incomplete test fixture after the mechanism witness.

Add only `deadline = None` and the selected block's current content handle to
that synthetic protection. No production behavior, assertion threshold, or
test selection may change. Restart the narrow command before any full-suite
repetition; the failed run remains preserved and counts as no pass.

