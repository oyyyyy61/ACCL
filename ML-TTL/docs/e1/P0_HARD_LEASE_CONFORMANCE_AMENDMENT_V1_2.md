# P0 Hard-Lease Conformance Protocol Amendment v1.2

## Material Passport

- Parent: `p0_hard_lease_conformance_v1.1`
- Amendment Version: `p0_hard_lease_conformance_v1.2`
- Timing: after first CPU run, before P0 GO decision
- First-Run Observation: `33 passed, 37 warnings in 4.75s`
- Verification Status: unverified

## Rationale

The first frozen command passed. Independent code review then found four test
coverage gaps that could leave a false-positive P0 GO. The first-run artifact
remains valid for its original cases. This amendment expands the gate before any
scheduler integration or GPU execution.

## Added Cases

1. Release a lease, physically reuse the same slot at a new allocation
   generation, replay the terminal lease handle, and verify zero mutation.
2. Compare a joint counterfactual for overlapping leases directly with one
   atomic batch release of the same lease set.
3. Compare a complete deterministic state digest before and after capacity
   queries, hard-lease counterfactual queries, and rejected idle acquisition.
4. Verify that hard-lease release preserves the cached content mapping and the
   allocation generation.
5. Reject acquisition if an active block retains free-list links or if finite
   inputs produce a non-finite deadline.

## Updated Go Rule

P0a receives `GO` only when the expanded hard-lease test file, the complete soft
TTL retention file, and the GPU lifecycle accounting regression file pass. A
second identical execution must also pass before the evidence is marked
reproduced. The evidence ceiling remains allocator-level causal conformance.

The amended command is:

```bash
.venv/bin/python -m pytest \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py \
  tests/v1/core/test_gpu_lifecycle_accounting.py -q
```
