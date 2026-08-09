# P0b-1 Hard-Lease Lifecycle Amendment v1.5

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1-v1.4
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.5`
- Frozen At: `2026-07-31`
- Trigger: first pre-test static gate failure
- Pytest Executed Before Freeze: no

## Observed Failure

The first static pass produced:

```text
ruff check: FAIL, one E501 at block_pool.py:2324
ruff format --check: FAIL, two files require formatting
git diff --check: PASS
```

## Authorized Correction

Apply only repository `ruff format` to:

```text
vllm/v1/core/block_pool.py
tests/v1/core/test_hard_kv_lease.py
```

Then restart all three v1.4 static commands. No failed static result counts as a
conformance repeat, and no pytest result exists under the pre-format freeze.
All semantic protocol requirements remain unchanged.
