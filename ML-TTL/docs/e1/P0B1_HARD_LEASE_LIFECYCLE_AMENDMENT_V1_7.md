# P0b-1 Hard-Lease Lifecycle Amendment v1.7

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1-v1.6
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.7`
- Frozen At: `2026-07-31`
- Trigger: first adapter pre-test static failure
- Adapter Pytest Executed Before Freeze: no

## Observed Failure

```text
ruff check: FAIL, eight E501 findings and one I001 import-order finding
ruff format --check: FAIL, two files require formatting
git diff --check: PASS
```

## Authorized Correction

Apply repository `ruff check --fix` for the safe import-order correction, then
repository `ruff format`, limited to:

```text
offload/integrations/vllm_current_continuum.py
offload/tests/test_current_continuum_adapter.py
```

Restart all v1.6 static commands afterward. No semantic change or adapter
pytest result is authorized under the pre-format freeze.
