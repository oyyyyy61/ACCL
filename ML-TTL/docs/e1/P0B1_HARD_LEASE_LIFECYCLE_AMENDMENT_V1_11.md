# P0b-1 Hard-Lease Lifecycle Amendment v1.11

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Amendment: `p0b1_hard_lease_lifecycle_v1.10`
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.11`
- Frozen At: `2026-07-31`
- Trigger: first post-v1.10 static execution
- Observed Result: semantic lint and diff checks passed; format check failed
- Verification Effect: zero passing v1.10 repetitions

## Authorized Mechanical Correction

Run `ruff format` only on:

```text
offload/integrations/vllm_current_continuum.py
offload/tests/test_current_continuum_adapter.py
```

No behavioral change, test relaxation, allocator edit, or protocol change is
authorized. After formatting, restart all static commands and then execute the
complete v1.10/v1.11 CPU suite. The failed format check remains part of the
validation history and contributes no passing repetition.

