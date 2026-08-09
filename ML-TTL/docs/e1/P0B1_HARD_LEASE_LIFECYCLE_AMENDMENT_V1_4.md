# P0b-1 Hard-Lease Lifecycle Amendment v1.4

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1-v1.3
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.4`
- Frozen At: `2026-07-31`
- Trigger: pre-execution reproducibility and teardown review
- Execution State At Freeze: no P0b-1 conformance run performed

## 1. Teardown Interpretation

The parent GO phrase "active leases are zero at every test barrier" means each
case teardown and each suite-level safety barrier. Intermediate assertions in
L1, L2, and L4 intentionally observe an active lease. Every case must still
close all leases and reduce terminal-event reservations to zero before exit.

## 2. Remaining Bounded State

The adapter retention/lineage map receives a configured positive integer cap.
Overflow fails before acquiring a new lease. Expiry, admission, cancellation,
add failure, reset, and shutdown remove matching adapter pointers. Event rows
are drained by one scheduler-level consumer and grouped by exact lease ID;
request callbacks cannot drain the global buffer.

## 3. Time and Batch Atomicity

`NaN`, infinity, or a release/renew/expiry timestamp preceding acquisition
fails before mutation. `deadline == now` expires. A batch containing any
malformed, wrong-epoch, or future handle leaves every valid handle active and
the complete state digest unchanged.

## 4. Frozen BlockPool Subgate Command

Run from `/home/data/25_oyzx/Agentrix/vllm` with no visible GPU:

```bash
/usr/bin/timeout 180s /usr/bin/env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= \
  .venv/bin/python -m pytest \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py \
  tests/v1/core/test_gpu_lifecycle_accounting.py -q
```

Static commands:

```bash
.venv/bin/ruff check \
  vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
.venv/bin/ruff format --check \
  vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
git diff --check -- \
  vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
```

The pytest command must pass in two independent processes under one source
freeze. This subgate can verify L9-L13 and P0a regression only; it cannot grant
overall P0b-1 GO before adapter and real-scheduler cases pass.

## 5. Final Provenance

The validation records both checkout HEADs, branches, dirty status, relevant
file SHA-256 values, exact commands, process-local durations, warning classes,
Python/pytest/torch versions, import path, and GPU visibility. Any edit after
the first repeat invalidates that pair.
