# P0b-1 Hard-Lease Lifecycle Amendment v1.6

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1-v1.5
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.6`
- Frozen At: `2026-07-31`
- Trigger: adapter implementation complete before first execution
- Execution State At Freeze: BlockPool subgate verified; adapter suite not run

## 1. Adapter Gate Cases

The adapter gate adds these mandatory cases to L1-L14:

- hard-only builder metadata and soft/connector mutual exclusion;
- successful status allowlist and last-turn exclusion;
- acquire-before-base-detach with duplicate source-free idempotence;
- explicit arrival-boundary expiry and `deadline == now`;
- one exact-handle renewal and duplicate child-add no-op/failure;
- admission release after successor prefix-hit ownership;
- add failure and pre-admission cancellation terminal reasons;
- wrong-turn lookup without parent consumption;
- two handles sharing one generation with exact workflow isolation;
- bounded adapter retention map before acquisition;
- deferred free with `M(S)=0`, expiry, and later request detach;
- connector, stream-prefill, resumable, and encoder-input scope negatives;
- reset and shutdown closure without event loss; and
- a real `CurrentVLLMContinuumScheduler` + KVCacheManager + unitary
  FullAttention coordinator CPU lifecycle witness.

The real witness uses cached model configuration only. It allocates and caches
KV through the production scheduler, finishes the source through
`finish_requests`, admits a same-prefix child, observes a positive cached-token
hit, and closes the parent after the child owns its hit reference. It performs
no model forward pass.

## 2. Frozen Adapter Command

Run from `/home/data/25_oyzx/Agentrix/vllm`:

```bash
/usr/bin/timeout 300s /usr/bin/env \
  PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/home/data/25_oyzx/cagent-work:/home/data/25_oyzx/Agentrix/vllm \
  .venv/bin/python -m pytest \
  /home/data/25_oyzx/cagent-work/offload/tests/test_current_continuum_adapter.py \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py \
  tests/v1/core/test_gpu_lifecycle_accounting.py \
  tests/v1/core/test_deferred_block_free.py -q
```

Static commands:

```bash
.venv/bin/ruff check \
  /home/data/25_oyzx/cagent-work/offload/integrations/vllm_current_continuum.py \
  /home/data/25_oyzx/cagent-work/offload/tests/test_current_continuum_adapter.py
.venv/bin/ruff format --check \
  /home/data/25_oyzx/cagent-work/offload/integrations/vllm_current_continuum.py \
  /home/data/25_oyzx/cagent-work/offload/tests/test_current_continuum_adapter.py
git -C /home/data/25_oyzx/cagent-work diff --check -- \
  offload/integrations/vllm_current_continuum.py \
  offload/tests/test_current_continuum_adapter.py
```

The pytest command must pass twice in separate processes under one source
freeze. Any edit invalidates earlier adapter repetitions. BlockPool verification
must also be rerun if either of its two frozen files changes.

## 3. Decision Rule

Any source-reference leak, soft/hard overlap, wrong-lineage renewal, duplicate
terminal, missing event child, retained adapter pointer, zero successor cache
hit in the real witness, or scope-negative mutation yields `HOLD_P0B1`.

Two full passes can grant P0b-1 lifecycle GO within the v1.3 scope. They cannot
support pressure-victim selection, admission-counterfactual, multi-workflow
latency, or critical-path performance claims.
