# ACCL

ACCL studies dependency-aware KV-cache leasing for overloaded multi-workflow LLM
systems. The implementation combines an experiment/workload layer (`ML-TTL`), a
scheduler and policy layer (`offload`), a frozen Open Deep Research workflow, and
the exact customized vLLM source snapshot used by the current experiments.

## Current evidence boundary

- P4aa provides scoped end-to-end evidence under its frozen overload workload:
  throughput and SLO goodput improved over the fixed policy and the frozen
  topology-TTL Continuum reproduction; mean and P95 JCT remain inconclusive.
- P4ab is retained as a boundary result. Its adaptive-Continuum comparison did
  not show endpoint gains, and its aware/blind actions selected identical victims
  in all comparable actions. It cannot identify the independent effect of
  criticality ranking.
- P4ac/P4ad are development canaries for capacity-matched victim selection and
  branching exposure. Their artifacts do not authorize a paper-level performance
  claim.

Selected compact formal artifacts retain their original bytes under
`ML-TTL/results/e1u`; multi-gigabyte raw traces and server logs are excluded.
Current source has advanced beyond the formal P4ab v1.1 snapshot, so these
artifacts are evidence records rather than manifests for a new execution.
Portable manifests under `ML-TTL/configs/runtime` are generated from this
repository state.

Historical freeze manifests and research ledgers retain original-machine paths
as provenance fields. Current runners, setup scripts, and runtime manifests use
clone-relative paths or the `ACCL_*` environment variables.

## Repository layout

```text
ACCL/
├── ML-TTL/                    experiment code, tests, workloads, data, artifacts
├── offload/                   ACCL policy, scheduler integration, runtime support
├── third_party/vllm/          customized vLLM source snapshot
├── third_party/open_deep_research/
│                               pinned ODR workflow source
├── datasets/                  compact Agentrix/SWE-Bench inputs
├── scripts/                   setup, manifest generation, and preflight checks
└── pyproject.toml             locked CPU/ODR environment definition
```

Models, virtual environments, compiled extensions, server logs, scheduler
snapshots, and multi-gigabyte raw traces are intentionally excluded. They are not
required to inspect the implementation or rerun the current workload family.

## Hardware and software

The frozen experiments used Linux, Python 3.12, one 24 GB RTX 4090, Qwen3-8B,
CUDA 13, and bfloat16. A new machine needs:

- an NVIDIA GPU with enough memory for the selected experiment geometry;
- a compatible NVIDIA driver and CUDA toolchain;
- `git`, `curl`, and `uv`;
- a local Qwen3-8B model directory.

The model snapshot used in the original runs was ModelScope commit
`26028140be3ee69b82b1d1450179ab71bb1121b9`. Model weights are external to Git.

## Setup

```bash
git clone https://github.com/oyyyyy61/ACCL.git
cd ACCL
export ACCL_MODEL_PATH=/absolute/path/to/Qwen3-8B
./scripts/setup.sh
./scripts/preflight.sh
```

`setup.sh` creates two environments:

- `.venv` for ODR, MCP, summaries, and tests;
- `third_party/vllm/.venv` for the customized server.

The default vLLM install pins a currently available precompiled extension to the
public source ancestor `0ca39c4f1fc450339f57ceca6bddc2af1abe84a5`. The
original environment used `0.1.dev18192+g173016d22`, PyTorch 2.11.0, and CUDA
13.0; its old extension wheel is no longer present in the public wheel index.
Use `ACCL_VLLM_INSTALL_MODE=source` for strict source/runtime alignment or when
the precompiled wheel does not support the target machine. Set
`ACCL_SKIP_VLLM_INSTALL=1` to use an existing environment and provide
`ACCL_VLLM_PYTHON` explicitly.

## CPU validation

The current P4aa-P4ad/P4z gate is:

```bash
./scripts/test_mainline.sh
```

The source environment used during packaging passed 150 focused tests. The full
historical suite contains frozen-hash tests tied to earlier source states and is
kept outside the default gate.

## GPU entry points

Every runner derives paths from the clone location and accepts environment
overrides from `.env.example`.

```bash
# Current capacity-matched branching canary.
./ML-TTL/tools/p4ad_run_four_way_capacity_matched_c480_e3_20260809.sh

# Earlier prospective and boundary matrices.
./ML-TTL/tools/p4aa_run_prospective_matrix_20260806.sh
./ML-TTL/tools/p4ab_run_branching_pressure_matrix_20260807.sh established
```

New outputs go to `runs/`, which is ignored by Git. Historical result JSON files
are never overwritten by the default commands.

Read `ML-TTL/docs/e1/ACCL_RESEARCH_HANDOFF_20260731.md` for the research ledger,
`ML-TTL/docs/e1/P4AA_BASELINE_PROVENANCE_20260807.md` for baseline provenance,
and `ML-TTL/docs/e1/P4AA_P4AB_PAPER_RESULTS_20260809.md` for the current paper
claim boundary.
