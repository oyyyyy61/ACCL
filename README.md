# ACCL

ACCL is a dependency-aware KV-cache leasing system for overloaded,
multi-workflow LLM serving. This repository contains the experiment layer, the
ACCL scheduler and lease implementation, frozen Open Deep Research (ODR)
workflows, a customized vLLM source snapshot, portable manifests, and compact
evidence artifacts.

The instructions below are the supported path for cloning ACCL onto a new
single-GPU server and continuing the current Qwen3-8B experiments.

## Current research checkpoint

The repository state is current through the completed 2026-08-11
DeepResearchBench H2, L1, and M1 blocks. H2 shows that the large H1 throughput
deficit is order-sensitive, while ACCL mean JCT remains higher in both orders.
The guarded optional-headroom treatment in L1 and the delayed fanout-promotion
treatment in M1 both reduced endpoint utility and are retained as negative
development evidence. The frozen v5 victim ranking and release budget remain
the reference policy. The next bounded gate is an offline consumer-set census
and replay that looks for leases whose downstream consumer set has become empty
after terminal, cancellation, or failure events; a new GPU treatment is
eligible only after that replay establishes natural exposure without reducing
fan-in hits or increasing critical recomputation.

A new Codex conversation should read [the ML-TTL mainline guide](ML-TTL/README.md)
and [the scheduler/runtime guide](offload/README.md) before changing code or
launching GPU cells. The July 31 handoff remains the conceptual and early
evidence record; its P4aa execution gate is superseded by the P4ae and H1-M1
results documented here and in the ML-TTL guide.

## Table of contents

- [Current research checkpoint](#current-research-checkpoint)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Validation](#validation)
- [Usage](#usage)
  - [Server smoke test](#server-smoke-test)
  - [Experiment runners](#experiment-runners)
  - [Segmented and repeated runs](#segmented-and-repeated-runs)
- [Result summaries](#result-summaries)
- [Outputs and artifacts](#outputs-and-artifacts)
- [Troubleshooting](#troubleshooting)
- [Provenance and evidence boundary](#provenance-and-evidence-boundary)

## Prerequisites

The frozen experiment environment used:

- Linux and Bash;
- Python 3.12;
- one 24 GB NVIDIA RTX 4090;
- Qwen3-8B in bfloat16;
- PyTorch `2.11.0+cu130` and CUDA runtime `13.0`;
- one GPU per experiment process.

A new server needs `git`, Git LFS, `curl`,
[`uv`](https://docs.astral.sh/uv/) (validated with `0.10.11`), `nvidia-smi`, a compatible NVIDIA driver,
and enough local storage for the Python environments and model. The default
precompiled installation carries CUDA 13 runtime packages. A source build also
needs a CUDA 13 build toolchain and a compatible host compiler.

Model weights are external to this repository. The original runs used the
Qwen3-8B ModelScope snapshot at commit
`26028140be3ee69b82b1d1450179ab71bb1121b9`. The selected model directory must
contain:

- `config.json` and `tokenizer_config.json`;
- `tokenizer.json` or `tokenizer.model`;
- `.safetensors` or `.bin` weights;
- every shard named by `model.safetensors.index.json`, when that index exists.

The current runners assume the single-GPU geometry frozen in their manifests.
Changing GPU count, model identity, KV-block capacity, output caps, or launch
flags creates a new experiment configuration.

## Installation

Clone the repository:

```bash
git clone https://github.com/oyyyyy61/ACCL.git
cd ACCL
```

Download the frozen Qwen3-8B snapshot into the ignored `models/` directory.
Git LFS must be installed through the host operating system first:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone \
  https://www.modelscope.cn/Qwen/Qwen3-8B.git models/Qwen3-8B
GIT_LFS_SKIP_SMUDGE=1 git -C models/Qwen3-8B checkout \
  26028140be3ee69b82b1d1450179ab71bb1121b9
git -C models/Qwen3-8B lfs pull
```

That revision was verified against the ModelScope repository during packaging.
An existing byte-complete copy at the same revision can be used instead. Create
the local environment file:

```bash
cp .env.example .env
```

Edit `.env` and set `ACCL_MODEL_PATH` to the absolute Qwen3-8B directory. Load
the file into every new shell before using ACCL:

```bash
set -a
source .env
set +a
```

`.env` is ignored by Git and is not loaded automatically by the shell runners.

Install both environments:

```bash
./scripts/setup.sh
```

The setup script creates:

- `.venv` for ODR, MCP, result summaries, and tests, locked by `uv.lock`;
- `third_party/vllm/.venv` for the customized server, constrained by
  `third_party/vllm/requirements/accl-cu130-runtime.txt` at runtime and build
  time.

The default vLLM installation is editable and uses the available cu130
precompiled extension from public ancestor
`0ca39c4f1fc450339f57ceca6bddc2af1abe84a5`. Re-running `setup.sh` reuses the
existing environments.

For strict compiled-extension alignment with the vendored source, build from
source:

```bash
ACCL_VLLM_INSTALL_MODE=source ./scripts/setup.sh
```

To prepare only the CPU/ODR environment, or to supply a previously prepared
vLLM environment:

```bash
ACCL_SKIP_VLLM_INSTALL=1 ./scripts/setup.sh
export ACCL_VLLM_PYTHON=/absolute/path/to/vllm-python
```

The final preflight still checks that the supplied Python can import the custom
hard-lease API and compiled CUDA extension.

## Configuration

The common settings are defined in `.env.example`:

| Variable | Default or purpose |
|---|---|
| `ACCL_MODEL_PATH` | Required absolute path to Qwen3-8B; clone-local fallback is `models/Qwen3-8B` |
| `ACCL_GPU_ID` | GPU index, default `0` |
| `ACCL_SERVER_HOST` | vLLM bind host, default `127.0.0.1` |
| `ACCL_SERVER_PORT` | vLLM port, default `8100` |
| `ACCL_VLLM_INSTALL_MODE` | `precompiled` by default; `source` builds the vendored snapshot |
| `ACCL_TORCH_BACKEND` | Default `cu130` |
| `ACCL_VLLM_MAIN_CUDA_VERSION` | Default `13.0` |
| `ACCL_VLLM_WHEEL_VARIANT` | Default `cu130` |
| `VLLM_PRECOMPILED_WHEEL_COMMIT` | Default public wheel ancestor shown above |
| `ACCL_VLLM_CONSTRAINTS` | Required custom constraints file for a non-cu130 stack |
| `ACCL_ODR_PYTHON` | Override `.venv/bin/python` |
| `ACCL_VLLM_PYTHON` | Override `third_party/vllm/.venv/bin/python` |
| `ACCL_DATA_ROOT` | Optional data root for the lower-level `offload` benchmarks |
| `ACCL_OUTPUT_ROOT` | Optional output root for the lower-level `offload` benchmarks |

Current P4 runners have their own output variables, including
`P4AA_OUTPUT_ROOT`, `P4AB_OUTPUT_ROOT`, `P4AC_OUTPUT_ROOT`,
`P4AD_OUTPUT_ROOT`, `P4AE_OUTPUT_ROOT`, and `P4Z_OUTPUT_ROOT`. Their defaults
are under `runs/`.

The DeepResearchBench runners use `DRB_CANARY_OUTPUT_ROOT` for D1/F1/D2,
`DRB_FORMAL_OUTPUT_ROOT` for H1, and `DRB_H2_OUTPUT_ROOT`,
`DRB_L1_OUTPUT_ROOT`, or `DRB_M1_OUTPUT_ROOT` for the three later blocks.
Their manifest and summary locations can be overridden with the matching
`DRB_*_MANIFEST` and `DRB_*_SUMMARY_OUTPUT` variables. Defaults use
`ML-TTL/configs/runtime/` and `runs/`.

The pinned DeepResearch Bench `query.jsonl` is included at
`datasets/deepresearchbench/query.jsonl`. Set
`ACCL_DEEPRESEARCHBENCH_QUERY_PATH` only when validating another byte-identical
copy; the loader rejects a source whose SHA-256 differs from the frozen
selection manifest.

The packaged and validated stack is cu130. A different CUDA/PyTorch stack must
provide a matching constraints file and set the backend, CUDA version, wheel
variant, and preflight expectations explicitly:

```bash
export ACCL_TORCH_BACKEND=<uv-torch-backend>
export ACCL_VLLM_MAIN_CUDA_VERSION=<cuda-version>
export ACCL_VLLM_WHEEL_VARIANT=<wheel-variant>
export ACCL_VLLM_CONSTRAINTS=/absolute/path/to/constraints.txt
export ACCL_EXPECTED_TORCH_VERSION=<torch-version>
export ACCL_EXPECTED_TORCH_CUDA=<torch-cuda-version>
```

This alternate path needs its own server validation before producing comparable
performance evidence.

## Validation

Run the CPU/source gate after installation:

```bash
./scripts/test_mainline.sh
```

The packaging environment passes 216 focused tests covering the
P4aa-P4ae/P4z paths, DeepResearchBench snapshots and matrices,
ranked-overlimit scheduling, summary semantics, and frozen-evidence integrity.
It is useful on a host without a free GPU.

Before any GPU experiment, load `.env` and run the complete preflight:

```bash
set -a
source .env
set +a
./scripts/preflight.sh
```

Preflight checks the selected GPU, model and tokenizer files, vendored ODR
identity, customized hard-lease API, exact default Torch/CUDA versions, compiled
vLLM extension, portable manifest hashes, and the focused test gate. A valid
default installation ends with:

```text
ACCL preflight passed
```

The preflight imports CUDA code but does not load Qwen3-8B or measure serving
performance. Use the server smoke test next.

## Usage

### Server smoke test

The following foreground command uses the same c512 server contract as the
current runners. Start it from the repository root after loading `.env`:

```bash
source ML-TTL/tools/accl_env.sh
accl_require_runtime

/usr/bin/env \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  CUDA_VISIBLE_DEVICES="$gpu_id" \
  PYTHONPATH="$server_pythonpath" \
  "$vllm_python" -m vllm.entrypoints.openai.api_server \
  --model "$model_path" \
  --served-model-name qwen3-8b \
  --host "$server_host" \
  --port "$server_port" \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.82 \
  --num-gpu-blocks-override 512 \
  --enforce-eager \
  --enable-prefix-caching \
  --disable-hybrid-kv-cache-manager \
  --generation-config vllm \
  --scheduling-policy priority \
  --scheduler-cls offload.integrations.vllm_current_continuum.CurrentVLLMContinuumScheduler \
  --middleware ml_ttl.accl_control_middleware.accl_control_middleware \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --structured-outputs-config.backend xgrammar \
  --enable-prompt-tokens-details \
  --trust-remote-code
```

In a second shell, load the environment and check readiness:

```bash
set -a
source .env
set +a
source ML-TTL/tools/accl_env.sh
curl -fsS "$server_url/health"
```

An HTTP 200 and exit status 0 confirm that the model and customized server
loaded. Stop the foreground server with `Ctrl+C` before launching an experiment;
each experiment runner manages its own fresh server.

### Experiment runners

Run one matrix at a time on an otherwise idle GPU. Each runner starts the frozen
MCP service, starts a fresh customized vLLM server for every cell, waits for
health, executes the workload, records telemetry, stops the server, and checks
that GPU memory returns to its fresh-server range. P4ae permits at most 512 MiB
above the measured idle baseline; the earlier runners require less than
1024 MiB.

The paper-facing system matrix is P4aa:

```bash
./ML-TTL/tools/p4aa_run_prospective_matrix_20260806.sh
```

The stronger adaptive-Continuum boundary matrix is P4ab. `established` uses 512
KV blocks and `tight` uses 480:

```bash
./ML-TTL/tools/p4ab_run_branching_pressure_matrix_20260807.sh established
./ML-TTL/tools/p4ab_run_branching_pressure_matrix_20260807.sh tight
```

The latest five-arm confirmatory matrix is P4ae. It runs 25 fresh-server cells
covering five cyclic orders and six workflows per cell:

```bash
./ML-TTL/tools/p4ae_run_five_arm_matrix_20260809.sh
```

Its arms are ACCL online criticality, static-DAG `1/4` criticality, a
capacity-matched criticality-blind control, the internal paper-derived adaptive
Continuum reproduction, and a matched leases-off control. The leases-off arm
uses the same instrumented scheduler and middleware while disabling retention
and priority controls; it is not stock upstream vLLM. Historical arm keys retain
the `c768` suffix, while the frozen P4ae manifest and server launch use 512 KV
blocks.

The current packaged capacity-matched branching runner is reverse-order P4ad
E4 at c512:

```bash
./ML-TTL/tools/p4ad_run_four_way_capacity_matched_c512_e4_20260809.sh
```

This command reproduces the packaged E4 block. E4 found no alternative victim
tuple inside the frozen capacity-matching contract, so another identical E4 run
is an operational reproduction and does not resolve the next research question.

The DeepResearchBench sequence has seven clone-ready entry points:

```bash
# Eight-task integration canary.
./ML-TTL/tools/deepresearchbench_run_three_arm_canary_20260810.sh

# Bounded ranked-overlimit controller diagnosis.
./ML-TTL/tools/deepresearchbench_run_ranked_fallback_development_20260810.sh

# Repaired three-arm mainline validation.
./ML-TTL/tools/deepresearchbench_run_mainline_validation_20260810.sh

# Frozen disjoint 24-task prospective block.
./ML-TTL/tools/deepresearchbench_run_formal_h1_20260810.sh

# Reversed-order treatment validation.
./ML-TTL/tools/deepresearchbench_run_formal_h2_reverse_20260810.sh

# Negative optional-headroom development ablation.
./ML-TTL/tools/deepresearchbench_run_guarded_headroom_l1_20260810.sh

# Negative dependency-lifecycle AB/BA ablation.
./ML-TTL/tools/deepresearchbench_run_dependency_lifecycle_m1_20260811.sh
```

D1, F1, and D2 each run three fresh-server cells. H1 and M1 run four; H2 and L1
run two. D1 and F1 are diagnostic; D2 is a positive single-repeat validation;
H1/H2 form the prospective and order-reversal boundary. L1/M1 are completed
negative development ablations and are provided for reproducibility, with no
recommendation to add repetitions. These runners wait for an idle GPU and can
be resumed with a closed cell interval.

Available runner interfaces are:

| Experiment | Runner interface | Cells | Role |
|---|---|---:|---|
| P4aa | `p4aa_run_prospective_matrix_20260806.sh [start-cell [end-cell]]` | 9 | ACCL, Fixed, and Continuum-topology system matrix |
| P4ab | `p4ab_run_branching_pressure_matrix_20260807.sh {established\|tight} [start-cell [end-cell]]` | 16 | Four-arm stronger-baseline boundary matrix |
| P4ae | `p4ae_run_five_arm_matrix_20260809.sh [start-cell [end-cell]]` | 25 | Five-arm criticality and retention confirmatory matrix |
| P4ac C2 | `p4ac_run_capacity_matched_canary_20260809.sh [start-cell [end-cell]]` | 2 | Capacity-matching development canary |
| P4ad E1 | `p4ad_run_capacity_matched_canary_20260809.sh [start-cell [end-cell]]` | 2 | Four-way branching exposure |
| P4ad E2 | `p4ad_run_four_way_capacity_matched_e2_20260809.sh [start-cell [end-cell]]` | 2 | Exposure-qualified repeat |
| P4ad E3 | `p4ad_run_four_way_capacity_matched_c480_e3_20260809.sh [start-cell [end-cell]]` | 2 | Tight-capacity repeat |
| P4ad E4 | `p4ad_run_four_way_capacity_matched_c512_e4_20260809.sh [start-cell [end-cell]]` | 2 | Reverse-order c512 repeat |
| P4z D1 | `p4z_run_ttft_development_d1_20260806.sh [start-position]` | 2 | TTFT development comparison |
| P4z D2 | `p4z_run_adaptive_headroom_development_d2_20260806.sh [start-position]` | 3 | Adaptive-headroom development comparison |
| DRB D1 | `deepresearchbench_run_three_arm_canary_20260810.sh [start-cell [end-cell]]` | 3 | Eight-task integration and bottleneck canary |
| DRB F1 | `deepresearchbench_run_ranked_fallback_development_20260810.sh [start-cell [end-cell]]` | 3 | Ranked-overlimit negative controller diagnosis |
| DRB D2 | `deepresearchbench_run_mainline_validation_20260810.sh [start-cell [end-cell]]` | 3 | Repaired common-protocol mainline validation |
| DRB H1 | `deepresearchbench_run_formal_h1_20260810.sh [start-cell [end-cell]]` | 4 | Disjoint 24-task prospective formal block |
| DRB H2 | `deepresearchbench_run_formal_h2_reverse_20260810.sh [start-cell [end-cell]]` | 2 | Blind-to-aware order-reversal validation |
| DRB L1 | `deepresearchbench_run_guarded_headroom_l1_20260810.sh [start-cell [end-cell]]` | 2 | Guarded optional-headroom negative ablation |
| DRB M1 | `deepresearchbench_run_dependency_lifecycle_m1_20260811.sh [start-cell [end-cell]]` | 4 | Fanout lifecycle AB/BA negative ablation |

All paths in the table are under `ML-TTL/tools/`. P4ac/P4ad and P4z are bounded
development experiments. Their point estimates do not replace the P4aa system
matrix.

### Segmented and repeated runs

P4aa accepts a closed cell interval from 1 to 9. For example:

```bash
./ML-TTL/tools/p4aa_run_prospective_matrix_20260806.sh 1 3
./ML-TTL/tools/p4aa_run_prospective_matrix_20260806.sh 4 6
./ML-TTL/tools/p4aa_run_prospective_matrix_20260806.sh 7 9
```

P4ab accepts a closed interval from 1 to 16:

```bash
./ML-TTL/tools/p4ab_run_branching_pressure_matrix_20260807.sh established 1 4
```

P4ae accepts a closed interval from 1 to 25:

```bash
./ML-TTL/tools/p4ae_run_five_arm_matrix_20260809.sh 1 5
./ML-TTL/tools/p4ae_run_five_arm_matrix_20260809.sh 6 25
```

Use the same output root for non-overlapping segments of one matrix. Every run
directory is created with an absence check, so a completed cell cannot be
silently overwritten. Give an independent repetition a new output root:

```bash
P4AD_OUTPUT_ROOT="$PWD/runs/p4ad_capacity_matched_c512_e4_trial02" \
  ./ML-TTL/tools/p4ad_run_four_way_capacity_matched_c512_e4_20260809.sh
```

Do not run two matrices against the same GPU, server port, or frozen MCP port
(`18765`) concurrently.

## Result summaries

A full P4aa run writes the endpoint `summary.json` after cell 9. Generate its
enriched resource, timing, token, and exposure summary with:

```bash
PYTHONPATH=ML-TTL/src:. .venv/bin/python \
  -m ml_ttl.p4aa_prospective_enriched_summary \
  --results-root runs/p4aa_prospective_v1 \
  --matrix-manifest ML-TTL/configs/runtime/p4aa_prospective_matrix.json \
  --output runs/p4aa_prospective_v1/enriched_summary.json
```

A one-shot P4ab run writes `summary.json` automatically. After all 16 cells are
run in segments, aggregate the established matrix with:

```bash
PYTHONPATH=ML-TTL/src:. .venv/bin/python \
  -m ml_ttl.p4ab_branching_pressure_summary \
  --results-root runs/p4ab_branching_pressure_established \
  --matrix-manifest ML-TTL/configs/runtime/p4ab_branching_pressure_established_matrix.json \
  --output runs/p4ab_branching_pressure_established/summary.json
```

A complete P4ae run also writes `summary.json` automatically. After segmented
runs, aggregate all 25 cells with:

```bash
PYTHONPATH=ML-TTL/src:. .venv/bin/python \
  -m ml_ttl.p4ae_five_arm_summary \
  --results-root runs/p4ae_five_arm_c512 \
  --matrix-manifest ML-TTL/configs/runtime/p4ae_five_arm_matrix.json \
  --output runs/p4ae_five_arm_c512/summary.json
```

P4ac and P4ad preserve their two raw cells and require explicit aggregation.
For the current E4 runner:

```bash
PYTHONPATH=ML-TTL/src:. .venv/bin/python \
  -m ml_ttl.p4ad_capacity_matched_summary \
  --results-root runs/p4ad_capacity_matched_c512_e4 \
  --matrix-manifest ML-TTL/configs/runtime/p4ad_capacity_matched_c512_e4.json \
  --output runs/p4ad_capacity_matched_c512_e4/summary.json
```

Use `ml_ttl.p4ac_capacity_matched_summary` with
`runs/p4ac_capacity_matched_c512_c2` and
`ML-TTL/configs/runtime/p4ac_capacity_matched_c512_c2.json` for P4ac. E1, E2,
and E3 have matching result-root and manifest names under `runs/` and
`ML-TTL/configs/runtime/`.

P4z D2 writes its summary automatically. After both D1 cells complete, run:

```bash
PYTHONPATH=ML-TTL/src:. .venv/bin/python \
  -m ml_ttl.p4z_ttft_development_summary \
  --accl-dir runs/p4z_ttft_development_d1/p4z_20260806_qwen3_8b_baseline_accl_v5_action_c768_v4__D1 \
  --continuum-dir runs/p4z_ttft_development_d1/p4z_20260806_qwen3_8b_baseline_continuum_v6_c768_v4__D1 \
  --output runs/p4z_ttft_development_d1/summary.json
```

When an output variable changes the result root, pass that same root to the
summary command.

Each complete DeepResearchBench runner writes `summary.json` automatically.
For a segmented D1/F1/D2/H1/H2/L1 execution, aggregate the completed cells with
`ml_ttl.p4ab_branching_pressure_summary`, the matching runtime manifest, and
the same result root. M1 uses
`ml_ttl.deepresearchbench_odr_dependency_lifecycle_summary` to preserve the
current/lifecycle semantic roles. Each runner performs its summary step when
the full cell interval is selected.

## Outputs and artifacts

New executions write under `runs/`, which is ignored by Git. A matrix root
contains:

```text
runs/<matrix>/
├── server_logs/
│   ├── *_server.log
│   ├── *_runner.log
│   └── *_gpu_samples.csv
├── p4z_*__<repeat>/
│   ├── manifest.json
│   ├── source_hashes.json
│   ├── result.json
│   ├── requests.jsonl
│   ├── workflows.jsonl
│   ├── actions.jsonl
│   ├── state_events.jsonl
│   ├── tool_events.jsonl
│   └── scheduler_snapshot.json
└── summary.json
```

GPU sample files and `summary.json` appear when the selected runner or summary
step enables them. A failed cell records `failure.json` in its run directory.

`ML-TTL/results/e1u/` contains compact historical evidence records. Current
runners never target that directory by default. Keep new raw output in `runs/`
and retain the runtime manifest, source commit, server and runner logs, and
summary together when moving a run between machines.

Multi-gigabyte raw traces, old server logs, virtual environments, compiled
extensions, model weights, and scheduler snapshots from earlier machines are
excluded from Git.

The historical P4ae final manifest retains the original machine paths and
source hashes because it is part of the recorded evidence. Fresh clones run
against `ML-TTL/configs/runtime/p4ae_five_arm_matrix.json`, which is generated
from the clone-local sources. Do not substitute the historical manifest as a
runtime manifest.

## Troubleshooting

### Model preflight fails

Confirm that `ACCL_MODEL_PATH` is absolute, exported in the current shell, and
contains the model, tokenizer, index, and every indexed shard. Reload `.env`
after changing it.

### Torch, CUDA, or compiled-extension check fails

The default preflight expects Torch `2.11.0+cu130` with `torch.version.cuda ==
"13.0"`. Re-run `./scripts/setup.sh` with the default constraints. If the
precompiled extension cannot support the target driver or GPU architecture, use
`ACCL_VLLM_INSTALL_MODE=source` with a CUDA 13 toolchain. Alternate CUDA stacks
need a complete custom constraints file and matching preflight expectations.

### Server health times out

Read the `*_server.log` named by the runner. Common causes include an occupied
GPU, port `8100` already in use, insufficient memory, an incomplete model
snapshot, or a compiled-extension mismatch. `ACCL_SERVER_PORT` can move the
vLLM port. The frozen MCP service uses port `18765`, which must also be free.

### GPU does not return to the fresh-server baseline

The runners require memory usage below 1024 MiB after each cell. Use
`nvidia-smi` to identify other jobs and wait for an exclusive GPU. The runners
should not share a GPU with an unrelated process.

### A run directory already exists

The absence check protects completed evidence from replacement. Continue from
the next unexecuted cell when resuming a segmented matrix, or set the matching
`P4*_OUTPUT_ROOT` variable to a fresh directory for a new repetition.

### Runtime manifests differ from source

Preflight generates manifests in a temporary directory and compares them with
`ML-TTL/configs/runtime/`. First inspect `git status` for a mixed source state.
When source changes intentionally define a new experiment state, regenerate and
review the manifest diff:

```bash
./scripts/generate_manifests.sh
git diff -- ML-TTL/configs/runtime
```

Do not regenerate a historical artifact under `ML-TTL/results/e1u/`.

## Provenance and evidence boundary

Repository layout:

```text
ACCL/
├── ML-TTL/                       workloads, runners, tests, manifests, evidence
├── offload/                      policy, scheduler integration, runtime support
├── third_party/vllm/             customized source-only vLLM snapshot
├── third_party/open_deep_research/
│                                  ODR source at frozen commit d337ae32...
├── datasets/                     benchmark inputs, including DeepResearch Bench queries
├── scripts/                      setup, validation, and manifest generation
├── pyproject.toml                CPU/ODR dependency definition
└── uv.lock                       locked CPU/ODR dependency graph
```

The vendored ODR commit is
`d337ae32ed4ff8f4c6fbe192ba3bf1b2d6610799`. Detailed vLLM source and extension
lineage is recorded in
[`third_party/vllm/ACCL_PROVENANCE.md`](third_party/vllm/ACCL_PROVENANCE.md).
Third-party licenses and origins are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

The current evidence boundary is:

- P4aa supports workload-scoped throughput and 75 s SLO-goodput gains over the
  internal Fixed control and a local, paper-derived Continuum-topology
  reproduction. Mean and P95 JCT remain inconclusive at three matched blocks.
- P4ab retains its role as a stronger-baseline boundary result. It does not show
  a repeatable endpoint gain over the adaptive Continuum reproduction, and its
  formal aware/blind runs did not expose a victim-identity contrast.
- P4ad E2 shows that frozen online criticality can change a capacity-matched
  victim tuple. E3 and reverse-order E4 had valid pressure actions with no
  alternative tuple inside the frozen matching contract. P4ad currently
  supports a bounded component claim, with no stable criticality-attributed
  endpoint claim.
- P4ae completed all 25 cells with 30 submitted workflows per arm. ACCL online
  versus the
  capacity-matched blind arm improved mean JCT by 2.77% and SLO goodput by
  21.68%, with both 95% confidence intervals crossing zero. Against the
  adaptive Continuum reproduction, ACCL mean JCT was 21.15% higher and
  throughput was 44.74% lower, with both intervals excluding zero in the
  unfavorable direction. P95 was heavily saturated at the 120 s deadline;
  computed-token telemetry was incomplete. P4ae therefore supplies a complete
  five-arm boundary result and does not establish an endpoint advantage for
  the current online policy.
- DeepResearchBench D1 verifies end-to-end pressure and victim telemetry, while
  its endpoint ordering is confounded by tool/output drift. F1 is a negative
  controller result: ranked-prefix fallback reduced one local release and
  worsened the full-run mechanism profile.
- Repaired D2 completed all eight workflows in ACCL and blind arms. ACCL reduced
  failure-inclusive mean/P95 JCT by 7.93%/9.98% relative to blind and by
  33.39%/32.97% relative to the adaptive-TTL Continuum reproduction. These are
  single-repeat development point estimates without run-to-run confidence
  intervals. D2 also records the intended cost transfer: 4.17% more total
  computed tokens than blind, 10.66% less critical-path recomputation, and
  essentially equal GPU-equivalent seconds per workflow.
- H1 completed the disjoint 24-task, four-arm prospective protocol without
  selector or controller retuning. All four cells are valid and enter the
  failure-inclusive aggregate. Relative to blind, current ACCL has 14.02%
  higher mean JCT and 35.21% lower throughput; relative to adaptive Continuum,
  mean JCT is 0.25% higher and throughput is 15.52% lower. P95 is saturated
  near the 180 s deadline, token telemetry is incomplete, and H1 has one repeat
  block, so these are point estimates with no run-to-run confidence interval.
  H1 is a formal negative boundary for the current policy at this workload
  scale, while the excluded v1 attempt remains diagnostic provenance.
- H2 reversed the treatment order to blind then aware with the same 24 tasks.
  ACCL mean JCT remained 5.32% higher, while throughput changed to 5.26% higher
  and SLO goodput tied. H1's large completion/throughput deficit therefore does
  not survive order reversal; the persistent mean-JCT direction and one repeat
  per order still provide no overall criticality-aware endpoint benefit.
- L1 restricted optional adaptive-headroom extras to off-critical,
  non-confirmed leases. It completed 15/24 workflows versus 19/24 for current
  v5, with 4.00% higher mean JCT and 20.67% lower throughput. This single-repeat
  development treatment is frozen as negative evidence.
- M1 delayed fanout lease promotion from `critical_pending` to
  `confirmed_pending` until fan-in closure. Across two AB/BA blocks it produced
  8.40% higher mean JCT, 9.32% lower throughput, and 62.83% lower SLO goodput;
  the lifecycle event was exposed, while fan-in eviction changed negligibly.
  The treatment is rejected and the two-block intervals remain descriptive.

Fixed is an internal hard-retention control. Both Continuum baselines are local,
paper-derived reproductions; the Continuum authors' implementation was not used.

Selected compact formal artifacts retain their original bytes under
`ML-TTL/results/e1u/`. Portable manifests under `ML-TTL/configs/runtime/` describe
the current repository state. Historical manifests may contain absolute paths
from the original machine as provenance fields; current setup scripts and
runners use clone-relative paths and `ACCL_*` overrides. The formal artifacts
are evidence records from their frozen source states; use the portable runtime
manifests for new executions from the current source.

Start with these research records before changing the experiment design:

- [`ACCL_RESEARCH_HANDOFF_20260731.md`](ML-TTL/docs/e1/ACCL_RESEARCH_HANDOFF_20260731.md)
- [`P4AA_BASELINE_PROVENANCE_20260807.md`](ML-TTL/docs/e1/P4AA_BASELINE_PROVENANCE_20260807.md)
- [`P4AA_P4AB_PAPER_RESULTS_20260809.md`](ML-TTL/docs/e1/P4AA_P4AB_PAPER_RESULTS_20260809.md)
- [`P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md`](ML-TTL/docs/e1/P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md)
- [`DEEPRESEARCHBENCH_ODR_CANARY_RESULTS_20260810.md`](ML-TTL/docs/e1/DEEPRESEARCHBENCH_ODR_CANARY_RESULTS_20260810.md)
- [`DEEPRESEARCHBENCH_ODR_DEPENDENCY_LIFECYCLE_M1_RESULTS_20260811.md`](ML-TTL/docs/e1/DEEPRESEARCHBENCH_ODR_DEPENDENCY_LIFECYCLE_M1_RESULTS_20260811.md)
