# FlashAgents Phase 0 Benchmarks

This directory contains baseline instrumentation for reproducing the
FlashAgents upstream-decode / downstream-prefill overlap study.

Phase 0 does not modify vLLM runtime behavior. It establishes the sequential
A -> B baseline and records the timestamps needed by later overlap
implementations.

## Sequential Baseline

```bash
.venv/bin/python benchmarks/flashagents/baseline.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 1 2 4 8 \
  --a-max-tokens 1024 \
  --b-max-tokens 128 \
  --chunk-size 256 \
  --output-dir /tmp/flashagents_phase0
```

Each concurrent unit is one independent A -> B chain. Agent B is submitted
only after its own Agent A request finishes, which is the standard sequential
handoff baseline.

Outputs:

- `runs.jsonl`: one JSON record per pair run, including per-agent timing and
  upstream chunk boundary timestamps.
- `summary.csv`: aggregate latency statistics for each concurrency value.
- `config.json`: benchmark configuration.

Primary metric:

`downstream_response_latency_ms = t_B_first_token - t_A_first_token`

This matches the FlashAgents paper's downstream response latency definition
for A -> B handoff experiments.

## Capture And Replay

Capture Agent A chunk timing and token IDs:

```bash
.venv/bin/python benchmarks/flashagents/capture_upstream.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --max-tokens 1024 \
  --chunk-size 256 \
  --output /tmp/flashagents_phase0/capture.json
```

Replay the exact upstream token IDs into Agent B:

```bash
.venv/bin/python benchmarks/flashagents/replay_upstream.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --mode baseline \
  --capture /tmp/flashagents_phase0/capture.json \
  --output /tmp/flashagents_phase0/replay.jsonl
```

Use `--mode iasip` after building the IASIP runtime path. The replay script
starts one downstream request, appends stream input chunks through
`append_stream_prefill()`, and sends the final chunk through the same request.

## Single-GPU Matrix

The matrix runner captures each upstream length/chunk-size pair once, then
replays the exact same upstream token IDs for baseline and IASIP:

```bash
.venv/bin/python benchmarks/flashagents/run_matrix.py \
  --model /home/data/25_oyzx/moqae_runtime_gpu/modelscope/Qwen/Qwen3-8B \
  --output-dir /tmp/flashagents_matrix_qwen3_8b \
  --chunk-sizes 128,256,512 \
  --concurrency 1,2,4,8 \
  --upstream-tokens 512,1024,2048 \
  --upstream-tps 20,50,100 \
  --downstream-prefix-tokens 0,1000,2000 \
  --b-max-tokens 128 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92
```

For a quick validation run:

```bash
.venv/bin/python benchmarks/flashagents/run_matrix.py \
  --model /home/data/25_oyzx/moqae_runtime_gpu/modelscope/Qwen/Qwen3-8B \
  --output-dir /tmp/flashagents_matrix_smoke \
  --chunk-sizes 4 \
  --upstream-tokens 8 \
  --upstream-tps 50 \
  --downstream-prefix-tokens 0 \
  --concurrency 2 \
  --b-max-tokens 8 \
  --max-model-len 512 \
  --gpu-memory-utilization 0.75 \
  --enforce-eager
```

The runner writes `summary.csv`, `aggregate.csv`, `comparison.md`, and
`failed_configs.csv` under `--output-dir`. Formal samples and warmups are
stored separately as `replay.jsonl` and `warmup.jsonl` in each run directory.
Each sample has a stable configuration ID containing its experiment fingerprint,
mode, and run index. `run_metadata.json` records the current invocation, while
`run_metadata_history.jsonl` preserves every resume invocation with the Git
commit, model, arguments, selected vLLM environment variables, Python version,
and host platform.

The paper's downstream response latency is reported as `transition_ms`:
`t_B_first_ms - t_A_first_ms`. With runtime tracing enabled,
`actual_overlap_ms` is the sum of stream-prefill execution windows that
intersect the captured or synthetic Agent A timeline. This is a replay overlap
measurement and does not measure live Agent A contention. `prefill_gpu_time_ms`
is the sum of
scheduler-to-completion wall-clock windows for those prefills; it is a runtime
proxy and does not represent CUDA kernel-only time.

Replay writes the configured token interval as `target_a_tpot_ms`. The
`a_tpot_ms` and A TPOT degradation report fields remain empty until a live
two-agent runner measures Agent A decode on the shared GPU.

## Paper Alignment

The paper's Section 6.1 microbenchmark runs on A100-80GB GPUs with an SGLang
implementation. It varies concurrency over `1,2,4,8` and defines downstream
response latency as the interval from Agent A's first token to Agent B's first
token. The local matrix uses the same latency definition and deterministic
baseline/IASIP replay, but Qwen3-8B on an RTX 4090 is a mechanism reproduction,
not a hardware-normalized reproduction of the paper's absolute results.

The current runtime implements the paper's IASIP-only path. The intra-turn radix
tree cache responsible for additional high-concurrency prefix deduplication is
outside the current phase. Paper Section 6.4 reports that IASIP accounts for
most of the single-concurrency gain, while the intra-turn cache becomes material
at concurrency 8. Paper Section 6.5 measures incremental-prefill overhead with
1024 input tokens and chunk sizes `128,256,384,512,1024`; the local slim matrix
uses `128,256,512` as an initial subset.

Long matrices can be resumed in the same output directory. Completion is
tracked per repeat. A complete repeat left behind before summary aggregation is
recovered without another model run, while an incomplete repeat is discarded
and rerun:

```bash
.venv/bin/python benchmarks/flashagents/run_matrix.py \
  --model /home/data/25_oyzx/moqae_runtime_gpu/modelscope/Qwen/Qwen3-8B \
  --output-dir benchmarks/flashagents/results_phase2_slim \
  --chunk-sizes 128,256,512 \
  --upstream-tokens 512 \
  --upstream-tps 50 \
  --downstream-prefix-tokens 2000 \
  --concurrency 1 \
  --warmup-repeats 5 \
  --repeats 20 \
  --b-max-tokens 128 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.75 \
  --ignore-eos \
  --randomize-order \
  --trace-runtime \
  --validate-correctness \
  --resume
```

Resume and randomized baseline/IASIP ordering are enabled by default. Each
warmup or formal repeat is an independently randomized AB/BA block inside one
engine lifecycle. Every sample uses a unique cache salt, preventing prefix-cache
reuse across modes or repeats. Capture and replay reuse requires an exact
fingerprint over model path, source revision, and semantic engine parameters.
A failed
capture, replay, validation, OOM, or subprocess exit is recorded and the next
configuration continues. Successful run directories contain `status.json`;
process output remains under `execution_plans/<fingerprint>/attempt-*.log` for
postmortem analysis.

The built-in presets are:

- `--preset slim`: chunk `128,256,512`, upstream `512`, prefix `2000`,
  concurrency `1`, TPS `50` (3 logical configurations).
- `--preset full108`: chunk `128,256,512`, upstream `512,1024,2048`, prefix
  `0,1000,2000`, concurrency `1,2,4,8`, TPS `50` (108 logical
  configurations).
- `--preset custom`: use the explicit matrix flags, including additional TPS
  values.

## Runtime Trace

Set `VLLM_FLASHAGENTS_TRACE_PATH` directly or pass `--trace-runtime` to the
matrix runner. The environment variable is the sole runtime switch and tracing
is disabled by default. Stream-prefill requests emit:

- `flashagents_chunk_enqueue` in `Scheduler.update_stream_input()` (and for the
  initial static prefix in `Scheduler.add_request()`).
- `flashagents_chunk_scheduled` after KV allocation and immediately before the
  request's computed-token count advances.
- `flashagents_chunk_completed` in `Scheduler.update_from_output()`, after the
  ModelRunner step returns and the Scheduler processes its output.
- `flashagents_prefill_step_scheduled` / `flashagents_prefill_step_completed`
  for every ModelRunner prefill step. These keep GPU-step counts accurate when
  one logical input chunk is split across scheduler steps.
- `flashagents_waiting_input_enter` / `flashagents_waiting_input_exit` around
  `WAITING_FOR_STREAM_INPUT` residency.
- `flashagents_stream_final_received` after the final update is accepted.
- `flashagents_decode_start` when final prompt scheduling transitions the same
  request and block table into decode.
- `flashagents_first_output` on the first sampled output handled by Scheduler.
- `flashagents_request_abort` and `flashagents_request_finished` before KV
  release; `flashagents_request_free` remains as a compatibility event.

Every event includes request/session/chunk identity, timestamp, chunk size and
final flag, computed-token before/after values, prompt length, GPU block count,
pending stream tokens, waiting time, and scheduler queue time. Block tables are
represented only by a count and short SHA-256 hashes. New completion events
also include a retained-prefix hash so block identity can be checked without
logging the table.

Build reports from an existing summary without running a model:

```bash
.venv/bin/python benchmarks/flashagents/report_results.py \
  --summary /tmp/flashagents_matrix/summary.csv \
  --output-dir /tmp/flashagents_matrix
```

Analyze an existing replay/trace pair with
`benchmarks/flashagents/analyze_trace.py`. The checked-in
`phase2_first_group_timeline.md` is the CPU-only analysis of the completed
chunk-128/upstream-512/prefix-0/concurrency-1/TPS-50 group.
