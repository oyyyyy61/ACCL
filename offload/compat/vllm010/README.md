# vLLM 0.10.2 与 Continuum TTL 复现

本目录提供独立的官方 vLLM 0.10.2 环境，以及按照 Continuum
（arXiv:2511.02230v6）实现的 scheduler 级 TTL 复现。该路径不修改
`Agentrix/vllm` 源码，不使用 ForkAttention，也不覆盖 attention backend。

## 两条实验路径

`run_baseline_smoke.sh` 使用 stock vLLM 0.10.2，只运行：

- `baseline_vllm`；
- `shared_prefix_only`。

旧的 `ttl_only_policy` 仅产生应用侧 metadata，v0.10 引擎会丢弃该信息，无法产生 pin、
eviction 或调度优先级。该 phase 已从 v0.10 DAG benchmark 过滤列表删除。

`run_continuum_reproduction.sh` 使用
`offload.integrations.vllm010_continuum.ContinuumScheduler`，运行四个论文消融阶段：

| Phase | 调度与 KV 行为 |
|---|---|
| `vanilla_vllm` | stock request-level FCFS 与 prefix cache |
| `program_fcfs` | 按 program 到达顺序调度，不 pin KV |
| `static_ttl` | program FCFS + 成本模型计算的固定 TTL；支持手工 fixed 消融 |
| `adaptive_ttl` | program FCFS + Continuum 成本模型选择 TTL |

## 已复现机制

- 每个请求携带稳定的 `program_id`、program 到达顺序、轮次和工具名。
- 非末轮完成后，TTL 大于 0 时保留请求及其 KV block，跳过常规 free。
- TTL 内到达的续轮获得高于普通请求的调度优先级，同级保持 program FCFS。
- 续轮完成 prefix-cache lookup 并进入运行态后释放旧 pin。
- TTL 到期且续轮尚未排队时释放 pin；已排队的续轮不会被提前释放。
- 无请求可分配且仍有 pin 时，按剩余预期收益/block 从低到高释放，防止死锁。
- 自适应策略枚举经验工具时延候选，最大化
  `P(tool <= TTL) * (queue_wait * memoryfulness + prefill_reload) - TTL`。
- 工具/全局历史切换阈值默认为论文的 `K=100`，固定轮数 workload 的
  memoryfulness 为 1。
- 首个engine使用256到max-context的无竞争prefill测量拟合quadratic成本曲线。
- 每个engine在正式计时前执行相同的prefill profile序列并清空prefix cache，消除phase顺序导致
  的warmup差异；成本曲线只使用首个engine的拟合，后续profile仅用于等量warmup和审计。
- adaptive phase 默认从未参与测量的 Agentrix records 生成 200-program calibration history。
- 每次复现先运行独立 program-FCFS calibration replay，采集实际 queue wait；该 replay
  只使用 measured split 之外的 Agentrix records，位于所有 measured phase 之前且不计入
  正式 phase 指标。诊断矩阵按 seed 奇偶交替 measured phase 顺序，平衡邻接预热影响。
- 同一 calibration replay 测量无pin时的自然prefix留存；自然驱逐概率低于默认50%门槛时，
  Adaptive phase旁路TTL控制器，避免决策开销扰动请求交错，也避免与vLLM原生prefix cache
  重复占用KV。
- history 支持 JSON 导入、滑动窗口截断和运行后原子写回。
- cold-start exponential 策略包含连续解析最优 TTL，不受离散候选网格限制。
- scheduler 支持可配置 KV block headroom，并按剩余预期收益/block 执行 pin admission 和
  压力释放；默认 headroom 为 0，强制释放仍使用效用密度排序。
- scheduler 直接报告前序 KV 的 `reused/expired/forced/replaced/unprotected` 状态，排队历史
  不再依赖 `cached_tokens == 0` 推断。
- `continuum_diagnostics_v1` 记录 pin residency/block-ms、按释放原因归因的后续重算tokens，
  以及首次排队和抢占停顿；这些字段用于解释端到端收益损失。

## 创建环境

```bash
cd ACCL
bash offload/compat/vllm010/setup_env.sh
```

目标环境默认为 `<clone>/.deps/vllm010`。依赖默认从清华 PyPI 镜像下载，可通过
`VLLM010_INDEX_URL` 覆盖。独立 `PYTHONPATH` 只暴露 `offload` 包，
确保模型检查和 EngineCore 子进程加载官方 0.10.2 wheel。

## 运行 Continuum 复现

默认模型和数据路径已经写入脚本：

```bash
bash offload/compat/vllm010/run_continuum_reproduction.sh
```

也可显式传入 `MODEL DATA_DIR OUTPUT_JSON`：

```bash
bash offload/compat/vllm010/run_continuum_reproduction.sh \
  "$ACCL_MODEL_PATH" \
  datasets \
  runs/offload/continuum_vllm010_qwen3_8b_agentrix.json
```

默认 workload schema 为 AgencyBench。使用 Agentrix 中的 SWE-Bench Verified
任务记录时，显式选择 `swebench` 并传入对应 JSONL：

```bash
CONTINUUM_DATASET_KIND=swebench \
  bash offload/compat/vllm010/run_continuum_reproduction.sh \
    "$ACCL_MODEL_PATH" \
    datasets/swebench_verified.jsonl \
    runs/offload/continuum_swebench.json
```

该模式使用 SWE-Bench 的 `repo`、`instance_id`、`base_commit`、
`problem_statement`、`FAIL_TO_PASS` 和 `PASS_TO_PASS` 构造任务上下文。当前 Agentrix
文件没有 mini-swe-agent 的逐轮执行时间戳，因此多轮软件修复阶段和工具时延仍为确定性 seed
控制的 replay。结果表示 SWE-Bench 任务文本上的 TTL 机制实验，不能替代论文采集的真实 agent
执行 trace。

论文条件对应的主要环境变量：

| 变量 | 默认值 | 含义 |
|---|---:|---|
| `CONTINUUM_PROGRAM_COUNT` | 24 | Poisson 到达的 measured program 数 |
| `CONTINUUM_TURNS` | 10 | 每个 program 固定轮数 |
| `CONTINUUM_ARRIVAL_RATE_JPS` | 2.0 | program 到达率 |
| `CONTINUUM_TOOL_MEAN_MS` | 100 | 工具 gap 均值 |
| `CONTINUUM_TOOL_CV` | 0.8 | lognormal 工具时延变异系数 |
| `CONTINUUM_BASE_PROMPT_TOKENS` | 1024 | 基础上下文长度 |
| `CONTINUUM_MAX_MODEL_LEN` | 2048 | 最大上下文长度 |
| `CONTINUUM_OUTPUT_TOKENS` | 16 | 每轮生成 token 数 |
| `CONTINUUM_GPU_BLOCKS` | 512 | KV 容量压力 |
| `CONTINUUM_STATIC_TTL_MODE` | `cost_model` | 自动 Tdefault；`fixed` 启用手工值 |
| `CONTINUUM_STATIC_TTL_MS` | 150 | fixed 模式的 static TTL |
| `CONTINUUM_HISTORY_THRESHOLD` | 100 | 工具/全局经验 CDF 阈值 K |
| `CONTINUUM_HISTORY_WINDOW` | 2048 | 工具和排队历史滑动窗口 |
| `CONTINUUM_WARMUP_PROGRAM_COUNT` | 200 | 不计入测量的 calibration programs |
| `CONTINUUM_QUEUE_WAIT_CALIBRATION_PROGRAM_COUNT` | 24 | 独立 FCFS queue-wait calibration programs |
| `CONTINUUM_QUEUE_WAIT_CALIBRATION_SEED` | 200000 | queue-wait calibration seed |
| `CONTINUUM_PIN_HEADROOM_FRACTION` | 0.0 | pin admission 预留 KV block 比例 |
| `CONTINUUM_MIN_NATURAL_PREFIX_EVICTION_PROBABILITY` | 0.5 | 低于该自然驱逐概率时关闭Adaptive pin |
| `CONTINUUM_PREFILL_PROFILE_FIT` | `quadratic` | context-size prefill 拟合方式 |
| `CONTINUUM_PREFILL_PROFILE_WARMUP_RUNS` | 1 | 每个 context size 的预热次数 |
| `CONTINUUM_PREFILL_PROFILE_REPEATS` | 3 | 每个 context size 的计时重复次数 |

复用已有历史：

```bash
CONTINUUM_HISTORY_INPUT=/path/to/tool_history.json \
CONTINUUM_HISTORY_OUTPUT=/path/to/updated_history.json \
CONTINUUM_WARMUP_PROGRAM_COUNT=0 \
  bash offload/compat/vllm010/run_continuum_reproduction.sh
```

运行 JPS × KV blocks × seed 筛选矩阵：

```bash
CONTINUUM_MATRIX_JPS=2,5,10 \
CONTINUUM_MATRIX_GPU_BLOCKS=256,512 \
CONTINUUM_MATRIX_SEEDS=0,1,2 \
  bash offload/compat/vllm010/run_continuum_matrix.sh
```

矩阵 v3 默认输出到 `offload/experiments/results/continuum_matrix_v3/`。

运行固定 Static TTL sweep：

```bash
CONTINUUM_STATIC_SWEEP_MS=0,25,50,75,100,150,200,300 \
CONTINUUM_STATIC_SWEEP_SEEDS=0,1,2 \
  bash offload/compat/vllm010/run_continuum_static_sweep.sh
```

运行历史轻载与高压力配对诊断矩阵：

```bash
CONTINUUM_DIAGNOSTIC_PROFILES=historical,pressure \
CONTINUUM_DIAGNOSTIC_SEEDS=0,1,2,3 \
  bash offload/compat/vllm010/run_continuum_diagnostic_matrix.sh
```

该脚本对偶数seed执行`program_fcfs,adaptive_ttl`，对奇数seed反转顺序，抵消GPU热状态和
时间漂移。`historical`复现早期12 programs/10 JPS/512-token/30 ms条件；`pressure`使用
24 programs/5 JPS/1024-token/100 ms条件。默认结果目录为
`offload/experiments/results/continuum_calibration_first_v3/`。当前 4-seed 结果为：历史轻载
steps/min `0.9985x`，高压 `1.1518x`；完整统计见
`experiments/results/CONTINUUM_V3_DIAGNOSTIC_OPTIMIZATION_20260718.md`。

先检查矩阵命令数量可设置 `CONTINUUM_MATRIX_DRY_RUN=1`。
矩阵默认启用 `CONTINUUM_MATRIX_RESUME=1`，会验证并跳过已有的完整 v3 JSON；每组终端输出
保存到同名 `.log`。设置 `CONTINUUM_MATRIX_RESUME=0` 可以强制重跑。

vLLM 0.10.2 的 priority scheduler 在 KV 压力触发 preemption 时，可能把已经抢占的请求
残留在当轮 `num_scheduled_tokens` 中，使 worker 恢复请求时重复追加 block table。
`ContinuumScheduler` 在 EngineCore 边界修正该 bookkeeping，并记录
`preemption_output_repairs` 计数。

Agentrix 提供任务内容，没有工具执行时延 trace。复现器从 subtask 文本推导工具名，按固定
seed 生成 lognormal 时延并执行真实 `asyncio.sleep`；所有 phase 使用完全相同的到达、
prompt、工具名和 gap。需要复现论文图中的绝对值时，需替换为论文 workload trace、模型、
GPU 和 JPS sweep。

## 2026-07-18 Qwen3-8B v1 机制验证

单张 RTX 4090、完整 Qwen3-8B 权重、vLLM 0.10.2、Agentrix 数据。配置为 12 programs、
10 turns、10 JPS、工具均值 30 ms/CV 0.8、512-token 基础上下文、256 GPU blocks、
static TTL 50 ms。每个 phase 执行 120 请求和相同的 94,771 prompt tokens。无竞争
prefill profile 中位数为 0.1010 ms/token。

| Phase | mean job ms | P95 job ms | cache hit | steps/min | 相对 vanilla |
|---|---:|---:|---:|---:|---:|
| `vanilla_vllm` | 6626.81 | 7481.59 | 0.1265 | 852.56 | 1.00x |
| `program_fcfs` | 5036.33 | 5598.51 | 0.3611 | 1080.18 | 1.32x |
| `static_ttl` | 1774.31 | 2183.18 | 0.7550 | 2108.66 | 3.73x |
| `adaptive_ttl` | 2243.67 | 2703.16 | 0.7025 | 1894.94 | 2.95x |

adaptive TTL 产生 108 次 pin、32 次 TTL 内复用、71 次到期释放和 5 次强制释放。static
TTL 在该单次、短历史运行中更好，原因是总计 108 个可学习 gap 与 K=100 接近，自适应策略
大部分时间仍使用冷启动分布。这项结果支持 scheduler 机制有效，尚不足以证明 adaptive
策略在稳态优于 static；需要增加 program 数、预热历史并运行多 seed/JPS sweep。

该结果对应调整前的 v1 runner：无 history warmup、prefill 使用三个点的中位 ms/token、
Static TTL 手工设置为 50 ms。当前 v3 默认配置已经修正这些条件，后续结果应使用新的
`continuum_ttl_reproduction_v3` schema 单独报告。v2 矩阵没有独立 queue-wait replay 和
压力感知 pin admission，仅作为调整前基线保留。

历史汇总结果位于：

- `offload/experiments/results/continuum_vllm010_qwen3_8b_agentrix_moderate.json`。

该次运行的原始 trace 已按实验产物清理规则删除；JSON 汇总保留用于追溯 v1 结论。

vLLM 会打印 `Got kv_transfer_params, but no KVConnector found`。0.10.2 只有这一请求级字典
可穿过前端/EngineCore 边界，Continuum 用它承载 scheduler metadata；本实验未启用 CPU
KV connector，告警不影响 GPU KV pin/unpin。
