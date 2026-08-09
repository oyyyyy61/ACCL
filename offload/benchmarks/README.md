# Benchmark 目录边界

该目录保留可复现实验所需的 CLI、workload 适配、baseline、实验专用调度和指标汇总。
可复用的领域规则位于 `offload/core/`，运行时副作用位于 `offload/runtime/`，外部系统适配
位于 `offload/integrations/`。

## 入口

- `dag_policy_kv_offload_benchmark.py`：DAG-policy benchmark CLI，仅调用
  `dag_policy.runner.main()`。
- `langgraph_dag_benchmark.py`：真实 LangGraph DAG benchmark CLI，仅调用
  `langgraph.runner.main()`。
- `continuum_ttl_benchmark.py`：Continuum 论文条件复现 CLI，仅调用
  `continuum_ttl.runner.main()`。
- `tokencake_benchmark.py`：Tokencake 论文完整机制复现 CLI，仅调用
  `tokencake.runner.main()`。

两个入口共享 `--vllm-api-profile` 和 `--vllm-source`。`v0.10` profile 只保留官方
0.10.2 已支持的 baseline phase；native offload 和 scheduler prefetch 参数会被拒绝。

## DAG-policy 实现

| 模块 | 职责 |
|---|---|
| `config.py` | CLI 参数、phase 常量和运行配置 |
| `models.py` | benchmark 数据模型 |
| `workloads.py` | Agentrix 数据加载与 workflow 构造 |
| `phase_runner.py` | 单 workflow phase 执行 |
| `concurrent.py` | 并发 workload 执行与审计 |
| `admission.py` / `prefetch.py` | admission、预算和预取决策 |
| `ssd_tier.py` / `sidecar.py` | 实验性 SSD tier 和 sidecar |
| `application_metadata.py` / `request_utils.py` | 请求 metadata 与 KV 参数 |
| `native_trace.py` | native vLLM trace 读写和汇总 |
| `guardrails.py` / `summaries.py` | 正确性 guardrail、指标和结果聚合 |
| `runtime_utils.py` / `runner.py` | vLLM 生命周期与顶层编排 |

## LangGraph 实现

| 模块 | 职责 |
|---|---|
| `config.py` / `models.py` | CLI 参数、运行模式和状态模型 |
| `alignment.py` | 原始 prompt 与 DAG 输出对齐评测 |
| `concurrent.py` | 多 workflow 交错执行和瓶颈分析 |
| `graph_runtime.py` / `state.py` | 图构造、节点请求、状态和预取审计 |
| `tools.py` | retrieval、postprocess、command 等工具 gap |
| `tracing.py` / `guardrails.py` | trace 汇总和正确性 guardrail |
| `runner.py` | case、phase 和顶层 CLI 编排 |

内部模块应从所属文件直接导入，禁止通过 CLI 入口间接导入实现符号。通用决策或 runtime
副作用应下沉到 `core/`、`runtime/` 或 `integrations/`。

## Continuum TTL 实现

| 模块 | 职责 |
|---|---|
| `continuum_ttl/config.py` | vanilla/program-FCFS/static/adaptive phase 与压力参数 |
| `continuum_ttl/workloads.py` | measured/calibration split、Poisson 到达、工具 gap 和独立 queue replay trace |
| `continuum_ttl/runner.py` | prefill 曲线、工具/queue history 生命周期、多轮执行和 v3 结果 JSON |
| `core/continuum_ttl.py` | 论文效用公式、可持久化经验 CDF 和 prefill cost model |
| `integrations/vllm010_continuum.py` | pin/unpin、效用密度 admission、前序 KV outcome、优先级和 deadlock recovery |

该入口只能在 `compat/vllm010` 的隔离环境中运行。具体命令、能力边界和实测结果见
[`compat/vllm010/README.md`](../compat/vllm010/README.md)。

## Tokencake 实现

| 模块 | 职责 |
|---|---|
| `tokencake/config.py` | 四组消融、workload、传输模型和空间预留参数 |
| `tokencake/runner.py` | Agentrix 并发 DAG、LLM1/tool/LLM2 生命周期、trace 与 guardrail |
| `core/tokencake.py` | Time/Space Scheduler 纯策略、时长预测与混合优先级 |
| `runtime/tokencake.py` | call_start/finish 状态机、渐进预留、回退预取和 CPU buffer |
| `integrations/tokencake_vllm.py` | scheduler-owned 原生 CPU-to-GPU prefix load |

该入口使用当前定制 vLLM，执行 baseline、Time-only、Space-only 和 full 四个阶段。完整命令
与论文配置边界见 [`compat/tokencake/README.md`](../compat/tokencake/README.md)。
