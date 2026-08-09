# Agent/DAG KV Cache Offload

更新时间：2026-07-23

`offload` 是面向多 Agent 和 DAG 工作流的 KV cache 分层管理研究原型。系统尝试识别
可跨节点复用的 prompt/KV block，根据当前请求依赖、DAG 后续使用、TTL、GPU 压力和
恢复成本，在 GPU、CPU 与可选 SSD 层之间执行保留、迁移、预取和回收。

当前项目具备可运行的 benchmark 闭环和经过单元测试的 runtime 正确性组件，尚未形成
可直接部署的统一 KV cache 调度器。阅读代码时应区分“正在运行的实验链路”和“等待统一
编排的组件链路”。

## 1. 系统当前在做什么

### 1.1 可运行的实验链路

当前最完整的端到端路径位于 `benchmarks/`：

```text
Agentrix / AgencyBench record
  -> workload 与 LangGraph DAG 构造
  -> L0/L1/L2 prompt 分段和 token/block 映射
  -> vLLM generate
  -> native KV connector 或 Python sidecar
  -> CPU/SSD admission、store/load/prefetch
  -> trace、指标、guardrail 和结果 JSON
```

四条正式入口：

- `offload.benchmarks.dag_policy_kv_offload_benchmark`：DAG policy、CPU/SSD tier、
  并发压力和 baseline 对比。
- `offload.benchmarks.langgraph_dag_benchmark`：真实 LangGraph 节点执行、工具 gap、
  scheduler-owned prefetch、并发 workflow 和输出一致性审计。
- `offload.benchmarks.continuum_ttl_benchmark`：在 vLLM 0.10.2 与 current profile 上运行
  Continuum 的 program FCFS、static TTL、adaptive TTL、GPU retention 和压力释放。
- `offload.benchmarks.tokencake_benchmark`：在当前定制 vLLM 上复现 Tokencake 的
  Time Scheduler、Space Scheduler、预测上传、CPU buffer 和四组消融。

两个入口文件都只有启动代码，具体实现分别位于 `benchmarks/dag_policy/` 和
`benchmarks/langgraph/`。

### 1.2 正确性组件链路

`core/` 与 `runtime/` 实现了一条更严格的 block 生命周期模型：

```text
DAG event / request metadata
  -> SegmentBinding
  -> TTLLease + DAG next-use
  -> BlockPolicyResolver
  -> BlockPolicy
  -> PolicyEngine
  -> ActionIntent
  -> CopyScheduler / V34RuntimeAdapter
  -> TransferTask / Residency update
  -> ExecutionBlockTable atomic commit
  -> GPUReadyGate
  -> Metrics + ReplayLog
```

这些模块覆盖 block 身份、版本、幂等、stale completion、checksum、allocation generation、
ready gate 和 reclaim 等约束。当前多数模块通过单元或组件集成测试连接，缺少一个从 DAG
事件持续驱动到 GPU-ready 的统一生产编排器。

### 1.3 兼容路径

项目还保留一条早期应用集成路径：

```text
schema -> observer/annotator/estimators -> placement
  -> lifecycle/runtime_integration -> AgentKVOffloadManager
```

benchmark 的 sidecar 和 metadata 构造仍使用其中部分对象，因此这些模块仍有实际依赖。
根包 `offload/__init__.py` 只为这条兼容路径提供便捷导出；新代码应从具体模块直接导入。

## 2. 数据与决策模型

### 2.1 Prompt 层级

| 层级 | 含义 | 典型处理 |
|---|---|---|
| L0 | workflow 全局共享前缀 | 高复用，优先保护 |
| L1 | Agent、角色或分支共享前缀 | 根据 fanout、压力和恢复成本决定保留或迁移 |
| L2 / L2_RESUME | 节点局部上下文和恢复上下文 | 按 next-use、TTL 和请求依赖处理 |

### 2.2 三类 block 身份

```text
ExecutionBlockRef  本次 sequence 使用的 logical block
CacheBlockKey      可跨请求复用的内容身份
ReplicaHandle      GPU/CPU physical block 与 allocation generation
```

语义 segment 可以映射到多个 cache block；同一 cache block 也可能由多个 binding 引用。
策略、数据内容、物理分配分别维护版本，避免异步 copy 完成后提交过期状态。

### 2.3 核心正确性约束

- 当前请求需要的 block 在执行前必须通过 GPU-ready gate。
- D2H 完成前保留 GPU source；H2D 完成后再原子更新 execution mapping。
- completion 必须校验 policy version、content version 和 allocation generation。
- 重复 intent、ACK 和 completion 必须幂等。
- KV payload 按完整 layer K/V bundle 迁移，并可通过 checksum 审计。
- final reclaim 只能处理无 owner、无 lease、无 in-flight copy 的 block。

## 3. 目录结构

```text
offload/
  core/            领域对象、binding、lease、policy 和 intent 协议
  runtime/         residency、copy、ready gate、reclaim 和执行副作用
  integrations/    Agentrix、tokenizer、vLLM 和 metadata 边界转换
  benchmarks/      benchmark CLI、workload、baseline、调度和指标
    dag_policy/     DAG-policy benchmark 实现
    langgraph/      LangGraph benchmark 实现
    tokencake/      Tokencake 双阶段 Agent 调度与六组消融
  compat/vllm010/  vLLM 0.10.2 独立环境、baseline 与 Continuum 复现脚本
  compat/current/  current vLLM Continuum 成本 TTL 复现脚本
  compat/tokencake/ Tokencake 单次复现、多 seed 矩阵和能力边界
  tests/           单元、协议、状态机和集成回归
  experiments/
    results/       报告及报告直接引用的结果 JSON
  __init__.py       早期应用集成路径的兼容导出
```

主要模块边界：

| 目录 | 关键模块 | 职责 |
|---|---|---|
| `core/` | `identity.py`、`segment_binding.py`、`ttl_lease.py` | block 身份、绑定和租约 |
| `core/` | `continuum_ttl.py` | Continuum 成本模型、经验 CDF 和请求 metadata |
| `core/` | `block_policy.py`、`policy_engine_v34.py`、`action_intent.py` | 策略解析和动作协议 |
| `runtime/` | `residency_table.py`、`transfer_task.py`、`copy_scheduler.py` | 副本状态和迁移调度 |
| `runtime/` | `execution_table.py`、`ready_gate.py` | execution mapping 和请求门控 |
| `runtime/` | `v34_runtime_adapter.py`、`runtime_events.py` | intent 执行、完成事件和异常处理 |
| `integrations/` | `annotator.py`、`token_mapping.py` | prompt 语义到 token/block |
| `integrations/` | `adapters.py`、`vllm_compat.py` | 数据 schema 与 vLLM 环境边界 |
| `integrations/` | `vllm010_continuum.py` | vLLM 0.10.2 TTL-aware scheduler |
| `integrations/` | `vllm_current_continuum.py` | current vLLM 成本 TTL metadata 与 scheduler adapter |
| `benchmarks/` | `dag_policy/`、`langgraph/`、`continuum_ttl/` | 实验执行和结果审计 |

更细的 benchmark 模块说明见 [benchmarks/README.md](./benchmarks/README.md)。

## 4. 当前完成度

| 能力 | 状态 | 说明 |
|---|---|---|
| Agentrix/LangGraph workload | 可运行 | 支持 DAG、分支、工具 gap 和并发 workflow |
| L0/L1/L2 token/block 映射 | 已实现 | benchmark 和应用集成路径使用 |
| native vLLM store/load/prefetch 观测 | 可运行 | 输出 trace、命中和迁移指标 |
| CPU capacity 与实验性 SSD tier | 可运行 | 主要用于 benchmark，不代表生产存储层 |
| binding/lease/policy/intent 协议 | 已实现并测试 | 组件级正确性路径 |
| copy/residency/stale/ready/reclaim | 已实现并测试 | 静态 runtime 与适配器测试覆盖 |
| 统一 runtime orchestration | 未完成 | 组件尚未由单一长期运行对象串联 |
| 两代 schema 收敛 | 未完成 | `core/schema.py` 与 component model 仍并存 |
| vLLM 0.10.2 Continuum TTL pinning | 可运行 | pin、显式驱逐观测、TTL 优先级与死锁恢复已实测 |
| current vLLM Continuum TTL | 机制通过、性能待收口 | 成本倍率能单调改变 TTL；完整矩阵的 2.61% 表观收益低于重复控制漂移 |
| Continuum 稳态成本输入 | 可运行 | calibration history、JSON 持久化与 context-prefill 曲线 |
| 条件性性能结论 | 已验证 | 高压 4-seed TTL 吞吐 1.152x；范围受报告配置约束 |
| Tokencake 预取与空间调度 | 条件性 GPU 收口 | 36-run 矩阵中 Time 总体 1.0246x；1000 ms 工具为 1.0885x，短工具中性或负收益；Space 已冻结为负消融 |

项目定位因此是“实验系统 + 正确性组件库”。benchmark 结果只能支持报告中写明的配置、
样本和 claim boundary。

## 5. 运行方式

项目支持两个隔离的运行 profile：

| Profile | vLLM 来源 | 可用能力 |
|---|---|---|
| `current` | `third_party/vllm` | native CPU/SSD offload、scheduler prefetch 和完整 benchmark phase |
| `v0.10` | 官方 vLLM 0.10.2 wheel | stock baseline/shared-prefix；独立 Continuum scheduler 复现 |

官方 0.10.2 尚未提供 `kv_offloading_size`、`OffloadingConnector`、tiering spec 和
`LLM.prefetch_kv_cache`。0.10 profile 会过滤依赖这些 API 的 phase，并拒绝 native
offload/SSD 参数，避免生成含义错误的性能结果。两个 profile 都使用 vLLM 默认 attention
实现，项目不再提供 ForkAttention 或 attention backend 覆盖参数。
旧 DAG benchmark 的 v0.10 profile 仅保留 stock baseline/shared-prefix。Continuum TTL 使用
独立 benchmark 和 scheduler class，直接管理 GPU KV pin/unpin，不依赖 CPU connector。

进入项目目录：

```bash
cd ACCL
export ACCL_MODEL_PATH=/absolute/path/to/Qwen3-8B
```

查看 DAG-policy 参数：

```bash
third_party/vllm/.venv/bin/python \
  -m offload.benchmarks.dag_policy_kv_offload_benchmark --help
```

查看 LangGraph 参数：

```bash
third_party/vllm/.venv/bin/python \
  -m offload.benchmarks.langgraph_dag_benchmark --help
```

运行 Tokencake 六组消融：

```bash
bash offload/compat/tokencake/run_reproduction.sh
```

运行 BF16 数值正确性诊断时，在 benchmark 命令中增加：

```bash
--audit-logprobs 2 --output-margin-tolerance 0.125 --strict-guardrails
```

该模式保留 exact digest，同时要求节点集合和每个 turn 的 token 数完全一致。只有首次分歧
token 的任一 top-2 logprob margin 不超过显式容差时，才记为数值等价。默认复现脚本和
多 seed 矩阵启用该模式，确保每个纳入汇总的结果都通过同一正确性门禁。

运行 Tokencake 多 seed 矩阵：

```bash
bash offload/compat/tokencake/run_matrix.sh
```

机制覆盖和硬件边界见 [compat/tokencake/README.md](./compat/tokencake/README.md)。

在 current vLLM 上运行四相位 Continuum 对照（CPU connector 关闭）：

```bash
bash offload/compat/current/run_continuum_reproduction.sh
```

current adapter 的机制验证和单 seed 结果见
[移植报告](./experiments/results/CONTINUUM_CURRENT_TTL_PORT_20260723.md)。
原生 CPU offload 的隔离门槛见
[offload 隔离报告](./experiments/results/CONTINUUM_NATIVE_OFFLOAD_ISOLATION_20260723.md)。

创建并运行 vLLM 0.10.2 对照环境：

```bash
bash offload/compat/vllm010/setup_env.sh
bash offload/compat/vllm010/run_baseline_smoke.sh
bash offload/compat/vllm010/run_continuum_reproduction.sh
```

运行多 JPS、KV 容量和 seed 筛选矩阵：

```bash
bash offload/compat/vllm010/run_continuum_matrix.sh
```

详细能力边界和固定命令见 [compat/vllm010/README.md](./compat/vllm010/README.md)。

正式 benchmark 必须显式传入 model、dataset 和 output，并记录 sample、repeat、压力参数、
prefix-caching 配置及 baseline 集合。SSD 临时 payload 默认写入
`offload/experiments/results/ssd_tier_io/`，该目录不纳入版本控制。

## 6. 测试与验收

CPU 回归：

```bash
.venv/bin/python -m pytest -q offload/tests
```

当前基线：

```text
224 passed, 17 warnings
```

warning 来自当前环境的 NVML 探测失败与 TorchScript API 弃用提示。

修改 runtime 正确性路径时，至少验证：

- required block 决策与 GPU-ready gate；
- D2H/H2D 正常、失败、cancel 和 stale completion；
- intent/ACK/completion 幂等；
- checksum 与 allocation generation；
- duplicate cleanup、workflow done 和 final reclaim；
- replay log 与关键错误计数。

测试分组和删除判据见 [tests/README.md](./tests/README.md)。

## 7. 实验结果管理

源码目录只保留阶段报告及报告直接引用的汇总 JSON。以下产物可重新生成，不应长期放在
仓库中：

- native、overlap 和 LangGraph 原始 trace；
- benchmark 日志和 GPU monitor 日志；
- SSD KV `.bin` payload；
- smoke、dummy、dry-run、失败运行和中间修复版本；
- `__pycache__` 与 `*.pyc`。

结果索引见 [experiments/results/README.md](./experiments/results/README.md)，实验产物规则见
[experiments/README.md](./experiments/README.md)。历史报告用于记录当时的实验结论，当前
代码入口、参数和目录结构以本文档为准。

## 8. 后续任务

当前已经完成 vLLM 0.10.2 scheduler 级 TTL pin/expiry，以及 current vLLM GPU-only
TTL adapter、显式 KV 复用/驱逐判定、
calibration history 持久化、独立 queue-wait replay、context-size prefill 成本曲线、
连续 cold-start TTL、自然prefix留存准入、压力感知 pin admission，以及 pin block-ms/释放后
重算/抢占停顿诊断。

4-seed calibration-first 诊断表明：历史轻载 steps/min 为 `0.9985x`，高压负载为
`1.1518x`；高压下仍有 55.3% pinned block-ms 未形成复用，forced release 后平均估算
重算 41,921 tokens。完整配置和边界见
[诊断优化报告](./experiments/results/CONTINUUM_V3_DIAGNOSTIC_OPTIMIZATION_20260718.md)。

current 成本 TTL 已接入 native CPU connector。单 seed 隔离中，connector-only 相对 GPU-only
program FCFS 的 mean JCT 为 `1.4539x`，computed tokens 减少 60.3%；使用 prefill 成本时，
Adaptive TTL 将固定 TTL 的 pinned block-ms 减少 84.2%，且没有增加 cache hit。随后加入同运行
connector-only 恢复成本反馈：实测为 `0.746 ms/block`，Adaptive 对 24 个 continuation 全部选择
`tau*=0`，命中、重算和传输计数与 connector-only 完全一致。完整边界见
[原生 offload 隔离报告](./experiments/results/CONTINUUM_NATIVE_OFFLOAD_ISOLATION_20260723.md)。

随后完成 36-run Tokencake headroom 矩阵、36-run Continuum 成本敏感性矩阵和 3-run 高压边界实验。
Tokencake Time 的总体加速为 `1.0246x`，收益集中在 1000 ms 工具区间；Continuum Adaptive TTL
相对 connector-only 为 `1.0261x`，95% CI 跨过 1，高压边界为 `0.9965x`。同配置重复控制的
相对极差平均为 17.83%，且三种 offload 相位在 36/36 次运行中具有完全相同的 cache hit 和
computed tokens，因此 Adaptive TTL 的性能门槛仍未通过。完整数据和充分性审计见
[完整实验报告](./experiments/results/reproduction_headroom_full_20260723/REPORT.md)。

后续工程任务按以下顺序推进：

1. 增加 arrival、prefetch submit、GPU-ready 与 first-token 时间戳，分离总 transfer span、
   overlap 和 exposed resume cost。
2. 将实验相位改为随机化或 ABBA 顺序，并保留不受成本倍率影响的重复控制，消除固定顺序漂移。
3. 将 Tokencake 预取截止时刻从阻塞 benchmark 轮询中解耦，验证精确时长控制的 deadline hit、
   fallback 和 exposed prefetch 开销。
4. 用 exposed resume cost 更新 Continuum 成本输入，并增加能触发 expiry、pressure release 的
   工具时延与容量组合。
5. 修复后直接运行 JPS x KV blocks x cost multiplier x 5-seed 完整矩阵；性能、native load、
   exposed resume 三个方向一致后，再开放 TTL 与 Tokencake 联合策略。
6. 采集真实工具调用 trace，覆盖工具类别、wall time、并发、turn 间隔、共享前缀、arrival 和
   失败重试；依据覆盖缺口决定是否构建项目数据集。
7. 实现动态 capacity shadow price 和基于实际 reuse/expired/forced 结果的在线 pin admission。
8. 增加 request arrival 到 GPU-ready 的端到端测试，并定义统一 orchestrator 串联 DAG event、
   binding、resolver、policy、copy、commit 和 ready gate。
9. 收敛两代 schema，统一 benchmark phase、指标 schema、baseline 配置和 guardrail。

## 9. 维护规则

- 纯决策进入 `core/`，副作用进入 `runtime/`，外部边界进入 `integrations/`。
- 实验专用逻辑进入 `benchmarks/dag_policy/` 或 `benchmarks/langgraph/`。
- CLI 文件只调用对应 `runner.main()`，不承载实现或转发内部符号。
- 新代码从定义模块直接导入；根包兼容导出不再扩张。
- 删除模块前确认无代码引用、无入口依赖，并有替代测试覆盖相同失败路径。
- 新结果必须附报告，写清有效运行、排除项、固定配置、统计口径和 claim boundary。
