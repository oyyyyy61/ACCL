# Tokencake 完整复现路径

该目录复现 Tokencake（arXiv:2510.18586v2）的 KV cache 预取与空间调度机制，运行时使用
当前定制 vLLM 的原生 `OffloadingConnector`。默认模型为本地 Qwen3-8B，workload 来自
Agentrix benchmark 数据。

## 已覆盖机制

- Time Scheduler：function duration hint + EWMA、排队请求 best-fit、D2H/H2D 开销判断；
- 预测上传：按预计函数结束时间渐进预留 GPU block，并发起 scheduler-owned H2D；
- 提前结束回退：函数早于预测完成时立即补发 H2D；
- CPU block buffer：固定容量 free-list、分配失败与释放审计；
- Space Scheduler：GPU 使用率反馈、动态预留比例、critical agent 配额；
- 混合优先级：DAG depth/out-degree 静态项与 wait/token 动态项；
- 双阶段生命周期：每个非 reviewer 节点执行 `LLM1 -> tool -> LLM2`；
- 四组消融：stock vLLM、Time-only、Space-only、Tokencake full；
- 真实性校验：节点与 token 工作量形状一致；exact digest 和可选 top-2 logprob 数值等价
  分别记录；native store、native load、预取和空间计划均需留下证据。

## 单次完整复现

```bash
bash offload/compat/tokencake/run_reproduction.sh
```

默认输出为 `offload/experiments/results/tokencake_reproduction_seed0.json`。可通过三个位置参数
覆盖 model、dataset 和 output，也可通过 `TOKENCAKE_*` 环境变量调整 workload、GPU block、
工具延迟和 seed。

## 多 seed 矩阵

```bash
bash offload/compat/tokencake/run_matrix.sh
```

默认执行 seed 0、1、2，并跳过已有且 guardrail 有效的结果。设置
`TOKENCAKE_MATRIX_SEEDS=0,1,2,3` 可扩展重复数。全部运行完成后会生成
`aggregate.json`，其中包含逐 phase 均值、标准差和相对 baseline 的成对 speedup。

## GPU 正确性回归

2026-07-22 使用 Qwen3-8B、Agentrix benchmark 数据、8 个 workflow、256 个 GPU KV block
完成四阶段回归。结果文件为
`experiments/results/tokencake_8wf_logprob_four_phase_seed0.json`，strict guardrail 通过：

- 四阶段均完成 72 个请求，节点集合和逐 turn token 数完全一致；
- Time 与 Full 的 exact digest 各有两个节点差异；两个首次分歧均位于第 4 个 token，
  两阶段 top-2 margin 为 `0/0.125` 或 `0.125/0`；
- 相同 Baseline 重跑也观察到 exact-tie token 翻转，因此正确性诊断使用显式 `0.125`
  BF16 margin 容差，同时继续保存 exact digest；
- 本轮带 logprob 审计的趋势结果为 Time `1.015x`、Space `1.179x`、Full `1.208x`；
  Full 的 cache hit ratio 从 `23.63%` 提升到 `45.93%`。

默认单次复现和多 seed 矩阵均启用 top-2 logprob 审计，保证被汇总的运行通过数值正确性
门禁。论文性能结论仍需报告多 seed 均值、方差和置信区间，并披露该审计配置。

### 默认并发 3-seed 矩阵

修复工具返回文本中的实测 wall-time 污染后，使用默认 `batch_size=4`、`max_num_seqs=8`
完成 seed 0、1、2。三组 strict guardrail 均通过，汇总位于
`experiments/results/tokencake_matrix_audit_20260722/aggregate.json`：

| Phase | 相对 Baseline speedup | 标准差 | 平均 cache hit ratio |
|---|---:|---:|---:|
| Time | 1.087x | 0.017 | 41.10% |
| Space | 0.927x | 0.039 | 15.86% |
| Full | 1.048x | 0.012 | 45.10% |

Space-only 将平均 computed prompt tokens 从 Baseline 的 72,542 增加到 77,155。seed 1、2
没有发生 deferred dispatch 仍然减速，说明当前 critical-agent 排序破坏了跨 workflow 的
共享前缀局部性。Full 通过 CPU restore 降到 50,339 computed tokens，但空间预留和排序
开销抵消了部分 Time Scheduler 收益。后续优化应先在 Space priority 中加入 prefix-affinity
与 cache survival 信号，再做 reservation ratio sweep；当前数据不支持宣称 Space-only 有收益。

## 复现边界

论文使用 Qwen2.5-14B/32B 与 A100/H200，并以合成函数调用控制压力。本目录默认配置适配
Qwen3-8B、RTX 4090 和 Agentrix DAG，能够验证论文机制与本机性能趋势，不能直接等同于
论文表格中的绝对吞吐或延迟数字。项目没有接入 ForkAttention。
