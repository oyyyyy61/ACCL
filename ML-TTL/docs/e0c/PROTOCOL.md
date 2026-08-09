# E0c：真实本地 Search 的选择性 ML-TTL 门控实验

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-07-29
- Verification Status: SPECIFIED
- Version Label: e0c_protocol_v1
- Smoke Config: `../../experiments/e0c/configs/smoke.json`
- Main Config: `../../experiments/e0c/configs/main.json`
- Scientific Decision: main only

## 1. 研究问题

E0c 检验：在同名 `search` 工具中，系统能否利用 TTL 决策时可见的搜索范围，
识别条件 TTL 具有正决策价值的请求，并在特征缺失或证据不足时回退到 per-tool
ECDF。

主假设为：选择性策略在混合可观测性 workload 上取得正 held-out TTL utility，
同时将不可观测事件逐事件回退到 ECDF，并将打乱特征下的误启用率控制在 6% 内。

## 2. 与既有实验的关系

- E0a 证明清晰合成属性可以产生 TTL 决策收益。
- E0b 已冻结并通过任务属性噪声与条件分布分离度响应面。
- E1 measured pilot 表明现有粗粒度代理、1% validation selector 和 HABS 目标不足以
  支持继续采集。
- E0c 使用实际文件系统与 `rg` 子进程补齐“合成分布到真实工具操作”的机制桥接，
  不读取 main s00-s02。

## 3. 真实操作 DGP

实验生成内容确定、可哈希复验的本地文本 corpus。三个 profile 使用完全相同的
工具名、固定字符串模式、`rg` 版本、单线程和输出处理，仅改变搜索目录包含的文件数：

| Profile | Smoke files | Main files | 决策时字段 |
|---|---:|---:|---|
| small | 1 | 1 | `scope_files` |
| medium | 8 | 32 | `scope_files` |
| large | 32 | 256 | `scope_files` |

每个 block 依随机顺序执行三个 profile。记录点从工具请求离开受控 client 开始，
到工具输出完成校验并立即构造下一次 continuation arrival 为止。该间隔命名为
`continuation_gap_ms`。它包含真实 `rg` 执行与本地 client 处理，不包含 LLM 推理。

warmup block 仅用于预热文件系统，不进入分析。正式 block 按时间顺序执行
60/20/20 train/validation/test 切分，同一 block 的三个事件不得跨 split。

## 4. 可观测性与混合 workload

真实 profile 始终保留用于完整性审计。模型只看到 `observed_scope`：

- 以预注册 `keep_probability` 保留真实 scope；
- 其余事件标记为 `unknown`；
- 缺失掩码由 event ID 和冻结 seed 决定，并在不同 keep probability 间嵌套；
- `unknown` 事件强制回退到 ECDF。

Main 扫描 `keep_probability=[1,0.75,0.5,0.25,0]`。特征置换仅在可观测事件中
打乱 scope，并保持缺失模式、duration、block、split 和 profile 计数不变。

## 5. 方法与决策上下文

比较四种策略：

1. `per_tool_ecdf`：所有事件共享训练期 ECDF；
2. `ungated_conditional`：可观测 scope 使用各自训练 ECDF，unknown 回退；
3. `selective_ml_ttl`：仅对 validation utility 超过置换阈值的 scope 启用条件 TTL；
4. `test_selected_oracle_gate`：仅作候选类 headroom 诊断，不进入有效性结论。

候选 TTL 由训练 gap 的冻结分位点产生，包含 `0`，所有方法共享候选集与 tie-break。
决策效用为：

\[
u_i(\tau)=B\mathbf 1[D_i\le\tau]-c_p\tau,
\]

其中 B 为训练期全局 gap median 的冻结倍数，`c_p` 是离线压力成本倍数。主上下文
固定为 `B=2 x train median`、`c_p=1`；其他组合只作敏感性分析。该压力变量是离线
成本场景，不能声称测得真实 GPU pressure 收益。

## 6. 选择性门控

对每个 scope，使用 validation block 上条件 TTL 相对 ECDF TTL 的平均 realized
utility gain。通过完整 scope-label block permutation 重新执行训练和候选选择，取
每次置换中最大 scope gain 的 95% 分位数作为 family-wise selection threshold。

Observed scope 只有同时满足以下条件才启用条件 TTL：

1. train/validation 支持度达到配置下限；
2. 条件 TTL 与 ECDF TTL 不同；
3. validation gain 严格超过置换阈值。

独立 permutation seeds 用于评估 null activation rate。calibration 与 evaluation
seed 集合必须互斥。

## 7. 指标与统计

主指标为 test block 上 `selective_ml_ttl - per_tool_ecdf` 的平均 utility gain。
同时报告：

- program/block bootstrap 95% CI；
- benefit-normalized gain；
- ungated conditional gain；
- oracle headroom 与 capture fraction；
- gate coverage、启用 scope、TTL disagreement；
- unknown fallback 一致性；
- independent-null activation rate；
- keep probability 与收益的方向一致率；
- small/medium/large duration 分布与 corpus/output hash。

## 8. Main Go / Revise / Stop

Main 仅在下列要求全部满足时允许进入 sealed s00-s02 的 Stage-A 验证：

1. large/small median gap ratio 至少 1.5；
2. 主上下文 oracle headroom 至少为 B 的 5%；
3. 主上下文 selective gain 至少为 B 的 2.5%，block-bootstrap CI 下界大于 0；
4. 主上下文至少捕获 40% oracle headroom；
5. 主上下文 gate coverage 位于 15%-85%；
6. unknown 事件与 ECDF 的 TTL 和 realized utility 逐事件一致；
7. independent-null activation rate 不超过 6%；
8. `keep_probability=0` 的 gain 绝对值不超过 B 的 1%，CI 包含 0；
9. 至少 75% 相邻 keep 比较满足信息增加时收益不下降；
10. 输入、split、候选、置换和输出完整性全部通过。

Oracle headroom 通过而选择性策略失败时状态为 `REVISE_GATE`。Oracle headroom 未通过
时状态为 `STOP_REAL_SEARCH_ROUTE`。全部通过时状态为 `READY_FOR_SEALED_STAGE_A`。

## 9. Claim Boundary

E0c main 通过只能说明：在受控本地 corpus、同名真实 `rg` 操作和预注册特征缺失
机制下，选择性条件 TTL 能够识别具有离线决策价值的 scope，并安全回退。

它不能证明 SWE-Bench 自然任务、Qwen3-8B 在线服务、GPU KV capacity、吞吐量、
JCT、CPU offload 或跨 Agent 全域 cache 已获得改善。上述结论分别需要 sealed E1
Stage-A 和后续 GPU 闭环实验。

