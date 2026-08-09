# E1j-1 Arrival-Claim Workflow A/B Validation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1j_workflow_ab_validation_v2
- Source: `results/e1j/e1j_20260730_qwen3_8b_single_4090_workflow_ab_v2`
- Overall Confidence: CONTROLLED WORKFLOW EVIDENCE

## 验证结论

E1j-1 v2 在一张 RTX 4090、current-vLLM 和 Qwen3-8B 上完成 9 个冻结 workflow、
2 个 lease arm、2 个反向顺序重复，共 36 个物理 trials。12 项完整性门与 4 项性能门
全部通过，状态为 `ADVANCE_TO_CONDITIONAL_RELIABILITY_GATE`。

在固定 per-tool value TTL 后，bounded arrival-to-admission claim 相对 current expiry
降低了 workflow completion time，并显著减少 continuation 重算。该结果为运行时
handoff 提供工作流层面的正向证据，下一阶段可以单独评估 conditional ML 的增量。

## v1 失败诊断

v1 沿用 E1i 的 `max_num_seqs=8`，4 个 pressure 请求与 continuation 同时 admission，
形成硬容量溢出。current arm 每 trial 也出现 95--96 forced-eviction blocks；arrival
claim 共声明 1084 blocks，仅 417 blocks 正常 release。虽然 v1 的 mean JCT 信号为
17.12 ms、重算减少 2976 tokens，完整性门失败，不能承担机制结论。

v2 保持 workflow、工具、TTL、pressure token 总量和 continuation branch 不变，将
`max_num_seqs` 限为 1。Pressure 依次运行，已完成 cache 保持可驱逐，消除了硬容量溢出。

## 主要结果

| 指标 | Current expiry | Arrival claim | 差异 |
|---|---:|---:|---:|
| Mean JCT | 876.77 ms | 821.17 ms | -55.60 ms |
| Effective workflow/s | 1.1405 | 1.2178 | +6.77% |
| P95 JCT | 1093.44 ms | 1093.26 ms | -0.17 ms |
| Cached continuation tokens | 2464 | 13648 | +11184 |
| Computed continuation tokens | 37408 | 26224 | -11184 (-29.90%) |
| Queue wait median | 348.36 ms | 350.39 ms | +2.03 ms |
| Claimed/released blocks | 0 / 0 | 832 / 832 | 完全闭合 |

18 个 workflow-repeat 配对的 mean JCT gain 为 `55.60 ms`，mean relative gain 为
`6.21%`，workflow-cluster 90% bootstrap CI 为 `[2.73%, 9.96%]`。区间下界大于 0，
通过预注册 JCT 门。

## 归因与敏感性

- 9 个实际触发 claim 的配对平均改善 109.56 ms（12.03%）；
- 9 个 zero-claim 配对平均改善 1.64 ms（0.40%）；
- 15/18 配对为正，3/18 为负；
- 9 个 workflow 的两次重复平均收益均为正；
- leave-one-workflow-out 的平均相对收益范围为 4.65%--6.99%。

收益集中在物理 claim 实际发生的配对，zero-claim 配对接近零。这一对齐关系支持
lease handoff 是主要作用路径。`workflow-0156` 的平均收益最大；删除它后总体相对收益
仍为 4.65%，单一 workflow 无法解释全部结果。

## 完整性

- 36/36 trials、18/18 pairs、9/9 workflow 完整；
- pair 内 continuation branch 完全一致；
- 真实 `rg` match counts 与冻结 E1h raw events 完全一致；
- 两 arm 的 per-tool TTL action 逐对象一致；
- current arm zero-claim，unselected continuation zero-claim；
- arrival claim 的 832 blocks 全部 release；
- forced eviction 为 0，结束后 active protections 为 0；
- raw trials 离线重算 summary 和 decision，与保存结果逐字段一致；
- 7 项 result manifest、11 项 source manifest 和配置 SHA-256 全部通过；
- 项目测试 176/176 通过；实验结束后 GPU 为 505 MiB、0% utilization。

配置 SHA-256：`c75be31caa27138ed41830daafbec4d7f29a9381f808a1d87a88c9f66730a5a8`。

## Statistical Interpretation

本实验报告预注册的 workflow-cluster 90% bootstrap interval，没有 p-value。CI 下界为
2.73%，效果量在该受控工作负载中具有实际延迟与重算意义。样本只有 9 个 workflow
clusters、每个两次重复，区间精度和分布覆盖仍有限，置信等级为 `CAUTION`。

## Fallacy Scan

11/11 checked。

| 类型 | 结论 | 说明 |
|---|---|---|
| Simpson's paradox | 未见 | 总体与 9 个 workflow 两次重复均值方向一致。 |
| Ecological fallacy | 未见 | 配对单位和推断单位均为 workflow execution。 |
| Berkson's paradox | CAUTION | 9 个分层模板来自冻结 holdout 子集，限制外部有效性。 |
| Collider bias | 未见 | 未按运行后指标调整；pair 内 branch 预先冻结。 |
| Base-rate neglect | 不适用 | 没有诊断分类概率或 PPV/NPV。 |
| Regression to mean | 未见 | 未按极端 JCT 选择模板，且存在反向顺序配对对照。 |
| Survivorship bias | 未见 | 36/36 trials 完成，没有丢弃或失败样本。 |
| Look-elsewhere effect | 未见 | 主指标、CI 与门控在 v2 执行前固定。 |
| Garden of forking paths | CAUTION | v2 来自 v1 完整性失败后的设计修正，已保留并披露 v1。 |
| Correlation and causation | 受控范围内支持 | lease arm 是配对干预；结论限于当前单卡受控设置。 |
| Reverse causality | 未见 | lease 干预发生在 JCT、cache hit 和 recompute 测量之前。 |

## 结论边界

- `max_num_seqs=1` 用于隔离顺序可驱逐压力，与线上多序列并发仍有距离；
- 9 个 workflow、两次重复支撑低成本推进门，尚未形成生产 superiority；
- claim-active/zero-claim 分组由运行后机制状态定义，只承担描述性归因；
- CPU offload、网络工具、多模型和任务质量未进入本实验；
- 本轮固定 per-tool value，未测量 conditional ML 的额外价值。

## 下一门控

进入 conditional action-reliability gate。使用开发集标定以下安全回退，并冻结后再进入
未参与调参的 holdout：

1. conditional 对 continuation branch 的后验不确定性超过阈值时，回退到 per-tool value；
2. conditional 与 per-tool 的 selected object 冲突且预期价值差不足时，回退到 per-tool；
3. `workflow-0067` 保留为 action-error 反例，不参与阈值拟合；
4. 首先在离线 trace 上比较 conditional-gated、conditional-raw 和 per-tool，要求 gated
   policy 消除已知 selection error，同时保持 conditional 的 utility headroom；
5. 离线门通过后，再使用 arrival claim runtime 执行小规模物理三臂 A/B。
