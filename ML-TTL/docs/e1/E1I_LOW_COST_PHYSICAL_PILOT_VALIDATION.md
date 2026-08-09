# E1i-1 真实 TTL 物理性能 Pilot 验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1i_low_cost_physical_pilot_validation_v2
- Source: `results/e1i/e1i_20260730_qwen3_8b_single_4090_real_ttl_pilot_v2`
- Overall Confidence: CONTROLLED PILOT EVIDENCE

## 验证结论

E1i-1 v2 在一张 RTX 4090、current-vLLM 和 Qwen3-8B 上完成 9 个分层 workflow
模板、3 项策略、2 个反向顺序重复，共 54 个物理 trials。9 项完整性检查全部通过，
性能推进门未通过，状态为
`CONVERGE_TO_VALUE_AWARE_TTL_CONDITIONAL_INCREMENT_UNRESOLVED`。

v1 首轮运行发现一个 `race/uniform` pair 的 winner 随策略执行发生变化，同时计划 block
与物理可缓存 full blocks 存在每对象 0--1 block 尾差。v2 冻结 E1h 真实执行产生的 race
winner，并按新一次真实工具完成时刻提交 continuation；注册门按物理尾块语义核验。
v1 仅作诊断记录，v2 承担性能解释。

## 主要结果

| 策略 | Mean JCT | P95 JCT | Effective wf/s | 重算 tokens | Cached tokens | Queue wait median |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 849.81 ms | 1056.14 ms | 1.1767 | 37408 | 2464 | 332.07 ms |
| Per-tool value | 842.41 ms | 1057.29 ms | 1.1871 | 35424 | 4448 | 282.89 ms |
| Conditional value | 846.80 ms | 1057.54 ms | 1.1809 | 36416 | 3456 | 331.49 ms |

Conditional 相对 per-tool value 的配对 mean JCT 增益为 `-4.39 ms`，相对变化为
`-0.50%`，workflow-cluster 90% CI 为 `[-1.61%, 0.17%]`。乐观上界低于预注册的
1% futility threshold；conditional 还增加 992 个重算 tokens，4 项性能门中仅 P95
guardrail 通过。

Per-tool value 相对 LRU 的 mean JCT 改善为 `7.40 ms`（`0.78%`），90% CI 为
`[-0.28%, 1.98%]`，重算减少 1984 tokens（5.3%）。该信号支持继续保留 value-aware
residency 机制，但样本量和区间不足以形成 superiority 结论。

## 归因

### 条件策略动作错误

`e1h-workflow-0067` 是 `race/aligned` 模板，冻结 winner 为 Agent 1，prefix 为 2048
tokens。Per-tool value 对 Agent 1 给出 20 ms TTL；conditional 对不会 continuation 的
Agent 2 给出 20 ms TTL，并对 Agent 1 给出 0。两个 repeat 中 per-tool 各保留 512
tokens，conditional 各仅自然保留 16 tokens，conditional JCT 分别回退 42.47 ms 和
44.92 ms。

该模板恰好解释 conditional 相对 per-tool 的全部 992-token 重算增量。排除该模板的
描述性敏感性分析得到 conditional 改善 `0.52 ms`（`0.072%`），仍接近零。此排除未
进入预注册决策，只用于定位失败机制。

### Arrival-to-schedule 缺口

36/36 个 selected continuation 的真实本地工具耗时均小于其 10/20/40 ms TTL，说明
continuation request 按标签终点及时到达。GPU queue wait 中位数达到 283--331 ms，
只有 14/36 个 selected continuation 在实际调度时仍保有至少 25% prefix。

当前 adapter 在 continuation `add_request` 时取走 prior-retention 元数据，block-pool
lease 仍按原 wall-clock deadline 过期。请求已经到达、尚未获得调度的区间缺少 lease
handoff，导致到达标签正确时仍会发生物理驱逐。这个系统缺口会压缩 20 ms 与 40 ms
动作之间的可见差异。

## 完整性

- 54/54 trials、9/9 templates、7/7 TTL-action divergent templates 完整；
- 所有策略在每个 template/repeat 上使用同一 continuation branch；
- 真实 `rg` match counts 与 E1h frozen raw events 完全一致；
- LRU 注册 0 blocks，两项 value policy 的注册短差均不超过每 selected object 一个尾块；
- final active protections 为 0，CPU offload 关闭；
- raw trials 离线重算 summary 和 decision，与保存结果逐字段一致；
- 7 项 result manifest、11 项 source manifest 和配置 SHA-256 全部通过；
- 项目测试 171/171 通过；结束后 GPU 为 505 MiB、0% utilization。

配置 SHA-256：`2f8db4bcc7fb2f32c98ec73db8521aad5de75cddef9d1da6ab1812d705fc682c`。

## Fallacy Scan

| 风险 | 状态 | 处理 |
|---|---|---|
| 小样本与 cluster variance | CAUTION | 9 templates、2 repeats 仅用于 futility screen，报告 90% cluster CI。 |
| 单模板主导 | CAUTION | 报告 `workflow-0067` 原始 pair 和排除敏感性，不改写冻结决策。 |
| 分支混杂 | CONTROLLED | v2 在 pair 内冻结 E1h race winner，仍重新执行真实本地工具。 |
| 顺序与热状态 | CONTROLLED | 三策略循环顺序，第二重复反向；每 trial reset prefix cache。 |
| 指标选择 | CONTROLLED | primary、乐观 1% 门、token 与 P95 guardrail 在运行前冻结。 |
| 外推到线上 | CAUTION | 单模型、本地工具、人工 KV 容量和无 offload 限制外部有效性。 |

## 下一门控

暂停扩大 conditional-vs-per-tool 的 confirmatory A/B。下一步先执行 E1j
arrival-aware lease handoff：

1. continuation 到达 scheduler 时，将尚未过期的 prior protection 原子转成
   `arrival_claimed`，保持到首次 schedule/admission；
2. 使用相同压力与 workflow，比较 current wall-clock expiry 和 arrival-claimed handoff；
3. 机制门要求到达 TTL 内的 selected continuation 保留预期 full blocks，且 terminal
   与 TTL 后到达请求不获得额外保护；
4. 机制通过后，先用 per-tool value 量化 handoff 的 JCT/token 收益；
5. 只有物理可见 headroom 超过噪声，再重跑 conditional 增量门。

这一顺序先修复“标签终点与物理 lease 终点不一致”的系统瓶颈，同时保留
`workflow-0067` 作为 conditional action-error 反例。
