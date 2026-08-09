# E0c 选择性 ML-TTL 验证报告

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-29
- Verification Status: VERIFIED
- Primary Run: `results/e0c/e0c_20260729_main_v2`
- Development Predecessor: `results/e0c/e0c_20260729_main_v1`
- Decision: `READY_FOR_SEALED_STAGE_A`

## 1. 证据链

1. E0c smoke 以 36 events 验证 corpus、真实 `rg`、block split、feature mask、
   permutation、unknown fallback、artifact 和 hash 管线，`scientific_decision=false`。
2. Main v1 使用 60 blocks，得到 12.77% normalized oracle headroom，但 per-scope
   maximum-gain gate 未启用任何 scope，状态为 `REVISE_GATE`。
3. v1 的只读诊断在新数据前完成；v2 prospectively 冻结 coverage-weighted policy
   statistic、120 blocks、独立 corpus/seeds 和更高 permutation 次数。
4. Main v2 使用 72/24/24 train/validation/test blocks，共 360 events；v1 events
   未进入 v2 的训练、选择、测试或 permutation calibration。

## 2. 主结果

主上下文固定为 keep=0.5、benefit=`2 x train median gap`、pressure cost=1：

| 指标 | 结果 |
|---|---:|
| Train-derived benefit | 14.1544 ms |
| Per-tool ECDF TTL | 0 ms |
| Conditional TTL: small / medium / large | 6.0641 / 9.4304 / 0 ms |
| Selected scopes | small, medium |
| Validation policy gain | 1.2279 ms/event |
| Permutation threshold | 0.8991 ms/event |
| Adjusted permutation p | 0.010 |
| Held-out selective gain | 1.4056 ms/event |
| Block-bootstrap 95% CI | [0.4501, 2.3513] ms/event |
| Benefit-normalized gain | 9.93% |
| Oracle headroom | 10.31% of benefit |
| Oracle headroom captured | 96.34% |
| Gate coverage | 38.89% |
| Independent-null activation | 4.30% |

large/small median continuation-gap ratio 为 5.446。keep 从 0 增至 1 时，主上下文
point gain 依次为 0、0、1.4056、1.4761、1.5747 ms/event；方向一致率为 100%。
keep=0 时全部事件精确回退到 ECDF，gain 与 CI 均为 0。

## 3. 解释

E0c 提供了从合成时延分布到真实本地工具执行的机制桥接证据。结果支持以下窄结论：
当同名 search 的 scope 参数可用且能改变 TTL 动作时，策略级置换门控可以选择
small/medium scope，并在不可观测或 large scope 上使用 ECDF/TTL=0 fallback。

该实验没有运行 Qwen3-8B、GPU KV cache 或在线竞争。`pressure_cost_multiplier` 只是
离线敏感性变量；1.4056 ms/event 不能换算为 workflow completion time、吞吐量或
GPU capacity 改善。baseline TTL=0 还表明主上下文处在清晰动作边界，属于机制正对照。

v2 方法由 v1 失败诊断触发。独立 corpus、前瞻冻结和完整披露降低了适配偏差，无法
消除整个 E0c 序列中的 researcher degrees of freedom。论文需要同时报告 v1 与 v2，
并把 sealed s00-s02 作为更高层级验证。

## 4. 统计谬误扫描（11/11）

| 检查项 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | NOTE | 总体 gain 与 keep 扫描方向一致；仍需在 sealed 数据报告 tool/repo 分组。 |
| Ecological fallacy | PASS | 估计与 bootstrap 单位为完整 time block，未从聚合 corpus 推断单个自然任务。 |
| Berkson's bias | PASS | 全部计划操作成功并进入分析，没有按 duration 或结果筛选。 |
| Collider bias | PASS | 无 reuse-only 条件化；所有受控操作都立即产生 continuation arrival。 |
| Base-rate neglect | PASS | gate coverage、unknown 数量和 null activation 均明确报告。 |
| Regression to the mean | PASS | block 未按极端 duration 选择，train/validation/test 按时间冻结。 |
| Survivorship bias | PASS | 无 timeout、cancel、失败或删失事件被排除。 |
| Look-elsewhere effect | NOTE | 主上下文预注册；七个 scope subset 的搜索已完整嵌入 permutation。其余 B/pressure 组合仅作敏感性分析。 |
| Garden of forking paths | CAUTION | v2 由 v1 失败触发；修订和独立数据已披露，sealed Stage-A 仍是必要确认。 |
| Correlation vs causation | NOTE | scope 大小在受控 DGP 中预先操纵；结论不能扩展到 GPU/JCT 因果收益。 |
| Reverse causality | PASS | scope availability、benefit 和 pressure context 均在 continuation gap 前确定。 |

## 5. Reproducibility

- 131/131 repository tests passed。
- `main_v2.json` sidecar SHA-256 passed。
- Freeze ledger 中的 config、protocol、amendment、source 和 test hashes 全部匹配。
- Run manifest sidecar 与全部 output SHA-256 passed。
- Corpus manifest 对所有 289 个文件执行逐文件 size/hash 校验。

## 6. 下一 Mandatory Gate

进入 s03 前先完成 sealed s00-s02 Stage-A：

1. 只在 promotion-approved pilot 上开发结构化 action parser 和 feature-availability
   判定；不得读取 s00-s02 outcome/duration。
2. 将 E0c 的 policy-level permutation gate 移植到真实 continuation-cache estimand，
   primary metric 直接使用 held-out TTL utility，并保留 calibration guardrail。
3. 在解封前冻结 parser、特征、candidate TTL、benefit/pressure 处理、split、
   permutation scheme、阈值和 stopping rule。
4. s00-s02 只执行一次 Stage-A；通过后再以三 shard 为一批继续采集，失败则保持
   s03-s17 暂停并转向 rolling/hierarchical ECDF 或容量策略。

