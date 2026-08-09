# E1 选择性 ML-TTL Stage-A 验证报告

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-29
- Verification Status: VERIFIED
- Version Label: e1_selective_stage_a_validation_v1
- Source: `results/e1_stage_a/e1_20260729_selective_stage_a_main_s00_s02_v1`
- Overall Confidence: CAUTION

## 验证结论

冻结 Stage-A 判定为 `HOLD_AND_DIAGNOSE`，`scientific_decision=false`。三个 bundle
共 291 events、30 programs、261 observed reuse gaps，全部 manifest outputs、action-hash
连接、预定 split、置换标签和 seed 隔离检查通过。归档结果经过两次内存重算，结果
对象逐字一致；result manifest 的 8 个输入/代码文件和 4 个输出独立 SHA-256 复核通过。

主上下文 `B=1000 ms`：

| 指标 | 结果 | 解释 |
|---|---:|---|
| validation candidate gain | 34.9206 ms/event | 三个 profile 的候选策略为正 |
| permutation q95 | 42.8571 ms/event | 候选未越过冻结门槛 |
| validation candidate adjusted p | 0.128 | post-hoc 复算，仅用于解释门控距离 |
| deployed selected profiles | 0 | 全部请求回退 ECDF |
| deployed test gain | 0 ms/event | 确定性回退结果，不代表零效应的精确估计 |
| test-selected oracle headroom | 85.1852 ms/event，8.519% | 乐观上界，使用 test 标签选取 |
| null activation | 2.803% | 低于冻结 10% 上限 |

Stage-A 未证明 ML-TTL 相对 ECDF 的正收益。它验证了选择性门控的保护作用：绕过门控
后，validation 候选在 test 上为 `-29.6296 ms/event`，归一化 `-2.963%`，program
bootstrap 95% CI `[-65.7407, 1.8519]`。分 profile 的 post-hoc test 方向为：

- `read:bounded`: `-16.6667 ms/event`；
- `read:broad`: `-16.6667 ms/event`；
- `search:narrow`: `+3.7037 ms/event`。

这些 profile 结果均属解封后诊断，不能作为新模型选择依据继续复用 s00-s02 的
confirmatory 身份。

## 统计警告

1. test 只有 6 programs；cluster CI 很宽，检验功效有限。
2. oracle 使用 test outcome 选择 TTL，8.519% 只能表示候选类的乐观空间。
3. 主 `p=0.99` 比较的是门控后的零策略与置换零策略，不支持“条件特征完全无信息”。
4. 261 个复用事件不能按独立样本解释；程序内 turn 强相关，bootstrap 已按 program 聚类。
5. 效用中的 `B` 与压力倍数是离线敏感性参数，缺少真实 prefill/reload 和 KV shadow
   price 标定。
6. 分析以 observed reuse 为条件，30 个末端/删失事件不进入效用；结论不覆盖完整
   competing-risk 决策。
7. pilot dev v1、有限参数扫描和 dev v2 构成开发自由度，已披露；Stage-A 本身在解封
   前冻结。

## Fallacy Scan

- Coverage: 11/11 checked

| # | 类型 | 严重度 | 检查结果 |
|---:|---|---|---|
| 1 | Simpson's paradox | CAUTION | 聚合候选为负，profile 方向异质；未声称统一 profile 效应，后续需按 repo/profile 报告。 |
| 2 | Ecological fallacy | NOTE | 推断单位限定为策略下的 event utility，区间按 program 聚类；不外推到单个用户或任务成功率。 |
| 3 | Berkson's paradox | CAUTION | 样本经过 SWE-Bench、有效 action 和 observed reuse 筛选，可能改变 action-gap 关联。 |
| 4 | Collider bias | CAUTION | 对 observed reuse 条件化可能同时受 workflow 状态与 action 影响；完整模型需纳入 terminal/censor risk。 |
| 5 | Base-rate neglect | NOTE | activation、coverage、reuse/censored 数量均报告；没有诊断准确率主张。 |
| 6 | Regression to the mean | NOTE | main 任务未按极端 duration 选择；未采用 pre-post 改善推断。 |
| 7 | Survivorship bias | CAUTION | 仅 261 reuse gaps 进入效用，30 个末端/删失事件排除；estimand 已明确条件化。 |
| 8 | Look-elsewhere effect | CAUTION | pilot 扫描了 4×4×3 参数组合；主配置随后冻结，所有开发尝试需共同披露。 |
| 9 | Garden of forking paths | CAUTION | dev v1/v2 修订增加自由度；冻结 ledger 与独立 s00-s02 限制了主分析路径。 |
| 10 | Correlation != causation | CAUTION | 离线观察关联无法证明 TTL 策略会改善 JCT、吞吐或 GPU 容量。 |
| 11 | Reverse causality | NOTE | action 在 gap 前发生，时间顺序明确；潜在 workflow confounding 仍阻止因果解释。 |

## 复现性

- Method: deterministic in-memory re-run + independent artifact hash verification
- Verdict: REPRODUCIBLE

| 检查 | 原始 | 重算 | 状态 |
|---|---|---|---|
| decision | `HOLD_AND_DIAGNOSE` | `HOLD_AND_DIAGNOSE` | MATCH |
| 完整 result object | archived JSON | two independent calls | EXACT MATCH |
| manifest sidecar | stored SHA-256 | recomputed | MATCH |
| manifest inputs/outputs | 12 files | 12 hashes | MATCH |
| unit tests | 137 passed | 137 passed | MATCH |

## 后续决策

暂停 s03-s05 采集。当前方法继续增加相同 DGP 数据的期望价值偏低，且每个 shard 需要
重新拉取 Docker 镜像。下一阶段先使用 pilot+s00-s02 作为开发集完成以下事项：

1. 将 action parser 从 `family:scope` 扩展为有界 shell AST/参数特征，同时控制最小支持；
2. 加入 rolling/hierarchical ECDF 强基线，确认可利用空间来自工具内条件信息；
3. 使用 competing-risk 生存目标纳入 terminal/censored events；
4. 用本地 Qwen3-8B 标定 prefix 长度到 prefill/reload benefit，并测量真实 KV 压力成本；
5. 通过 leave-program/repo-out cross-fitting 和嵌套门控后，再冻结全新的独立 shard
   集合；s00-s02 不再承担该新方法的确认性检验。

在上述开发阶段出现稳定、跨 program 的正 utility 以前，不恢复 Docker shard 采集。
