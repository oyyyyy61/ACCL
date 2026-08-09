# E1b v2 方法开发评估

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-28
- Verification Status: VERIFIED_ARTIFACTS
- Version Label: e1b_v2_evaluation_v1
- v1 Result: `../../results/e1/e1_20260728_swebench_replay_pilot/`
- v2 Result: `../../results/e1/e1_20260728_swebench_replay_pilot_v2/`

## 1. 结果摘要

E1b v2 完成 199 次 calibration permutations 和 199 次独立 evaluation
permutations，最终状态为 `NEGATIVE_CONTROL_PASS`，`scientific_decision=false`。

| 项目 | v1 | v2 |
|---|---:|---:|
| train/validation/test events | 369/9/54 | 270/72/90 |
| validation/test programs | 1/6 | 8/10 |
| 候选特征数 | 24 | 9 |
| 原始最佳 validation 改善 | 5.041% | 0.064% |
| 有效选择阈值 | 1.000% | 2.352% |
| 是否选择条件 split | 是 | 否 |
| 测试 HABS 改善 | -1.435% | 0.000% |
| null model-selection rate | 单次排列无法估计 | 5.528% |

v1 和 v2 的 split、refit 和特征族均有变化，这张表用于诊断方法行为，不能解释为
模型性能的配对提升。

## 2. v2 为什么通过

replay gap 与任务属性独立生成。v2 中真实任务静态特征的最佳 validation 改善只有
0.064%。calibration null 的保守 95% 选择阈值为 2.352%，因此 selector 拒绝条件
split，并在 test 上回退到论文 ECDF。

独立 evaluation null 得到：

- HABS 改善中位数：0%；
- HABS 改善 95% 区间：[-2.008%, 0%]；
- 最大虚假正改善：0.565%；
- null model-selection rate：5.528%；
- 观测结果单侧 p 值：0.95；
- 标签保持、seed 唯一和两阶段 seed 隔离全部通过。

这些结果说明 v2 能在当前合成负对照中抑制偶然的任务属性分裂。它仍然无法回答
真实 SWE-Bench reuse gap 是否含有可利用信号。

## 3. 正信号保护检查

单元测试构造 10 个 repos、40 个 programs、400 个 reuse events。任务静态
`payload_size` 决定 20 ms 或 300 ms gap，并通过与 v2 相同的两阶段置换、选择、
train+validation refit 和 hierarchical bootstrap 路径。

测试要求：

- selector 选择 task feature；
- test HABS 改善超过 5%；
- permutation 单侧 p 值不超过 0.05；
- confirmatory readiness 通过；
- 两次运行的 permutation artifact 完全一致。

这些检查全部通过。它们验证了 selector 在校准后仍能恢复清晰的任务级信号，未提供
真实数据效应量或统计功效证据。

## 4. 当前限制

- v2 pilot 只有 48 programs、9 repos，低于 main readiness；
- validation/test 只有 4/4 个 repos，无法支持确认性区间；
- program-trajectory permutation 只适用于当前 task-static 主特征族；
- repo 可跨 split，目标总体限定为已观察仓库内的未来程序；
- terminal/cancelled/censored 已保存，但未进入 conditional-gap estimand；
- candidate headroom 为 test-selected 乐观诊断，本次只有 1.095%。

## 5. 进入 E1c 的条件

1. 采集真实 `scheduler_timestamps` 与一一对应的 mini-swe-agent trajectories；
2. E1a 审计转为 measured bundle ready；
3. mismatch、skipped、warning 均为零；
4. 满足 1,000 gaps、100 programs、10 repos 及 split 最小样本门槛；
5. 冻结 main config、代码和输入哈希；
6. 一次性运行 `experiments/e1/configs/main.json`，不根据 test 结果调参。
