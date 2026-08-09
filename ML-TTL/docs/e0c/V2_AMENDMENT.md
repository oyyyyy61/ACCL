# E0c v2 Prospective Amendment

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate + plan
- Origin Date: 2026-07-29
- Verification Status: SPECIFIED
- Version Label: e0c_protocol_v2
- Predecessor: `e0c_20260729_main_v1`
- Scientific Decision: pending

## 1. v1 触发条件

v1 以 `REVISE_GATE` 结束。DGP separation、oracle headroom、null activation、
zero-keep、fallback 和 integrity 通过；主上下文的 observed small-scope validation
gain 与 max-permutation q95 同为 `6.0957525 ms/event`，严格门槛没有启用任何 scope。

只读诊断显示：

- per-scope max statistic 的 adjusted p=`0.42`；
- 将统计量改为 coverage-weighted best-policy gain 后 adjusted p=`0.12`；
- v1 validation 仅 12 blocks，在 keep=0.5 时可观测事件更少。

因此，v2 修订聚焦统计单位和 validation information，不调整 primary context、效用、
候选 TTL、特征缺失网格、压力网格或科学通过阈值。

## 2. 冻结修改

1. selection statistic 从单 scope 最大 raw gain 改为完整 validation workload 上的
   coverage-weighted policy gain；候选 gate 穷举三个 scope 的七个非空子集，
   permutation 每次重新完成相同搜索。
2. measured blocks 从 60 增至 120，形成 72/24/24 train/validation/test blocks。
3. calibration/evaluation permutations 从 199/499 增至 499/999。
4. 每 scope 最小 train/validation 支持度同步增至 24/8。
5. 使用新 corpus root、seed、mask seed、order seed、bootstrap seed 和 permutation
   seed。v1 事件不得进入 v2 训练、选择、测试或阈值校准。

## 3. 不变内容

- 三个 scope 的文件数、每文件行数、pattern、`rg --threads 1` 和 continuation gap
  边界不变；
- primary keep=0.5、benefit=2 x train median、pressure=1 不变；
- main v1 的十项科学门槛原样保留；
- unknown 逐事件 ECDF fallback 与独立 null evaluation 不变；
- v2 输出只支持受控真实本地 search 的机制结论。

## 4. 判定

v2 使用 `main_v2.json` 中已经冻结的 `READY_FOR_SEALED_STAGE_A`、`REVISE_GATE` 和
`STOP_REAL_SEARCH_ROUTE` 规则。v2 执行前必须记录 config、协议、实现和测试哈希。

