# E1g 多 Agent Feature-to-Value 开发协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-30
- Verification Status: FROZEN BEFORE DEVELOPMENT PILOT
- Version Label: e1g_feature_value_workflow_protocol_v1

## 目标

E1f 已证明正确的物理 TTL residency 选择能够产生 39--52 ms 的局部期望 TTFT 收益。
E1g 检验训练前的下一项必要条件：TTL 决策时可见的 workflow、query 和 scope 属性，能否
在未见过的完整 workflow 上预测 next continuation arrival，并降低强分层 ECDF 的策略
regret。

## 受控三 Agent Workflow

每个 workflow 同时执行三个真实本地 `rg` 搜索。工具名称统一为 `search`，任务属性和
拓扑在调用前可见：

- `join`：三个 Agent 在 barrier 后全部发出 continuation；
- `screen`：搜索有结果的 Agent 发出 continuation，空结果进入 terminal；
- `race`：最快完成且有结果的 Agent 发出 continuation，其余 Agent terminal。

搜索范围使用 small、medium、large 三种真实目录组合；query 使用 common、sparse、
absent 三种参数；prefix 使用 512、1024、2048 tokens。三种 workflow、三种 team、
三种 context 和五次重复构成 135 个 workflow、405 个 cache decision events。

## 标签和价值

reuse 标签以 parent response 完成后的决策时间为起点，以该 Agent 下一次 continuation
request ready 为终点。terminal 事件在所有 TTL horizon 上记为未到达。prefix benefit
来自 E1d 实测曲线，holding cost 根据对象 blocks 和团队总 footprint 构造敏感性系数。

该成本系数仍属开发参数。E1g 关心相对模型与 regret，不将其解释成线上 GPU shadow
price。

## 模型与隔离

- per-tool ECDF：所有同名 search 的 pooled cumulative incidence；
- hierarchical ECDF：按 workflow type 分层并向 pooled 收缩；
- conditional model：在 inner validation 上选择 query、scope、team 的有限组合；
- probability-only：条件概率配固定 benefit/cost；
- oracle：使用单事件真实结果选择 TTL，只表示上界。

完整 workflow 按 factorial strata 分配到 5 folds。每轮一个 fold test、一个 fold inner
validation，其余训练。属性置换按完整三 Agent trajectory 移动，标签、prefix benefit
和 holding cost 保持不变。

## 预注册门控

- conditional Brier 相对 pooled 改善至少 10%，相对 hierarchical 至少 3%；
- conditional value 相对 hierarchical utility 至少 `2 ms/event`，workflow bootstrap
  95% CI 下界大于 0；
- oracle regret 至少降低 15%，至少 4/5 folds 非负；
- observed gain 高于 99 次 workflow-level shuffle 的 q95，upper-tail p 不高于 0.10；
- terminal rate 位于 30%--36%，large/small 工具耗时中位数比至少 1.5。

通过只支持进入新的 workflow holdout。它不支持线上 JCT、GPU throughput 或最终 ML
架构结论。

## 执行命令

```bash
.venv/bin/python experiments/e1g/run.py \
  --config experiments/e1g/configs/development_pilot_v1.json
```

预检通过后增加 `--execute`。本轮不使用 Docker、GPU 或网络。
