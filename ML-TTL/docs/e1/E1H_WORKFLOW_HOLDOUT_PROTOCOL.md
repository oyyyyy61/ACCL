# E1h 冻结 Workflow Holdout 协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-30
- Verification Status: FROZEN BEFORE HOLDOUT EXECUTION
- Version Label: e1h_workflow_holdout_protocol_v1

## 研究问题

E1h 检验 E1g 开发阶段学到的 workflow、query、scope 和 team 信息，能否在新语料、
新 query pattern、随机文件子集及结果驱动分支上继续预测 next continuation arrival；同时
检验 benefit 和 capacity 信息能否在概率排序发生冲突时产生独立于 probability-only 的
TTL utility 增益。

## 冻结与隔离

- 训练输入固定为 E1g 的 405 条事件，事件文件 SHA-256 为
  `8db7636f66944a3b012ed3d77570b71a355ffbae8046f1a0cb0329330c1c5619`；
- conditional CIF 固定使用 E1g 五折一致选出的
  `workflow_type + query_class + scope_profile + team_profile`；
- E1h 不进行特征选择、模型调参、horizon 修改或成本系数搜索；
- holdout 结果只运行一次，失败后进入诊断实验，不修改本轮判断。

## Holdout 工作流

162 个三 Agent workflow 由 3 种 topology、3 种 team、3 种 value profile 和 6 次重复
组成，共 486 个 cache decisions。每个 Agent 在 288 文件的新 corpus 中随机抽取 1--256
个真实文件执行并发 `rg`。common 和 sparse marker 分别以 0.92 和 0.28 的文件概率生成，
absent marker 不写入语料。

- `join`：至少两个搜索有结果后，三个 Agent 在 barrier 发出 continuation；
- `screen`：有结果的 Agent 发出 continuation；
- `race`：最快完成且有结果的 Agent 发出 continuation。

因此工具耗时、quorum 成立、screen 去留和 race winner 均由本地操作结果产生。语料 seed、
query pattern 和文件子集 seed 均与 E1g 分离。

## 容量与价值冲突

每个 workflow 的三个 continuation cache 共享 128 blocks 的分析容量预算。2048-token 对象
占满预算，512-token 与 1024-token 对象可以共同驻留。`crossed` profile 将 common 配为
512 tokens、sparse 配为 2048 tokens，形成预先指定的 high-P/low-B 与 low-P/high-B 竞争。

每项策略联合枚举容量可行的 TTL 组合：per-tool ECDF、workflow hierarchical ECDF、
conditional value、probability-only、benefit-only 和容量约束 oracle。真实 utility 使用
E1d TTFT benefit 减去驻留成本，统计单位为 ms/event。

## 预注册门控

全部条件同时成立才进入物理 TTL A/B：

1. conditional Brier 相对 hierarchical 至少降低 3%，校准误差增量不超过 0.05；
2. conditional-value 相对 probability-only 总体增加至少 2 ms/event，完整 workflow
   bootstrap 95% CI 下界大于 0；
3. crossed 子集增加至少 2 ms/event，95% CI 下界大于 0，oracle regret 至少降低 20%，
   驻留选择分歧率至少 25%；
4. conditional-value 相对 hierarchical 的收益高于 99 次完整 trajectory feature shuffle
   的 q95，upper-tail p 不高于 0.10；
5. large/small 搜索耗时中位数比至少 1.5，terminal rate 位于 25%--55%，完整性检查通过。

## 执行命令

冻结配置和 corpus manifest 后，唯一 holdout 命令为：

```bash
.venv/bin/python experiments/e1h/run.py \
  --config experiments/e1h/configs/confirmatory_holdout_v1.json \
  --execute
```

本轮使用本地 CPU、文件系统和 `rg`，不使用 GPU、Docker、网络或 LLM generation。
