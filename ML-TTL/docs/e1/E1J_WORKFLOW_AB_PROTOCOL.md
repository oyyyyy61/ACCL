# E1j-1 Arrival-Claim Workflow A/B Protocol

## Question

在冻结 per-tool value TTL 决策后，bounded arrival-to-admission claim 能否相对 current
wall-clock expiry 减少 continuation 重算，并降低多 Agent workflow completion time？

## Design

- Workflows：E1i-1 v2 的 9 个 topology/value strata；
- Arms：`current_expiry`、`arrival_claim`；
- Schedule：每个 workflow 两个反向顺序重复，共 36 个物理 trials；
- Model：Qwen3-8B，单张 RTX 4090，256 个 16-token KV blocks；
- Tools：冻结 E1h corpus 上的真实本地 `rg`；
- TTL actions：冻结 `per_tool_value_ttls_ms`，取值为 0/10/20/40 ms；
- Pressure：每个 trial 使用 `[1024, 1024, 1024, 496]` token 请求；
- Admission：`max_num_seqs=1`，pressure 依次运行，已完成 cache 可被正常驱逐；
- CPU offload：关闭。

## Endpoints

主指标为 18 个 workflow-repeat 配对的 mean JCT gain：

```text
gain = JCT(current expiry) - JCT(arrival claim)
```

使用 workflow-template cluster bootstrap 计算 90% relative-gain CI。次指标包括 effective
workflow/s、P95 JCT、cached/computed continuation tokens、queue wait 和
claimed/released blocks。

## Gates

完整性门要求 36/36 trials、18/18 pairs、pair 内 continuation branch 相同、真实搜索结果
与冻结 raw events 相同、两 arm 使用完全相同的 per-tool TTL、current arm zero-claim、
claim/release 数量一致、unselected continuation zero-claim、forced eviction 为 0、结束后
active protections 为 0。

性能推进门要求 paired mean JCT gain 为正、90% cluster CI 下界大于 0、computed tokens
减少且 P95 JCT 不超过 current arm 的 1.05 倍。全部通过后进入 conditional
action-reliability gate；若 token 和 mean JCT 改善但 CI 跨零，保留为需要扩样确认的信号。

## Claim Boundary

本实验隔离 lease handoff，排除 conditional policy、CPU offload、网络工具和任务质量。
两次重复用于低成本工作流门控，无法支持生产环境 superiority 结论。

## v1 Diagnostic

v1 沿用 E1i 的 `max_num_seqs=8`，4 个 pressure 请求与 continuation 可同时 admission，
current arm 每个 trial 出现 95--96 个 forced-eviction blocks，arrival claim 的 1084 个
claimed blocks 仅有 417 个正常 release。该设置形成硬容量溢出，v1 只保留为诊断记录。
v2 将 admission 限为单序列，使相同 pressure token 总量转成顺序可驱逐竞争。
