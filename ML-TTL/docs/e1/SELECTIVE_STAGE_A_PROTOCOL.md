# E1 选择性 ML-TTL Stage-A 协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: experiment specification
- Origin Date: 2026-07-29
- Verification Status: DEVELOPMENT_PROTOCOL
- Scientific Decision: false

## 研究问题

在真实 SWE-Bench Agent continuation cache 轨迹上，带验证门控的结构化 action
条件生存策略，能否在有收益资格的请求上改善离线 TTL 效用，同时对低支持请求回退
到 Continuum per-tool ECDF？

## 决策时信息

每个 TTL 决策仅使用当前模型响应完成时已知的信息：

- shell 主命令及固定工具族：search、read、list、test、mutate、execute、package、other；
- scope：narrow、bounded、broad；
- action profile：`family:scope`；
- 命令数、路径数、递归、正则和通配符标记；
- server 在该响应 departure 时仍活跃的其他请求数；
- 既有 context/action/history 特征，仅用于覆盖率审计。

原始命令不写入结果 bundle。命令通过 canonical `action_hash` 与 trajectory 精确连接；
shell 解析失败时使用固定词法回退。任何 duration、下一次 arrival、任务结局或 SWE-Bench
评测字段均不可进入特征。

## 策略

1. 主基线为 Continuum per-tool ECDF：工具历史数严格大于 100 时使用该工具 ECDF，
   否则使用全局 ECDF；全局历史也不足时使用均值 1000 ms 的指数分布。
2. 条件模型为 `action_profile` 的层次经验 CDF，以基线 CDF 为先验收缩目标。
3. train 拟合分布，validation 计算每个支持充分 profile 的 TTL utility 增益。
4. validation 上增益为正的 profile 组成候选选择性策略；其覆盖加权总体增益必须超过
   独立置换校准的 95% 阈值，否则所有请求回退基线。
5. test 只评估 validation 已选择的 profile。低支持、未选择和未识别 profile 精确回退。
6. 低压与高压使用不同驻留成本倍数。该倍数属于离线成本敏感性参数，不能解释成
   实测 GPU KV 容量压力。

离线效用定义为：

```text
U(T | x) = B * I(D <= T) - lambda(x) * T
```

其中 `D` 从当前模型 response departure 到下一次 continuation request arrival；`B`
为假设的缓存命中收益；`lambda(x)` 由决策时并发压力状态决定。开发 v1 发现
`B=500 ms`、高压成本 2.0 与最小非零 TTL 250 ms 的组合形成机械零策略；预先记录的
有限 pilot 扫描显示 `B=1000 ms` 对先验强度 5/10/20 和高压倍数 1.0--2.0 均保持
非零 validation 决策。因此 Stage-A 主分析固定 `B=1000 ms`，并报告 200、500、
2000、5000 ms 敏感性；候选网格在 0--500 ms 区间加密。

## 置换与不确定性

- 完整 action profile 轨迹在相同事件数和 outcome 序列的程序之间置换；duration、outcome、
  tool name、pressure、program 和 split 保持不变。
- 校准置换和检验置换使用不相交 seed 区间。
- test 增益使用 program-cluster bootstrap；Stage-A 仅有约 6 个 test programs，区间宽度
  和 p 值只能作为早期筛查证据。
- 生存预测报告 HABS 与平均绝对校准误差，条件模型 HABS 不允许比基线恶化超过 10%。

## Stage-A 非绑定决策

- `STOP_ML_TTL_ROUTE`：test-selected oracle headroom 低于 5%。
- `CONTINUE_S03_S05`：完整性、oracle、正增益、置换 p<=0.10、null activation<=0.10、
  HABS guardrail 和最小覆盖率全部通过。
- `HOLD_AND_DIAGNOSE`：存在 oracle headroom，但选择性策略证据不足或校准失败。

该决策的 `scientific_decision=false`。s00-s02 在新方法冻结后只读解封；如果解封后修改
解析器、profile、阈值、收益主值、压力倍数、置换或 gate，这 30 个程序转为开发数据，
不可继续作为该方法的确认性 test。

## 声明边界

Stage-A 可支持真实 agent/tool 轨迹上的机制可行性与早期无效性筛查。它无法证明真实
端到端工作流延迟、吞吐量、GPU KV occupancy 或重算时间改善。后续系统实验需要真实
Qwen3-8B KV cache 驻留/驱逐执行和 GPU 指标。

## 开发修订记录

- pilot dev v1：`B=500 ms`、高压成本 2.0、TTL 网格从 250 ms 跳到 500 ms；
  validation 条件策略与基线完全同策，oracle headroom 为 5.814%。
- 允许的有限扫描：`B={500,1000,2000,5000}`、高压倍数 `{1,1.25,1.5,2}`、先验强度
  `{5,10,20}`；仅读取 pilot。扫描用于识别机械零策略，不把最大收益组合设为主值。
- pilot dev v2：固定 `B=1000 ms`、高压倍数 2.0、先验强度 20、支持门槛 train 8 / 
  validation 3 events 和 2 programs；TTL 网格增加 50、150、200、300、400、750 ms。
- dev v1、有限扫描和 dev v2 均需在论文与附录披露。s00-s02 未参与上述修订。
