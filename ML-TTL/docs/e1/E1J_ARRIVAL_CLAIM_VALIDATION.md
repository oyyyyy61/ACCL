# E1j Arrival-to-Admission Claim Canary Validation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1j_arrival_claim_canary_validation_v2
- Source: `results/e1j/e1j_20260730_qwen3_8b_single_4090_arrival_claim_canary_v2`
- Overall Confidence: CONTROLLED MECHANISM EVIDENCE

## 验证结论

E1j v2 在一张 RTX 4090、current-vLLM 和 Qwen3-8B 上完成 2 个到达场景、2 项
lease 语义、2 个反向顺序重复，共 8 个物理 trials。9 项预注册判据全部通过，状态为
`ADVANCE_TO_E1J_WORKFLOW_AB`。

本轮确认了 E1i-1 中一个可修正的运行时问题：continuation 在 TTL 内到达 scheduler
后，如果仍在 GPU 队列等待，原保护会继续按 wall-clock deadline 过期。修正后的
arrival claim 仅接管尚未过期的保护，保持到该 continuation 首次 admission，并在
cache lookup/allocation 后立即释放。

该结论覆盖 arrival-to-admission lease handoff。E1i-1 中 conditional policy 对
`e1h-workflow-0067` 选错 continuation 对象的问题仍然存在，需要独立的策略门控。

## v1 诊断与 v2 修正

v1 虽正确记录了 on-time claim/release 和 late zero-claim，但 current arm 自然保留了
2032/2048 prefix tokens，claim 只增加 16 cached tokens。压力未产生足够可驱逐竞争，
因此 v1 状态为 `HOLD_AND_DIAGNOSE`，不承担收益解释。

v2 在相同 256-block 容量下加入一个 t=0 的 1024-token blocker，以及 t=25 ms、
t=30 ms 的两个 1024-token pollution 请求。压力请求完成后的 cache 可被正常驱逐，
不引入同时驻留容量的硬超载。`max_num_seqs=1` 让 on-time continuation 在到达后排队，
从而隔离并检验 arrival-to-admission 语义。

## 主要结果

| 到达场景 | Lease 语义 | Cached tokens | Computed tokens | Queue wait | Median JCT | Claim/release blocks |
|---|---|---:|---:|---:|---:|---:|
| 5 ms on-time | Current expiry | 1008 | 1072 | 291.36 ms | 417.71 ms | 0 / 0 |
| 5 ms on-time | Arrival claim | 2048 | 32 | 296.47 ms | 328.57 ms | 256 / 256 |
| 35 ms late | Current expiry | 1008 | 1072 | 201.39 ms | 419.94 ms | 0 / 0 |
| 35 ms late | Arrival claim | 1008 | 1072 | 199.20 ms | 417.39 ms | 0 / 0 |

在 5 ms 到达、20 ms 原 TTL 的场景中，arrival claim 的 queue wait 仍达到
296.47 ms，且完整保留 2048-token prefix。相对 current expiry：

- cached tokens 增加 1040；
- computed tokens 减少 1040；
- median JCT 降低 89.15 ms，描述性比例为 21.34%。

35 ms late 场景没有生成 claim，两个 arm 都缓存 1008 tokens、计算 1072 tokens。
这说明机制没有复活已经过期的保护。所有 trial 结束后 active protections 为 0。

## 实现修正

- `BlockPool.claim_ttl_protections_for_arrival()` 先执行到期回收，只允许 active owner
  protection 转成有界 arrival claim；
- claim deadline 受 `arrival_claim_max_ms=1000` 限制；
- scheduler 在 continuation `add_request` 时 claim，在首次 `schedule()` 完成 admission
  的 cache lookup/allocation 后 release；
- 异常路径同样 release；
- strict GPU lifecycle owner 在缺少 canonical claim event 时 fail closed；
- 新增 claimed/released block telemetry 和机制单元测试。

## 完整性

- 8/8 trials、4/4 cells、2/2 reversed repeats 完整；
- current arm 的 claimed blocks 恒为 0；
- on-time claim 每个 trial claim/release 128 blocks；
- late claim 的 claimed/released blocks 恒为 0；
- 原始 queue wait 全部跨过 20 ms TTL；
- raw trials 离线汇总与保存的 summary/decision 一致；
- 7 项 result manifest、8 项 source manifest 和配置 SHA-256 全部通过；
- 项目测试 173/173、adapter 测试 6/6、block-pool TTL 测试 23/23 通过。

配置 SHA-256：`9b9cf37efe72dbe2b528dfc58eb41b4e1c539de8d4914edc2caf58263fcfb182`。

## Fallacy Scan

| 风险 | 状态 | 处理 |
|---|---|---|
| 两次重复与受控压力 | CAUTION | 仅将结果用于机制门控，不形成线上效果量结论。 |
| v1 压力不足 | CONTROLLED | 保留为诊断记录，v2 使用预先明确的顺序可驱逐压力。 |
| 硬容量混杂 | CONTROLLED | pollution cache 可驱逐，claim arm 无需额外同时驻留容量。 |
| Late request 获得额外保护 | CONTROLLED | late 两次 trial 均为 zero-claim，且缓存结果与 current arm 相同。 |
| 策略选择混入机制收益 | CONTROLLED | E1j 固定 selected object，并排除 conditional policy 与 CPU offload。 |
| 外推到线上服务 | CAUTION | 仍需多 workflow、真实到达分布和并发 A/B。 |

## 下一门控

下一步执行冻结 workflow A/B，首要比较 `per-tool value + current expiry` 和
`per-tool value + arrival claim`：

1. 使用 E1i-1 的 9 个模板与 pair 内冻结 continuation branch；
2. 每个 arm 两个反向顺序重复，共 36 个物理 trials；
3. 主指标为 paired mean JCT 与 throughput，次指标为 cached/recomputed tokens、TTFT、
   claimed/released blocks、forced/expired blocks 和 P95 guardrail；
4. 要求 on-time selected continuation 的 claim/release 可审计，late/terminal 对象保持
   zero-claim，final active protections 为 0；
5. 只有工作流层面的 JCT/token headroom 超过噪声，才进入 conditional 增量实验。

conditional 增量实验需要在开发集上加入 action-reliability gate：当 continuation branch
后验不确定、候选对象排序接近或 conditional 与强 per-tool baseline 冲突时，回退到
per-tool value。E1h/E1i 的冻结 holdout 不参与门限选择，`workflow-0067` 保留为失败反例。
