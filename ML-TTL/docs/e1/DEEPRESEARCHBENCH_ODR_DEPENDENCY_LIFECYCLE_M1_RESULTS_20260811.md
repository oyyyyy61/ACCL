# DeepResearch-Bench ODR Lease Lifecycle M1 结果（2026-08-11）

## 1. 实验问题

M1 只回答一个开发问题：在冻结 v5 victim ranking、即时 deficit release
budget、adaptive headroom 上限、工作流、到达轨迹、模型和 c512 KV 压力后，
加入事件驱动的 lease lifecycle 更新，能否减少过期保护并改善端到端系统效用。

论文主线保持不变：ACCL 利用在线 workflow criticality，以有界的低价值重算换取
关键 continuation KV 的保护，并通过 failure-inclusive mean/P95 JCT、throughput、
SLO goodput 和 GPU 成本判断系统收益。

## 2. 唯一处理变量

当前 frozen v5 ACCL 在 supervisor 第一次 fanout 完成后，立即将后续
continuation lease 标记为 `confirmed_pending`。M1 lifecycle arm 只改动这段状态时序：

1. fanout 尚未闭合时，lease 保持 `critical_pending`；
2. fan-in 闭合、下一次 child request 即将提交时，提升为 `confirmed_pending`；
3. child admission 后沿用原有 consume/release 路径。

以下内容在两臂间完全相同：

- v5 expected-loss ranking；
- 使当前 admission flip 成立的基础 release subset；
- 最多 1 个 lease、128 blocks 的 adaptive headroom；
- lease TTL、模型、请求 token cap、workflow deadline 和 SLO；
- 24 个任务、三波到达轨迹、冻结 evidence 与 c512 压力；
- fresh-server cell 合约和 failure-inclusive 统计口径。

这项处理不引入年龄阈值、score decay、新 selector 或额外 release budget。

## 3. 执行设计与有效性

M1 使用两个反序 repeat block，共四个独立 GPU cell：

| Repeat block | Cell order | 每臂 workflow 数 |
|---|---|---:|
| M1A | current -> lifecycle | 24 |
| M1B | lifecycle -> current | 24 |

四个 cell 均得到 `BASELINE_CELL_VALID`。current arm 没有 lifecycle 事件，原有
`supervisor_continuation` 路径保持不变。lifecycle arm 在 M1A 记录 24 次 defer 和
22 次 join-ready promotion，在 M1B 记录 23 次 defer 和 22 次 promotion，因此处理变量
确实进入了实际运行路径。

## 4. 端点结果

下表汇总两个 matched repeat block。delta 表示 lifecycle 相对 current 的变化。

| Failure-inclusive endpoint | Frozen v5 current | Lifecycle | Delta |
|---|---:|---:|---:|
| Valid completed workflows | 47 / 48 | 43 / 48 | -4 workflows |
| Failed workflows | 0 | 1 | +1 |
| Timed-out workflows | 0 | 3 | +3 |
| Truncated workflows | 1 | 1 | 0 |
| Mean JCT | 128.263 s | 139.032 s | +8.40% |
| P95 JCT | 163.553 s | 179.999 s | +10.06% |
| Throughput | 0.032717 wf/s | 0.029667 wf/s | -9.32% |
| SLO-good workflows | 8 | 3 | -5 workflows |
| SLO goodput | 0.005569 wf/s | 0.002070 wf/s | -62.83% |
| Admission-wait P95 | 15.391 s | 15.544 s | +1.00% |
| Actual victim generations | 322 | 335 | +4.04% |
| Reclaimed blocks | 20,772 | 22,247 | +7.10% |

两个 block 的 mean JCT、P95、throughput 和 SLO goodput 方向均不利于 lifecycle。
admission-wait P95 一次改善、一次退化，合并后接近持平。

配对 two-block bootstrap 仅用于描述这两个运行块：mean JCT delta 区间为
`[+4.22%, +12.82%]`，P95 为 `[+8.75%, +19.65%]`，throughput 为
`[-11.37%, -7.24%]`，SLO goodput 为 `[-75.75%, -49.35%]`。只有两个 repeat
block，以上区间不承担投稿级总体推断。

### 4.1 分 block 结果

| Block / arm | 完成情况 | Mean JCT | P95 JCT | Throughput | SLO goodput |
|---|---:|---:|---:|---:|---:|
| M1A current | 23 complete, 1 truncated | 124.577 s | 149.362 s | 0.032358 | 0.005627 |
| M1A lifecycle | 22 complete, 1 timeout, 1 truncated | 140.548 s | 178.362 s | 0.030017 | 0.001364 |
| M1B current | 24 complete | 131.948 s | 164.672 s | 0.033069 | 0.005511 |
| M1B lifecycle | 21 complete, 1 failed, 2 timeout | 137.516 s | 179.999 s | 0.029310 | 0.002791 |

反序后端点方向没有翻转，因此 cell order 无法解释本轮主要差异。

## 5. 机制与资源链

| Mechanism / resource metric | Frozen v5 current | Lifecycle | Lifecycle delta |
|---|---:|---:|---:|
| Retained block-ms | 107.043 M | 106.045 M | -0.93% |
| Eviction-conditioned recompute tokens | 239,119 | 245,890 | +2.83% |
| Eviction-conditioned recompute requests | 190 | 196 | +3.16% |
| Mean TTFT | 4.291 s | 4.579 s | +6.71% |
| Weighted TPOT | 28.821 ms | 30.856 ms | +7.06% |
| Active-sequence occupancy | 0.6730 | 0.6994 | +3.93% |
| Batch-token occupancy | 0.000954 | 0.001011 | +5.97% |
| GPU-equivalent seconds/workflow | 27.158 s | 27.884 s | +2.67% |
| Mean GPU utilization | 90.06% | 91.68% | +1.80% |

状态更新只减少约 1.0 M block-ms，降幅不足 1%。与此同时，重算、TTFT、TPOT
和 GPU seconds/workflow 上升。更高的 active/batch occupancy 与更长的请求存活和
拥塞同时出现，未转化为更高服务率。

一个局部信号值得保留：`kv_blocked` admission 数从 16 降至 10，P95 从约
39.29 s 降至 8.67 s。这个局部缓解没有传导到总体 admission P95；总体值在两个
block 中一升一降，completion、JCT、throughput 和 goodput 同步走弱。

## 6. Lifecycle 是否改变了关键缓存命运

lifecycle arm 将 fanout lease 的 promotion 延后了约 20.5--85.2 秒，但 supervisor
turn-2 之前的实际 KV 驱逐比例几乎没有变化：

| Block | Current 已驱逐 | Lifecycle 已驱逐 |
|---|---:|---:|
| M1A | 21 / 24 | 21 / 24 |
| M1B | 21 / 24 | 20 / 23 |

因此，状态标签变化没有形成可见的 fan-in cache-hit 增益。lifecycle control-post
确认延迟在 44 个已 promotion 事件中的均值约 90.8 ms、中位数约 13.2 ms，量级也
无法单独解释 10.8 秒的 pooled mean-JCT 差值。

这轮处理选中的 fanout continuation 具有较长等待窗口，但未来消费者依然确定存在。
等待时间较长并不等价于未来复用价值已经消失。M1 因而说明，统一弱化 open-fanout
保护会释放更多 blocks 和触发更多重算，却没有识别出真正失去消费者的 stale lease。

## 7. 异常与敏感性边界

M1B lifecycle 的 `deepresearchbench-en-068` 在 `write_research_brief` 达到
`completion_tokens=1024`，产生一次 `LengthFinishReasonError`；该请求 prompt 为
612 tokens，实际 wall time 约 39.1 秒。其余三个 lifecycle 非完成 workflow 为真实
180 秒 deadline timeout。

若仅将这一次 cap failure 的 failure-inclusive 180 秒插补替换成已观察到的 39.1 秒，
M1B lifecycle mean JCT 可从 137.516 秒降至约 131.643 秒，与 M1B current 基本持平；
pooled lifecycle mean JCT 约为 136.096 秒，仍比 current 高约 6.1%。该替换没有补齐
后续缺失请求，也不会消除两个 timeout 对 P95、throughput 和 goodput 的影响。

lifecycle arm 有四个非完成 workflow 缺少请求级 token telemetry，因此 observed
all-computed、critical/off-critical token 总量只作描述，不用于硬性结论。端点的
workflow outcome、deadline 和 failure-inclusive 计入保持完整。

## 8. 结论与主线决策

M1 不支持推广这版 dependency lifecycle 处理。原因同时来自两层证据：

1. 机制层：retained block-ms 只下降 0.93%，fan-in 实际驱逐比例基本不变，目标中的
   stale-retention 对比没有形成；
2. 系统层：两个反序 block 的 mean/P95 JCT、throughput 和 SLO goodput 均走弱，
   TPOT、重算和 GPU seconds/workflow 上升。

当前 frozen v5 ACCL 继续作为论文主实验 arm，ranking 和 release budget 维持冻结。
M1 可以作为有价值的 lifecycle ablation：它说明仅延迟 critical-state promotion
无法解决 lease 过期占用，并显示对确定会复用的 continuation 放松保护会增加尾延迟风险。
该结果不改变此前 ACCL 相对 fixed retention、Continuum reproduction 和
criticality-blind treatment 的主线证据。

## 9. 下一步有界工作

后续仍聚焦 lease lifecycle，只回答三个上游问题：

1. **哪一类 lease 真正失去未来消费者？** 对 M1 压力事件中的 resident lease 做
   consumer-set census，区分“等待较久但仍有确定消费者”和“终止、取消、失败或分支
   收敛后 consumer-set 为空”。
2. **哪个 workflow 事件能够证明价值下降？** 只采用 terminality、branch cancellation、
   downstream failure 或 consumer-set 归零等拓扑事件，避免引入任意年龄阈值。
3. **物理释放能否转化为系统收益？** 下一候选必须先在离线 replay 中同时产生
   stale retained block-ms 下降、fan-in hit 不下降、critical recompute 不增加的处理对比。

离线 census/replay 通过后，只运行一组相同 c512、相同 trace 的 AB/BA GPU 开发块，
仍比较 frozen v5 current 与同 ranking、同 release budget 的 event-driven lifecycle。
若自然 stale exposure 为零，停止继续修改 policy，并将资源转回论文基线补全与主结果复核。

## 10. Artifacts

- Summary:
  `results/e1u/deepresearchbench_odr_dependency_lifecycle_result_c512_m1_v1_20260811.json`
  (SHA-256
  `9349c68a47ef76fdb2851ef673259153a8cf9c1e80ff05265d495080303a3a75`)
- Manifest:
  `results/e1u/deepresearchbench_odr_dependency_lifecycle_manifest_c512_m1_v1_20260811.json`
  (SHA-256
  `daea3b0fe790e7ba4696580448e7506a12464f8311388ed14c8724264dcb22c6`)
- Raw cells:
  `results/e1u_deepresearchbench_odr_dependency_lifecycle_c512_m1_v1_20260811/`
- Runner:
  `tools/deepresearchbench_run_dependency_lifecycle_m1_20260811.sh`
- Matrix builder:
  `src/ml_ttl/deepresearchbench_odr_dependency_lifecycle_m1.py`
- Lifecycle summary adapter:
  `src/ml_ttl/deepresearchbench_odr_dependency_lifecycle_summary.py`
