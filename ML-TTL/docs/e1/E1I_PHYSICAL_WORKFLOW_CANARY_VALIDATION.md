# E1i-0 多 Agent 物理 TTL Canary 验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1i_physical_workflow_canary_validation_v1
- Source: `results/e1i/e1i_20260730_qwen3_8b_single_4090_physical_canary_v1`
- Overall Confidence: CONTROLLED PHYSICAL MECHANISM EVIDENCE

## 验证结论

E1i-0 在一张 RTX 4090、current-vLLM 和 Qwen3-8B 上完成 6 个三 Agent workflow
模板、3 项策略、共 18 个物理 trials。14 项冻结门控全部通过，状态为
`ADVANCE_TO_E1I_LOW_COST_PILOT`。总运行时间为 26.60 s，engine 的 21 次 prefix-cache
reset、最终 shutdown 和显存释放均成功。

真实 `rg` 重放的 54 个 Agent match counts 与 E1h raw events 完全一致。实时 workflow
分支产生 12 个 continuation objects；join、screen 和 race 均覆盖，3 个策略选择分歧模板
与 3 个选择相同模板全部执行。

## 物理机制结果

| 策略 | 注册 blocks | Protected skip | Selected hit | Unselected miss | Forced / expired |
|---|---:|---:|---:|---:|---:|
| LRU | 0 | 0 | N/A | 91.67% | 0 / 0 |
| Per-tool value | 768 | 2816 | 100% | 100% | 0 / 0 |
| Conditional value | 672 | 2496 | 100% | 100% | 0 / 0 |

两项 value policy 各选择 8 个对象。所有被选择且实际回归的 continuation 均同时报告
`continuum_continuation_was_pinned=true`、`continuum_prior_kv_outcome=reused` 和完整
prefix cached tokens。未选择且回归的对象全部接近全 miss。最终 active protections 为
0，说明 terminal lease 和 continuation lease 均由 trial reset 清理。

Conditional 选择累计注册 672 blocks，相对 per-tool value 的 768 blocks 减少 12.5%。
该差异来自 3 个 selection-divergent workflow 中对象长度和实际分支的不同选择，确认
E1h 策略分歧能够转化成不同的 GPU KV residency。

## 描述性性能信号

| 策略 | 重算 continuation tokens | Continuation TTFT median | Workflow wall median |
|---|---:|---:|---:|
| LRU | 12160 | 284.90 ms | 914.87 ms |
| Per-tool value | 5504 | 117.24 ms | 791.11 ms |
| Conditional value | 3968 | 66.19 ms | 778.37 ms |

Conditional 相对 per-tool value 少重算 1536 tokens，下降 27.9%；median TTFT 低
51.04 ms，workflow wall 低 12.74 ms。相对 LRU 少重算 8192 tokens，下降 67.4%。

这些数值来自经过机制覆盖选择的 6 个模板、每个策略一次运行，并使用 60 s canary
lease 和串行压力注入。它们只作为 E1i-1 的 headroom 信号，不作为 JCT 或吞吐量效应量。

## 分歧案例

- `e1h-workflow-0000`：screen 的两个实际 continuation 为 Agent 0/1。Conditional 保护
  0/1 并全部命中；per-tool 保护 1/2，其中 Agent 2 terminal，Agent 0 重算；
- `e1h-workflow-0018`：race winner 为 Agent 2。Conditional 保护 Agent 2 并命中，
  per-tool 保护 terminal Agent 0，winner 全量重算；
- `e1h-workflow-0039`：join 的三个 Agent 全部回归。两项策略各保护两个不同 Agent，
  均产生两个命中和一个重算。

这三例证明策略 action divergence、terminal 浪费和 winner 选择会进入实际 cache 行为。

## 复现与完整性

- 配置 SHA-256：`92fd4fc85d3b9c924ec8665a213dda25f99f47d49234d4694e92beee32d428e1`；
- 7 个结果内容文件和 11 个运行时 source/input 文件全部通过 manifest 校验；
- 从 18 条 raw trials 重算 summary 和 decision，与保存结果完全一致；
- ML-TTL 项目测试 166/166 通过；current adapter/TTL 测试 31/31 通过；block-pool TTL
  测试 20/20 通过；
- 沙箱内 GPU reset e2e 因设备不可见无法启动；正式 canary 的 21 次 runtime reset 全部成功；
- 完成后 RTX 4090 为 505 MiB、0% utilization，无残留 engine。

## Fallacy Scan

- Coverage: 11/11 checked

| 类型 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | 6 个覆盖模板的 aggregate 会掩盖 topology 与选择分歧差异。 |
| Ecological fallacy | CAUTION | 对象 TTFT 和 canary wall time 无法直接外推线上 workflow JCT。 |
| Berkson's paradox | CAUTION | 模板按机制覆盖和已知策略分歧选取，性能样本存在明确选择偏差。 |
| Collider bias | NOTE | terminal 和未命中 continuation 均保留，没有按 cache hit 筛选。 |
| Base-rate neglect | CAUTION | 6 个模板的 continuation rate 不代表线上多 Agent 到达率。 |
| Regression to the mean | CAUTION | 每个 policy/template 只有一次物理运行。 |
| Survivorship bias | NOTE | terminal Agent 的注册和容量占用进入 telemetry，全部 workflow 完成。 |
| Look-elsewhere effect | NOTE | 14 项机制门控在 GPU 运行前冻结。 |
| Garden of forking paths | NOTE | workflow、策略、顺序、压力、TTL 映射和哈希均在运行前冻结。 |
| Correlation != causation | NOTE | TTL protection 为受控物理干预，局部 residency 和 hit effect 可作因果解释。 |
| Reverse causality | NOTE | 策略选择和 lease 在工具结果及 continuation 到达前提交。 |

## 下一门控

E1i-1 使用 30--50 个独立冻结 workflow 做低成本性能 pilot：

1. 取消 60 s 映射，恢复策略输出的真实 TTL；
2. 工具调用与背景 GPU 压力并行，让 continuation 在预测 TTL 内到达 scheduler；
3. 使用 ABBA/循环顺序和至少两个重复，比较 LRU、per-tool value、conditional value；
4. primary comparison 为 conditional value 相对 per-tool value 的配对 workflow JCT；
5. 同时门控 policy divergence、recomputed tokens、TTFT、throughput、KV blocks 和决策开销；
6. 若策略分歧低于 10%、没有减少重算，或 JCT 乐观上界低于 1%，停止扩大 ML 路线。

E1i-0 已解决物理动作正确性风险，E1i-1 才承担性能有效性筛查。
