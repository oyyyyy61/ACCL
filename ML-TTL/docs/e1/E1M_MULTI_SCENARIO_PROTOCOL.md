# E1m Multi-Scenario Reliability Development

E1m 扩展 E1l 的可靠性开发数据。场景 A 使用冻结的 E1l-0 数据，场景 B、C、D 使用独立
corpus、query、workflow order 与 target seeds，并执行真实本地 `rg`。

每个场景包含 162 个三 Agent workflows。四个场景均需独立通过 E1l harmful/beneficial
conflict 覆盖门。后续可靠性模型的外层 OOF 以整个 scenario 为分组单位，验证对未见任务
条件的迁移能力。

该阶段只扩展离线开发数据，不产生 GPU JCT、throughput、physical KV 或 offload 结论。

若单场景覆盖门未全部通过，可保留全部场景进行明确标注的 exploratory scenario-held-out
分析。该分析的 `allow_freeze` 固定为 false，任何统计结果均不能解锁正式 holdout。
