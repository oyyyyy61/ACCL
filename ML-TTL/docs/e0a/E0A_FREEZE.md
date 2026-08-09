# E0a Freeze Record

## Scope

E0a 仅进行了机械迁移，实验逻辑、测试逻辑、结构化结果和报告内容均未修改。本记录中的 SHA256 为迁移前值；迁移后复核值与其逐项一致。

## Frozen Artifacts

| Artifact | Migrated path | Pre-migration SHA256 |
| --- | --- | --- |
| Source | `src/ml_ttl/e0a_probe.py` | `6ac2e125dc5e0aea726e94916fea61c3c82e934478cb95a251f575aa6c8a96a2` |
| Test | `tests/test_e0a_probe.py` | `9a0676fde331ccd307b302ab5f64fd60bde69074d029d6035692b52f159c5f35` |
| Structured result | `results/e0a/ttl_ml_value_probe_20260728.json` | `60756d03b9945cfead1feb6bacee54d9c3c36b51c92fe052fd72e0b142a89c62` |
| Report | `results/e0a/ML_TTL_PROBE_REPORT_20260728.md` | `9294c1f750994238b23c63aef464579f1c43ef49d57d5434aef6f787118cf856` |

## Isolation Rule

上述 E0a 路径和内容视为冻结产物。E0b 必须使用独立的源码、测试、配置和结果路径，不得覆盖或改写任何 E0a 产物。
