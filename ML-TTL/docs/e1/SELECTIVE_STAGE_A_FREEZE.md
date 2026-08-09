# E1 选择性 ML-TTL Stage-A 冻结记录

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: experiment preregistration
- Origin Date: 2026-07-29
- Verification Status: FROZEN_BEFORE_S00_S02_UNSEAL
- Scientific Decision: false

## 冻结边界

本记录在读取 s00-retry1、s01、s02 的 continuation duration 与 action profile 关联前
生成。已知信息限于采集完成状态、trace 完整性 gate、任务/事件计数和采集配置中的
预定 split。三个 shard 的 canonical duration、profile 分布和任何 TTL utility 尚未进入
方法开发。

pilot 开发历史完整保留：

- dev v1 产生机械零策略；
- 明示有限参数扫描用于识别可表达的 TTL 网格与非退化收益上下文；
- dev v2 的 validation policy gain 为 16.6667 ms/event，低于置换 q95 20.2083；
- dev v2 未激活选择性策略，oracle headroom 为 5.523%；
- 上述开发自由度必须在论文中披露。

## 冻结方法

- Baseline: Continuum per-tool ECDF，`history_threshold=100`，全局和指数冷启动回退。
- Conditional model: `family:scope` 层次经验 CDF，prior strength 20。
- Support: train >=8 events；validation >=3 events 且 >=2 programs。
- Primary context: `B=1000 ms`，低压成本 1.0，高压成本 2.0，高压定义为 departure
  时其他活跃请求数 >=2。
- TTL candidates: 0, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000,
  2000, 5000, 10000, 30000 ms。
- Selection: validation 正 profile 的覆盖加权策略增益严格超过校准置换 q95。
- Statistics: 499 calibration permutations、999 disjoint evaluation permutations、
  2000 program bootstrap resamples。
- Gate: oracle >=5%、gain >0、p<=0.10、null activation<=0.10、HABS degradation
  <=10%、coverage>=5%。
- Decision is non-binding and `scientific_decision=false`。

## 冻结输入

| Artifact | SHA-256 |
|---|---|
| s00-retry1 manifest | `6b899ddd8b2c67242bbb126e0fbd21a4ea1aeb2c4c53aa0b8f504dfa69903692` |
| s01 manifest | `136513911364b7e9e060f5a1358f3c5988e16b88ff1178e0ec626e8673cbd84f` |
| s02 manifest | `0a1844a6e11d371d64755516ccc942ef0e92c64ecccf204672991df2de65b59d` |
| s00-retry1 collection config | `218a5518783796ab6cadd0c54d3414afc842848ba9098e5f49ce331e766793fd` |
| s01 collection config | `b550dc5cd6f76103abe613e4191654a31d563770a3d32a60a43bfa07c14fa382` |
| s02 collection config | `0ffc9bcfe118442bf94bb933aaf136a5ada5a510bf0e86ec93d114f0c0325508` |
| pilot dev v2 result manifest | `374e0574230a3e85752a0ed61a7948c0abb3793bd8fa80a1fccba7994f482e87` |

## 冻结实现

| Artifact | SHA-256 |
|---|---|
| `selective_stage_a_main_s00_s02_v1.json` | `e182c47529d7c8b36a28ea9e1088156a540b439133d582d05100599b397a49cc` |
| `src/ml_ttl/e1_action_features.py` | `596210c2fa62f0f1cab582c8983ed7ea12fba9eb145d3c5b5dc7d7b95531285b` |
| `src/ml_ttl/e1_selective_stage_a.py` | `a97e1a100c6976f36d18529bda325981fba163335e5d7897f19d178cacfed431` |
| `experiments/e1/stage_a.py` | `828041e8b5c72bdc54b02a9eefa2753a0585d659ec7efdcf98587193c6499e67` |
| `tests/test_e1_action_features.py` | `f24f6c30292040ad04d3025af2855430415ff05c88cb468f00f07c4146b083cf` |
| `tests/test_e1_selective_stage_a.py` | `e6896a9b98e19c2f447559792659acc8dbdf2c328c65146def53e17083ae2527` |
| `docs/e1/SELECTIVE_STAGE_A_PROTOCOL.md` | `fd7c89e2a36e44d8664e76d4e6741fdf64820a79b256ab2a61402e57047f41d7` |

dev v2 后只增加了 collection-config SHA-256 fail-closed 校验、冻结配置测试和本冻结
记录的归档入口；TTL 模型、效用、解析、置换、bootstrap 与 gate 逻辑未变化。

## 唯一执行命令

```bash
PYTHONPATH=src .venv/bin/python experiments/e1/stage_a.py \
  --config experiments/e1/configs/selective_stage_a_main_s00_s02_v1.json
```

该命令只读现有 trace 并写入全新 `results/e1_stage_a/` 目录，不访问 Docker、不加载
GPU、不拉取镜像。若命令因实现错误失败，保留失败目录；任何科学逻辑修改都会使本次
s00-s02 解封转为开发用途。
