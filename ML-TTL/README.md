# ML-TTL 条件任务属性与 TTL 决策收益实验

这个项目研究一个问题：系统能否识别同名工具中条件 TTL 具有正决策价值的请求，
选择性启用 ML-TTL，并在信息不足时回退到论文 per-tool ECDF。

## 目录

```text
ML-TTL/
├── src/ml_ttl/              # E0 与 E1 的核心实现
├── tests/                   # 单元测试和实验不变量测试
├── experiments/e0a/         # 冻结 probe 的运行入口
├── experiments/e0b/         # E0b 入口与预注册配置
├── experiments/e0c/         # 真实本地 search 与选择性门控
├── experiments/e1/          # SWE-Bench 审计、pilot 与 main 配置
├── experiments/e1c/         # 单张 4090 的真实 trace 采集入口
├── docs/e0a/                # E0a 冻结记录
├── docs/e0b/                # E0b 实验协议
├── docs/e0c/                # E0c 协议、冻结记录与验证
├── docs/e1/                 # E1 协议与 canonical trace schema
├── data/e1/                 # SWE-Bench 实测 raw trace staging
├── results/e0a/             # 已完成 E0a 结果
├── results/e0b/             # E0b 每次运行的独立产物目录
├── results/e0c/             # E0c 真实 search 结果
├── results/e1/              # E1 审计和预测结果
└── results/e1c/             # E1c 采集审计、环境和哈希
```

E0b 每次运行会生成 `config/`、`raw/`、`summary/`、`report/`、`hashes/`、
`logs/` 和 `env/`，已有 run ID 不会被覆盖。

## 固定对比条件

- 所有样本使用同一个工具名 `database_query`；
- 两种方法使用完全相同的训练、验证和测试事件；
- 两种方法共享同一组候选 TTL；
- 两种方法共享论文效用：`200 * I(duration <= TTL) - TTL`；
- 原论文方法只使用该工具的总体耗时 ECDF；
- ML 使用一棵一层条件生存树，根据观测任务属性选择叶节点 ECDF。

E0a 使用清晰二元属性完成存在性验证。E0b 固定总体平均耗时，扫描任务属性翻转
概率、快慢分布均值比、duration CV、训练样本量和命中收益，定位 ML 收益边界。

E0c 使用实际本地 `rg` 操作与确定性 corpus，比较 per-tool ECDF、ungated conditional
TTL、策略级 permutation gate 和 oracle headroom。v2 达到
`READY_FOR_SEALED_STAGE_A`。随后 s00-s02 Stage-A 已完成：oracle headroom 为 8.519%，
validation 策略未越过 permutation gate，系统回退 ECDF；绕过门控的 post-hoc test
候选为 `-29.6296 ms/event`。当前状态为 `HOLD_AND_DIAGNOSE`，暂停后续 shard 采集。

E1 固定使用 SWE-Bench Verified。它先审计本地 trace 的时长来源，再用现有合成
replay 校准任务静态特征的负对照，最后在服务器实测 inter-request gap 上执行预测
gate。v2 使用两阶段 program-trajectory permutation、train+validation refit 和
repo→program hierarchical bootstrap。

## 运行

在当前目录创建独立环境：

```bash
uv venv --python 3.12
```

运行全部单元测试：

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

复现冻结的 E0a：

```bash
.venv/bin/python experiments/e0a/run.py \
  --output results/e0a/ttl_ml_value_probe_reproduced.json
```

运行 E0b smoke：

```bash
.venv/bin/python experiments/e0b/run.py \
  --config experiments/e0b/configs/smoke.json \
  --output-root results/e0b
```

运行 E0b 正式实验：

```bash
.venv/bin/python experiments/e0b/run.py \
  --config experiments/e0b/configs/main.json \
  --output-root results/e0b
```

复现 E0c smoke：

```bash
.venv/bin/python experiments/e0c/run.py \
  --config experiments/e0c/configs/smoke.json \
  --output-root results/e0c
```

E0c v1 失败诊断和 v2 修订均保留。复现已冻结的独立 corpus v2：

```bash
.venv/bin/python experiments/e0c/run.py \
  --config experiments/e0c/configs/main_v2.json \
  --output-root results/e0c
```

运行 E1 数据源审计：

```bash
.venv/bin/python experiments/e1/audit.py \
  --config experiments/e1/configs/audit.json \
  --output-root results/e1
```

运行 SWE-Bench replay 负对照：

```bash
.venv/bin/python experiments/e1/run.py \
  --config experiments/e1/configs/replay_pilot_v2.json \
  --output-root results/e1
```

`replay_pilot.json` 和对应结果保留为冻结的 v1 失败诊断，不再作为默认入口。

运行 E1c 单任务只读预检：

```bash
.venv/bin/python experiments/e1c/collect.py
```

预检通过后，显式采集一条真实 SWE-Bench trace：

```bash
.venv/bin/python experiments/e1c/collect.py --execute
```

默认配置锁定单张 RTX 4090、1 worker、1 个任务、6 个 agent step 和硬超时。
原始 canary 的最终引用为
`e1c_20260728_canary_qwen3_8b_single_4090_step10_reaudit_v4`。pilot b0 v2 因
10/82 个 length/no-action responses 和 1 个 context failure 保持冻结失败；其中的
63 个 reuse gaps 不进入后续 promotion 或 v3 数据。

DGP v3 repair canary 已以 5 tasks、5 repos、50 valid actions、45 reuse gaps、0 invalid
actions、0 nonempty thinking 和 0 context failures 通过。默认 pilot 入口已经切换到三
个 v3 block，依次执行只读预检：

```bash
.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/pilot_b0_single_4090_v3.json

.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/pilot_b1_single_4090_v3.json

.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/pilot_b2_single_4090_v3.json
```

每个 block 预检得到 `passed=true` 后，对相同命令增加 `--execute`。前一 block 的
stage gate 和 manifest hash 全部通过后才能进入下一 block。README 不提供一键全量
采集命令；canary、pilot 与 main 按独立 run ID 和可恢复 block 冻结。v3 使用
`/no_think` 和 2k observation cap，它会改变后续动作分布，因此 v2/v3 trace 禁止
合并。详细协议见
[E1C_COLLECTION.md](docs/e1/E1C_COLLECTION.md)。

以下旧 E1 main 入口保留用于历史复现。当前 Stage-A 为 `HOLD_AND_DIAGNOSE`，不要继续
用它启动确认性分析或后续 shard：

```bash
.venv/bin/python experiments/e1/run.py \
  --config experiments/e1/configs/main.json \
    --output-root results/e1
```

复现已冻结的 s00-s02 选择性 Stage-A：

```bash
PYTHONPATH=src .venv/bin/python experiments/e1/stage_a.py \
  --config experiments/e1/configs/selective_stage_a_main_s00_s02_v1.json
```

冻结记录见 [SELECTIVE_STAGE_A_FREEZE.md](docs/e1/SELECTIVE_STAGE_A_FREEZE.md)，
统计解释与停止决策见
[SELECTIVE_STAGE_A_VALIDATION.md](docs/e1/SELECTIVE_STAGE_A_VALIDATION.md)。该分析只读
既有 trace，不依赖 Docker、GPU 或已清理的镜像。

E0/E1 离线脚本只使用 Python 标准库。E1c 另外依赖 Docker、Continuum vLLM、
mini-swe-agent、本地模型和 NVIDIA GPU。

Stage-A 诊断后的第一项本地 GPU 标定为 E1d。它不依赖 Docker，成对测量 Qwen3-8B
continuation prefix 的冷重算与 GPU cache 命中 TTFT。先执行只读预检：

```bash
/home/data/25_oyzx/continuum/continuum/bin/python \
  experiments/e1d/calibrate.py \
  --config experiments/e1d/configs/smoke_single_4090.json
```

预检通过后增加 `--execute` 运行 GPU smoke。协议和 claim boundary 见
[E1D_BENEFIT_CALIBRATION_PROTOCOL.md](docs/e1/E1D_BENEFIT_CALIBRATION_PROTOCOL.md)。
smoke 与冻结开发曲线均已通过；开发 run 的 48/48 配对为正，128--4096-token prefix
节省中位数为 5.18--398.83 ms。统计解释见
[E1D_BENEFIT_CALIBRATION_VALIDATION.md](docs/e1/E1D_BENEFIT_CALIBRATION_VALIDATION.md)。

E1e 使用 256-block 人工容量和 LRU residency-priority proxy 标定容量机会成本。机制
smoke 已通过：低压下无旁路损失，边界压力下 1024-token target benefit 为 90.83 ms、
victim cost 为 91.28 ms，过载下两者均被驱逐。协议与限制见
[E1E_CAPACITY_COST_VALIDATION.md](docs/e1/E1E_CAPACITY_COST_VALIDATION.md)。
物理 TTL pin 实现位于 `/home/data/25_oyzx/Agentrix/vllm`；E1e smoke 使用的
`/home/data/25_oyzx/continuum/vllm-continuum` 只承担 LRU proxy 测量。

E1f 已在正确的 current-vLLM 工作树上完成物理 TTL 价值选择 smoke。保护 high-value
continuation 后，概率异质场景的期望 TTFT 相对 LRU 降低 51.76 ms，概率与重算收益
排序冲突场景降低 39.09 ms；TTL 注册、protected-candidate skip、reuse 和零 forced
eviction 均由 block-pool telemetry 验证。结果与下一门控见
[E1F_PHYSICAL_TTL_VALUE_VALIDATION.md](docs/e1/E1F_PHYSICAL_TTL_VALUE_VALIDATION.md)。

E1g 使用 135 个受控三 Agent 本地 search workflow 验证决策时属性的信息价值。条件
模型相对 workflow hierarchical ECDF 的 Brier 降低 63.85%，utility 增加 4.06 ms/event
（95% CI `[1.61, 6.41]`），5/5 folds 为正，shuffle p=0.01。相对 probability-only
仅增加 0.18 ms/event，因此下一 holdout 会单独强化并门控 value-conflict 子集。完整
解释见 [E1G_FEATURE_VALUE_WORKFLOW_VALIDATION.md](docs/e1/E1G_FEATURE_VALUE_WORKFLOW_VALIDATION.md)。

E1h 冻结 holdout 已在新语料和 162 个结果驱动三 Agent workflow 上通过全部 13 项门控。
conditional Brier 相对 workflow hierarchical 降低 22.71%；conditional-value 相对
probability-only 增加 7.71 ms/event（95% CI `[5.45, 10.23]`），crossed value-conflict
子集增加 8.10 ms/event，shuffle p=0.01。相对 `per-tool ECDF + object value` 的事后
增益仅 0.62 ms/event，CI 跨零，因此下一物理 A/B 会将该强基线设为首要比较。完整解释
见 [E1H_WORKFLOW_HOLDOUT_VALIDATION.md](docs/e1/E1H_WORKFLOW_HOLDOUT_VALIDATION.md)。

E1i-0 已在 current-vLLM、Qwen3-8B 和单张 RTX 4090 上完成 18 个三 Agent 物理 TTL
workflow trials，14 项机制门控全部通过。两项 value policy 的 selected continuation
命中率均为 100%，forced/expired blocks 为 0；conditional 相对 per-tool value 少注册
12.5% blocks、少重算 27.9% continuation tokens。模板经过机制覆盖选择，性能数值仅作
下一低成本 pilot 的 headroom。验证见
[E1I_PHYSICAL_WORKFLOW_CANARY_VALIDATION.md](docs/e1/E1I_PHYSICAL_WORKFLOW_CANARY_VALIDATION.md)。

E1i-1 已完成 9 个分层模板、3 项策略、2 个反向重复，共 54 个真实 TTL 物理 trials。
v2 的全部完整性门通过；conditional 相对 per-tool value 的 mean JCT 增益为
`-4.39 ms`（`-0.50%`），90% CI 为 `[-1.61%, 0.17%]`，同时多重算 992 tokens，
因此停止扩大 conditional confirmatory A/B。Per-tool value 相对 LRU 有 `7.40 ms`
（`0.78%`）探索性 mean JCT 改善。36/36 个 selected continuation 在 TTL 内到达，
GPU queue wait 中位数仍为 283--331 ms，暴露 arrival 后 lease handoff 缺口。验证与
下一 E1j 门控见
[E1I_LOW_COST_PHYSICAL_PILOT_VALIDATION.md](docs/e1/E1I_LOW_COST_PHYSICAL_PILOT_VALIDATION.md)。

E1j 已修正并验证 arrival-to-admission lease handoff。v1 因自然缓存保留 2032/2048
tokens，只增加 16 cached tokens，被保留为压力不足诊断；v2 使用顺序可驱逐压力完成
8 个物理 trials，9 项机制门全部通过。对 5 ms 到达、20 ms TTL 且排队约 296 ms 的
continuation，arrival claim 增加 1040 cached tokens、减少 1040 computed tokens，median
JCT 降低 89.15 ms；35 ms late 请求保持 zero-claim。该结果允许进入 per-tool value 的
workflow A/B，conditional action error 继续单独门控。完整解释见
[E1J_ARRIVAL_CLAIM_VALIDATION.md](docs/e1/E1J_ARRIVAL_CLAIM_VALIDATION.md)。

E1j-1 已在 9 个冻结 workflow 上完成 36 个 per-tool value 物理 A/B trials。首轮 v1
发现并发 pressure 造成硬容量溢出，保留为失败诊断；v2 使用单序列顺序可驱逐压力，
12 项完整性门和 4 项性能门全部通过。Arrival claim 相对 current expiry 的 mean JCT
降低 55.60 ms（平均相对改善 6.21%，workflow-cluster 90% CI `[2.73%, 9.96%]`），
重算减少 11184 tokens，832 个 claimed blocks 全部 release，forced eviction 为 0。
状态推进到 conditional action-reliability gate。验证见
[E1J_WORKFLOW_AB_VALIDATION.md](docs/e1/E1J_WORKFLOW_AB_VALIDATION.md)。

E1k 已完成 conditional action-reliability gate 的开发选择与冻结 holdout。E1k-0 从
E1g out-of-fold development 选择 1.0 ms advantage threshold，但开发集没有 harmful
conflicts。E1k-1 在 162 个 E1h workflow 上触发 0 次 fallback，未捕获
`workflow-0067`，harmful-conflict recall 为 0%；gated 相对 per-tool gain 为
0.616 ms/event，95% CI `[-1.864, 2.932]`。状态为
`HOLD_OR_REDESIGN_CONDITIONAL_GATE`，暂停物理三臂 A/B。验证见
[E1K_CONDITIONAL_RELIABILITY_VALIDATION.md](docs/e1/E1K_CONDITIONAL_RELIABILITY_VALIDATION.md)。

## 判定

主指标为测试事件上的配对平均收益差：

```text
ML gain = mean(ML utility - ECDF utility)
```

实验的预设通过门槛包括：

- ML 收益差 95% 置信区间下界大于 10 ms/event；
- 相对条件 oracle 的 regret 至少降低 25%；
- Brier score 至少降低 10%；
- 至少 90% seeds 取得正收益并学出“小任务正 TTL、大任务零 TTL”；
- 属性打乱对照的绝对收益小于 2 ms/event，且置信区间包含 0。

通过只说明“任务属性包含可利用信息时，ML 存在离线决策收益空间”。真实 trace
收益、KV 驻留收益和端到端 JCT 仍需后续实验验证。

E0a 结果见
[ML_TTL_PROBE_REPORT_20260728.md](results/e0a/ML_TTL_PROBE_REPORT_20260728.md)，
冻结哈希见 [E0A_FREEZE.md](docs/e0a/E0A_FREEZE.md)。

完整研究问题、数学抽象与分层实验计划见
[RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)。E0b 的预注册设计见
[PROTOCOL.md](docs/e0b/PROTOCOL.md)。E1 的数据、模型和停止规则见
[E1 PROTOCOL.md](docs/e1/PROTOCOL.md)，v1 问题与 v2 复测解释见
[V2_EVALUATION.md](docs/e1/V2_EVALUATION.md)。
