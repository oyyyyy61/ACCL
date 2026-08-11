# ML-TTL / ACCL 实验层

更新时间：2026-08-11

`ML-TTL` 是 ACCL 的 workload、实验编排、结果汇总与证据管理层。目录名保留了项目早期
“条件任务属性驱动 TTL”阶段的名称；当前主线已经推进到过载、多 workflow 场景下的
dependency-aware KV-cache lease 与 pressure victim selection。

新服务器的安装、CUDA/vLLM 环境和完整 runner 命令以仓库根目录
[README](../README.md) 为准。本文档负责解释研究主线、当前实验状态和新 Codex 对话应如何
接续。

## 1. 当前研究问题

在显存压力导致新请求无法 admission 时，ACCL 需要决定释放哪些 lease。当前机制使用
workflow 依赖、continuation 状态、critical-path weight、可回收 blocks 和估计重算代价，
尝试保护未来关键路径，并优先牺牲低价值或未来不会继续使用的缓存。

论文主端点为：

- failure-inclusive mean JCT；
- P95 JCT；
- workflow throughput；
- SLO goodput；
- timeout、failure、truncation 和 OOM。

资源与机制指标包括 computed tokens、continuation recomputation、compute amplification、
GPU-equivalent seconds、energy、victim identity、reclaimed blocks 和 admission wait。额外重算
可以作为保护关键路径的成本；是否形成系统收益由端到端指标和失败率共同判断。

## 2. 代码边界

```text
ML-TTL/
├── src/ml_ttl/       workflow、实验协议、summary 和 control middleware
├── tools/            fresh-server GPU runners 与冻结 MCP 服务
├── configs/runtime/  从当前源码生成的可移植 runtime manifests
├── data/e1u/         冻结 arrival trace、任务选择和紧凑 evidence snapshot
├── results/e1u/      已完成实验的紧凑历史证据
├── docs/e1/          协议、验证、诊断和 claim boundary
├── tests/            协议、不变量、汇总和 evidence-integrity 测试
└── experiments/      E0/E1 早期阶段的历史入口
```

相邻目录的职责：

| 路径 | 当前职责 |
|---|---|
| `../offload/` | ACCL/Continuum scheduler adapter、lease 选择与 action telemetry |
| `../third_party/vllm/` | 带 hard-lease API 的定制 vLLM 源码快照 |
| `../third_party/open_deep_research/` | 冻结的 Open Deep Research workflow 源码 |
| `../datasets/` | DeepResearchBench、AgencyBench 等输入数据 |
| `../runs/` | 新实验 raw 输出，默认不进入 Git |

## 3. 当前证据状态

| 实验族 | 角色 | 当前结论 |
|---|---|---|
| P4aa | 3-arm、3 matched blocks 的系统矩阵 | 在冻结 workload 上支持 throughput 与 SLO-goodput 的限定场景收益；mean/P95 JCT 的区间跨 0 |
| P4ab | 更强 adaptive Continuum 与 aware/blind 边界 | 未获得稳定端点收益；正式 action 中缺少 victim-identity contrast |
| P4ad E1-E4 | capacity-matched 选择器分解 | E2 观察到受控 victim tuple 差异；E3/E4 缺少可替代 tuple，只支持组件级结论 |
| P4ae | 5-arm、25-cell confirmatory matrix | 执行完整；当前 ACCL 对 adaptive Continuum 明显不利，形成正式负向边界 |
| DRB D1 | DeepResearchBench 集成 canary | 验证压力、action 和 victim telemetry；端点受 workflow/tool drift 混杂 |
| DRB F1 | ranked-overlimit controller development | 负向开发结果，未进入正式性能主张 |
| DRB D2 | 修复共同 workflow 协议后的 3-arm development | 单重复点估计中 ACCL 相对 blind/Continuum 改善 JCT，同时展示计算成本转移；无运行间 CI |
| DRB H1 v2 | 24 个 disjoint tasks、4-arm prospective block | 四个 cell 均有效；ACCL 对 blind/Continuum 未获得端到端优势，是当前 policy 的正式外部有效性负向边界 |
| DRB H2 | 同一 24-task trace 的 blind-to-aware order reversal | H1 的 throughput 缺口在反序后消失，mean JCT 仍高 5.32%；揭示顺序敏感性和残余服务成本 |
| DRB L1 | guarded optional-headroom development | 限制 optional extra 后完成数和吞吐下降；单重复负向开发结果，不进入 frozen v5 |
| DRB M1 | dependency-lifecycle AB/BA development | 处理路径充分暴露，两个反序 block 的 JCT、throughput、goodput 均退化；该 lifecycle 处理已否决 |

P4ae 中，ACCL 相对 capacity-matched blind 的 mean JCT 降低 2.77%、SLO goodput 提高
21.68%，两个 95% CI 均跨 0；相对 adaptive Continuum 的 mean JCT 高 21.15%、throughput
低 44.74%，不利区间排除 0。D2 的单重复点估计显示 ACCL 相对 blind 的 mean/P95 JCT
降低 7.93%/9.98%，同时总 computed tokens 增加 4.17%、critical-path recomputation 降低
10.66%。这些开发点估计没有运行间 CI。

H1 中，ACCL 相对 blind 的 mean JCT 高 14.02%、throughput 低 35.21%；相对 adaptive
Continuum 的 mean JCT 高 0.25%、throughput 低 15.52%。H2 反转 aware/blind 顺序后，
ACCL 相对 blind 的 mean JCT 仍高 5.32%，throughput 转为高 5.26%，SLO goodput 持平。
这组结果将 H1 的强吞吐负向结论降为顺序敏感性边界，同时保留 mean-JCT 方向持续不利的事实。

L1 将 optional headroom extra 限制到 off-critical、non-confirmed lease，完成数从 current
v5 的 19/24 降至 15/24，mean JCT 高 4.00%，throughput 低 20.67%。M1 将 supervisor
fanout 的 `confirmed_pending` promotion 延迟到 fan-in 闭合；两个 AB/BA block 合并后 mean
JCT 高 8.40%、throughput 低 9.32%、SLO goodput 低 62.83%。这两项开发处理均已完成且未被
采用，frozen v5 ranking 与 release budget 保持为当前参考。

下一步先对现有压力事件做 consumer-set census 和离线 replay，只寻找因 terminal、cancel、
failure 或 consumer-set 归零而真正失去未来消费者的 lease。只有 replay 同时显示 stale
retained block-ms 下降、fan-in hit 不下降、critical recompute 不增加，才进入新 GPU AB/BA。

完整数值、置信强度和限制见根目录 README 的
[Provenance and evidence boundary](../README.md#provenance-and-evidence-boundary)，以及
[DeepResearchBench 结果记录](docs/e1/DEEPRESEARCHBENCH_ODR_CANARY_RESULTS_20260810.md)。

H1、H2 和 L1 各只有一个 repeat block。summary 中退化到点估计的 bootstrap 分位数不代表
运行间 95% CI。M1 只有两个反序 block，其区间只描述这两个 block。各组 token telemetry
均存在 terminal-request 缺失，因此 token 差异只能作描述性观测。

DeepResearchBench query 来自仓库中固定版本的真实公开输入。H1 使用的 96 张 evidence card
是本地编写并冻结的 systems fixture，所以该实验只支持系统服务行为结论，不支持官方 RACE、
FACT、答案质量或完整 benchmark 分数声明。

## 4. 证据文件的用途

三类文件需要分开使用：

1. `configs/runtime/*.json` 描述当前 checkout 的源码和可执行矩阵。新实验必须使用这里的
   manifest。
2. `results/e1u/*.json` 保存历史正式结果、失败诊断和原始 provenance。不要覆盖或重新格式化。
3. `runs/<matrix>/` 保存新执行的 cell、日志、请求级 telemetry 和 summary。该目录默认被
   Git 忽略。

Git 中包含继续实验所需的源码、测试、冻结 workload、portable manifests 和 compact
summaries。多 GB raw traces、模型权重、虚拟环境、编译扩展和旧 GPU 日志没有打包。缺少旧
raw 数据会限制逐请求复盘和历史 summary 的重新聚合，不影响从头运行新矩阵。

## 5. 新服务器初始化

从仓库根目录执行：

```bash
cp .env.example .env
# 在 .env 中设置 ACCL_MODEL_PATH
set -a
source .env
set +a

./scripts/setup.sh
./scripts/test_mainline.sh
./scripts/preflight.sh
```

`test_mainline.sh` 是无空闲 GPU 时也可运行的 source/conformance gate。当前提交的干净克隆
应通过 216 项聚焦测试，并重新验证 formal evidence snapshot。`preflight.sh` 额外检查 GPU、
Qwen3-8B、Torch/CUDA、定制 vLLM extension、hard-lease API 和全部 runtime manifest。

模型权重仍需单独准备。冻结环境使用 Qwen3-8B、单张 24 GB RTX 4090、Python 3.12、
PyTorch `2.11.0+cu130` 和 CUDA runtime `13.0`。换用其他 GPU、CUDA、模型版本、KV 容量或
输出上限会形成新的实验配置。

## 6. 当前 runner

下列命令用于复现已完成矩阵或执行明确批准的新重复。H1、H2、L1 和 M1 均已完成，直接追加
重复不属于当前默认研究动作。每个 runner 都从仓库根目录启动 fresh vLLM server，并将新结果写入
`runs/`：

```bash
# 论文主矩阵与强基线边界
./ML-TTL/tools/p4aa_run_prospective_matrix_20260806.sh
./ML-TTL/tools/p4ab_run_branching_pressure_matrix_20260807.sh established
./ML-TTL/tools/p4ae_run_five_arm_matrix_20260809.sh

# capacity-matched 组件诊断
./ML-TTL/tools/p4ad_run_four_way_capacity_matched_c512_e4_20260809.sh

# DeepResearchBench 开发链与正式外部有效性 block
./ML-TTL/tools/deepresearchbench_run_three_arm_canary_20260810.sh
./ML-TTL/tools/deepresearchbench_run_ranked_fallback_development_20260810.sh
./ML-TTL/tools/deepresearchbench_run_mainline_validation_20260810.sh
./ML-TTL/tools/deepresearchbench_run_formal_h1_20260810.sh
./ML-TTL/tools/deepresearchbench_run_formal_h2_reverse_20260810.sh
./ML-TTL/tools/deepresearchbench_run_guarded_headroom_l1_20260810.sh
./ML-TTL/tools/deepresearchbench_run_dependency_lifecycle_m1_20260811.sh
```

所有正式矩阵支持按 cell 区间恢复。示例：

```bash
./ML-TTL/tools/deepresearchbench_run_dependency_lifecycle_m1_20260811.sh 1 2
./ML-TTL/tools/deepresearchbench_run_dependency_lifecycle_m1_20260811.sh 3 4
```

同一矩阵的非重叠分段使用同一个 output root。独立重复需要设置新的 `P4*_OUTPUT_ROOT`、
`DRB_CANARY_OUTPUT_ROOT`、`DRB_FORMAL_OUTPUT_ROOT` 或对应的 `DRB_H2/L1/M1_OUTPUT_ROOT`。
不要让两个 runner 共享同一 GPU、
vLLM 端口或 MCP 端口。

详细 cell 数、output variables、summary 命令和故障处理见根目录
[Usage](../README.md#usage)。

## 7. 修改实验前的约束

- workload progress 不能依赖某个策略专属的 probe；policy telemetry 只做旁路观测。
- selector、controller、workload、deadline、output cap 和 capacity 中任一项改变后，都要生成
  新 manifest 和新实验 ID。
- H1/H2/L1/M1 使用的 formal tasks 已经揭盲，后续调参不能继续把它们当作 holdout。
- 单重复点估计不能写成运行间置信区间。
- computed tokens 是成本和机制指标；端到端收益仍由 JCT、throughput、goodput 与失败状态判断。
- development、canary、formal result 和失败诊断必须在 summary 中保留各自角色。
- 对结果没有影响的兼容性问题不应触发无限 retry；需要记录影响范围并继续既定 gate。

## 8. 新 Codex 对话如何接续

聊天历史不会随 `git clone` 自动迁移。新 Codex 可以依靠仓库内的源码、提交历史、README、
协议和 compact evidence 重建当前状态。建议在新对话中按以下顺序执行：

1. 阅读根目录 [README](../README.md) 和本文档。
2. 阅读 [ACCL_RESEARCH_HANDOFF_20260731.md](docs/e1/ACCL_RESEARCH_HANDOFF_20260731.md)，
   将它作为早期主线和证据边界；再用 2026-08-09/10 的结果文档补齐后续状态。
3. 阅读 [P4AA/P4AB paper results](docs/e1/P4AA_P4AB_PAPER_RESULTS_20260809.md)、
   [P4ad diagnosis](docs/e1/P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md) 和
   [DeepResearchBench H1/H2 results](docs/e1/DEEPRESEARCHBENCH_ODR_CANARY_RESULTS_20260810.md)，
   随后阅读 [M1 lifecycle result](docs/e1/DEEPRESEARCHBENCH_ODR_DEPENDENCY_LIFECYCLE_M1_RESULTS_20260811.md)。
4. 执行 `git status --short --branch`、`git log --oneline -5` 和
   `./scripts/test_mainline.sh`。
5. 有可用 GPU 后执行 `./scripts/preflight.sh`，随后只运行预先选定的 bounded matrix。

旧 handoff 中的 `Current Execution Gate` 和“下一 gate”记录停留在 P4aa checkpoint。P4ae
与 H1-M1 已经推进并覆盖这部分状态；理论术语与早期证据仍以 handoff 为准，当前执行决策以
本文和 2026-08-09 至 11 日结果记录为准。

当前科学状态可以概括为：ACCL 的 hard-lease/action 机制、压力释放和 criticality 选择路径已经
具备可审计实现；限定 workload 存在正向系统结果；P4ae 与 H1/H2 显示当前在线 policy 尚未
在更强基线与更广任务集上稳定转化为端到端收益。L1/M1 已排除两项直观修补。下一轮工作先用
consumer-set census/replay 验证真正 stale lease 是否自然存在，再决定是否值得形成新处理。

## 9. 历史阶段

E0a-E1u 以及 P0-P4 的协议和验证文件继续保留在 `experiments/`、`docs/` 和 `results/`
中，用于追踪机制如何演化。它们的旧环境命令和阶段性结论不再作为新服务器默认入口。
当前可执行入口、依赖和 claim boundary 以根 README、本文档和 portable runtime manifests
为准。
