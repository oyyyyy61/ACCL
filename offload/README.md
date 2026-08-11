# ACCL Scheduler 与 KV-Cache Runtime

更新时间：2026-08-11

`offload` 保存 ACCL 当前 scheduler adapter、lease/action 协议、KV-cache runtime 组件和早期
分层 offload benchmark。论文主线通过 `ML-TTL` 的 workflow runners 调用本目录中的
`CurrentVLLMContinuumScheduler`；独立 DAG/Tokencake/Continuum benchmark 继续保留，用于
组件研究和历史复现。

当前论文矩阵使用 GPU-only hard lease。hard admission 与 native CPU connector 在当前
adapter 中互斥；`runtime/` 的 CPU/SSD/copy/ready 组件没有接入这组论文矩阵。

安装与 GPU 实验从仓库根目录 [README](../README.md) 开始。实验状态、formal evidence 和
Codex 接续顺序见 [ML-TTL README](../ML-TTL/README.md)。

## 1. 当前主线路径

```text
ML-TTL workflow / request metadata
  -> vLLM OpenAI server
  -> CurrentVLLMContinuumScheduler
  -> hard-lease state + admission-pressure snapshot
  -> Fixed / Continuum / ACCL aware / matched-blind policy
  -> release owner or lease generations
  -> BlockPool reclaim and request admission
  -> scheduler/action telemetry
  -> ML-TTL failure-inclusive summary
```

关键实现：

| 文件 | 职责 |
|---|---|
| `integrations/vllm_current_continuum.py` | current-vLLM metadata、hard admission、victim selection、release action 和 telemetry |
| `core/continuum_ttl.py` | Continuum 成本 TTL、prefill/reload cost、history 与请求参数 |
| `core/ttl_lease.py` | 通用 lease 数据模型 |
| `core/block_policy.py`、`core/policy_engine_v34.py` | 组件化 block policy 与 intent 解析 |
| `runtime/` | residency、copy、ready gate、reclaim 和生命周期组件 |
| `benchmarks/` | 较低层 DAG、LangGraph、Continuum 与 Tokencake 实验入口 |

定制 hard-lease 的物理 block-pool API 位于 `../third_party/vllm/`。preflight 会检查
`acquire_hard_kv_lease`、`release_hard_kv_leases` 和
`get_hard_kv_lease_counterfactual`，确保 Python adapter 与实际 server 实现对齐。

## 2. 当前策略语义

主线矩阵使用以下类别：

| 策略 | 作用 |
|---|---|
| Fixed | 内部 hard-retention control，不在压力下执行自适应 victim release |
| Continuum v6 | 本地、paper-derived 的 adaptive TTL/program-priority reproduction |
| ACCL aware | 使用 continuation、dependency wait、critical-path weight、重算代价和容量缺口选择 victim |
| Criticality blind | 保持预注册的 budget/deficit/capacity matching contract，并移除关键路径信息 |
| Leases off / FCFS controls | 分离 lease 与调度拓扑影响的辅助基线 |

当前 ACCL action 分为两层：

1. base subset 满足 admission deficit，并按照冻结的 value/criticality ranking 选择 lease；
2. adaptive-headroom 可在预注册上限内追加少量释放，降低紧邻压力再次阻塞的概率。

冻结 aware policy 的实现标识为 `selective_episode_v5_adaptive_headroom`。ranked-prefix
over-limit fallback 只属于 F1 负向 controller development；H1 继续使用冻结的原 controller，
没有吸收 F1 treatment。

adapter 还实现了两个有边界的开发开关。L1 的
`continuum_hard_admission_adaptive_headroom_off_critical_non_confirmed_only`
限制 optional extra 不得增加 confirmed/critical lease 数或 critical-path weight；M1 的 workflow
模式将 open-fanout continuation 暂存为 `critical_pending`，在 fan-in 闭合时提升为
`confirmed_pending`。L1 与 M1 的 GPU 结果均不利，这两个开关只用于复现和消融，当前 frozen
v5 主实验 arm 保持原有 headroom 与 lifecycle 行为。

候选快照和 action 记录包含 selected lease IDs、victim request/program、reclaimable blocks、
critical/pending counts、critical-path weight、release overshoot、ranked fallback、实际 free delta
以及终态 conservation。summary 必须区分实际 action、shadow counterfactual 和未执行的
counterfactual；空集合不能自动解释成已观察到的策略选择。

## 3. Lease 生命周期与正确性约束

当前主线依赖以下约束：

- lease generation、owner 和 physical block identity 可追踪；
- continuation 的 `unresolved`、`critical_pending` 和 terminal 状态通过事件时间更新；
- dependency deadline 与 wait class 成对出现；
- pressure action 只改变缓存保留和 admission，不控制 workflow 是否进入下一图节点；
- release、reclaim 和 admission deficit 需要守恒；
- stale generation、重复 ACK/completion 和共享 physical generation 具有明确处理；
- 实验结束时 lease、pending dependency 和 retained owner 必须收敛到允许的终态。

`runtime/` 下还保存更通用的 GPU/CPU/SSD residency、D2H/H2D、copy completion、checksum、
allocation generation 和 GPU-ready gate 组件。它们具有单元与组件测试覆盖，目前没有作为
单一长期运行 orchestrator 接入 ACCL 论文矩阵。

## 4. 目录结构

```text
offload/
├── integrations/       current vLLM、vLLM 0.10 和 metadata adapter
├── core/               lease、policy、identity、Continuum cost model
├── runtime/            residency、copy、ready、reclaim 和 lifecycle 组件
├── benchmarks/         DAG、LangGraph、Continuum、Tokencake 与测量工具
├── compat/current/     current-vLLM 历史复现入口
├── compat/vllm010/     vLLM 0.10.2 隔离环境和 Continuum 对照
├── compat/tokencake/   Tokencake 复现与多 seed 矩阵
├── research/           早期研究合同、证据 ledger 和复现记录
├── experiments/        实验产物保留规则
└── tests/              scheduler、runtime、协议和 benchmark 回归测试
```

`research/` 和 `experiments/` 中的旧机器路径属于历史 provenance。当前运行代码使用
clone-relative defaults 与 `ACCL_*` 环境变量。

## 5. 环境与路径

统一路径入口为 `compat/accl_paths.sh` 和 `benchmarks/paths.py`：

| 变量 | 默认值或用途 |
|---|---|
| `ACCL_MODEL_PATH` | `models/Qwen3-8B`；正式运行应在 `.env` 中给出绝对路径 |
| `ACCL_VLLM_ROOT` | `third_party/vllm` |
| `ACCL_VLLM_PYTHON` | `third_party/vllm/.venv/bin/python` |
| `ACCL_ODR_PYTHON` | 根目录 `.venv/bin/python` |
| `ACCL_DATA_ROOT` | `datasets` |
| `ACCL_OUTPUT_ROOT` | `runs/offload` |
| `ACCL_GPU_ID` | GPU index，默认 `0` |
| `ACCL_SERVER_HOST`、`ACCL_SERVER_PORT` | vLLM bind address，默认 `127.0.0.1:8100` |
| `ACCL_SERVER_URL` | 可选完整 URL override；默认由 host/port 生成 |

环境初始化：

```bash
cd ACCL
cp .env.example .env
# 设置 ACCL_MODEL_PATH
set -a
source .env
set +a
./scripts/setup.sh
```

主线 runner 会通过 `ML-TTL/tools/accl_env.sh` 解析这些变量。不要在源码、manifest 或新脚本
中加入服务器专属绝对路径。

## 6. 验证

仓库支持的主线 source/conformance gate：

```bash
./scripts/test_mainline.sh
```

它覆盖 workload 协议、结果语义、formal evidence、ACCL action 与 selector 的关键路径。GPU
运行前再执行：

```bash
./scripts/preflight.sh
```

针对当前 victim selector 的最小 scheduler 回归：

```bash
# 先运行 scripts/setup.sh，或在 .env 中设置兼容的 ACCL_VLLM_PYTHON
source ML-TTL/tools/accl_env.sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$repo_root:$project_root/src:$vllm_root" \
  "$vllm_python" -m pytest -q -p no:cacheprovider \
  offload/tests/test_current_continuum_adapter.py \
  -k 'criticality_blind_policy_matches_budget_and_changes_victims or v5_ranked_overlimit_fallback_releases_bounded_low_loss_prefix or current_adapter_enables_bounded_headroom_extra_eligibility or adaptive_headroom_eligibility_only_adds_off_critical_unconfirmed_extra'
```

开发通用 runtime 或历史 benchmark 时可以运行完整组件测试：

```bash
source ML-TTL/tools/accl_env.sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$repo_root:$project_root/src:$vllm_root" \
  "$vllm_python" -m pytest -q -p no:cacheprovider offload/tests
```

该广泛测试集包含多代 runtime、可选 tokenizer/vLLM API 和环境相关路径，不能替代根目录的
正式 experiment gate。当前 adapter 全文件在冻结环境中有 112 项通过和 5 项既存
fixture/version failure；上面的两个聚焦 selector 用例应通过。遇到其他失败时先区分当前论文
主线回归、可选依赖缺失和历史组件假设。

## 7. 独立 benchmark

这些入口用于较低层组件实验，当前不直接产生 ACCL 论文主结果：

```bash
# 查看 DAG policy 与 LangGraph 参数
third_party/vllm/.venv/bin/python \
  -m offload.benchmarks.dag_policy_kv_offload_benchmark --help
third_party/vllm/.venv/bin/python \
  -m offload.benchmarks.langgraph_dag_benchmark --help

# 历史 Continuum 与 Tokencake 复现
bash offload/compat/current/run_continuum_reproduction.sh
bash offload/compat/tokencake/run_reproduction.sh
bash offload/compat/tokencake/run_matrix.sh

# 隔离的 vLLM 0.10.2 profile
bash offload/compat/vllm010/setup_env.sh
bash offload/compat/vllm010/run_baseline_smoke.sh
bash offload/compat/vllm010/run_continuum_reproduction.sh
```

进一步参数和能力边界见 [benchmarks/README](benchmarks/README.md)、
[Tokencake compatibility README](compat/tokencake/README.md) 和
[vLLM 0.10 README](compat/vllm010/README.md)。

新结果默认写入 `runs/offload/`。raw trace、GPU logs、SSD payload、虚拟环境和编译产物不应
进入 Git；需要保留 runtime manifest、源码 commit、环境信息、summary 和 claim boundary。

## 8. 当前证据边界

- 本目录能够支持 hard-lease、pressure selection、release/reclaim、criticality shadow 和
  action conservation 的实现与机制声明。
- 端到端性能声明来自 `ML-TTL/results/e1u/` 的完整 workflow 矩阵及其协议文档。
- Fixed 是内部控制；Continuum 是本地 paper-derived reproduction，没有使用作者实现。
- victim 数、reclaimed blocks 或 computed tokens 的改善不能单独推出 JCT 收益。
- P4ab 的正式 aware/blind action 缺少 victim-identity contrast；P4ad 只建立了有界组件证据。
- P4ae 与 DeepResearchBench H1/H2 已记录当前 policy 的外部有效性和顺序敏感性边界。
- L1 的 guarded optional headroom 与 M1 的 delayed fanout promotion 均为负向开发消融，不能
  作为当前默认策略；下一候选需要先经 consumer-set census 和离线 replay 证明自然 exposure。

## 9. 维护规则

- current 论文主线的 scheduler 改动集中在 `integrations/vllm_current_continuum.py`，并同步更新
  精确 selector/telemetry 测试。
- 纯决策模型进入 `core/`；执行副作用进入 `runtime/`；vLLM 边界进入 `integrations/`。
- workflow、实验 treatment、冻结配置和 summary 进入 `ML-TTL/`。
- 改动 policy、capacity、deadline 或统计语义后运行 `scripts/generate_manifests.sh`，审查并提交
  portable manifest 变化。
- 历史 result 与 manifest 保持字节不变；新实验使用新 ID 和 `runs/` 目录。
- 新 Codex 对话先读根 README、ML-TTL README 和对应结果文档，再读本文件定位实现。
