# E1n Confirmatory Validation

## Freeze Order

冻结工件在 E-L corpus 创建前生成。训练数据仅包含场景 A-D：648 workflows、208
selection conflicts、45 harmful、134 beneficial。冻结模型为 utility-weighted logistic，L2
penalty 为 0.001，harm probability threshold 为 0.65。

## Holdout Integrity

E-L 包含 8 个全新 corpus/query/order/target seed blocks，共 1,296 workflows、3,888
events、416 selection conflicts。98 个 conflicts 为 harmful，260 个为 beneficial，58 个为
equal。8 个场景全部进入评估；场景 H 的开发式 topology coverage 未用于筛选。

## Confirmatory Result

- gated versus raw Conditional：+0.5924 ms/event；
- total fallback utility gain：+2,303.39 ms；
- scenario-cluster bootstrap 95% CI：[+0.3108, +0.8036] ms/event；
- positive scenarios：7/8；
- harmful recall：75.51%；
- beneficial retention：97.69%；
- fallbacks：80/416 selection conflicts。

所有预注册门均通过，状态为 `ADVANCE_TO_PHYSICAL_4090_AB`。场景 J 的总收益为
-54.22 ms，其余 7 个场景均为正，负场景已按协议保留。

## Claim Boundary

该结果确认冻结风险门控可以在未见本地工具场景上提高 continuation action utility，并支持
进入单 4090 physical A/B。当前数据尚未证明端到端 JCT、throughput、GPU KV capacity 或
CPU offload 收益；这些指标必须由下一阶段物理实验测量。
