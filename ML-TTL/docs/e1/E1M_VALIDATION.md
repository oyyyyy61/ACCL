# E1m Validation

## Development Expansion

E1m 收集 648 workflows / 1,944 events，产生 208 selection conflicts：45 harmful、134
beneficial、29 equal。场景 A/C/D 通过覆盖门；场景 B 的 harmful race conflicts 为 2，低于
预设的 3，因此 E1m collection 决策为 `HOLD_FOR_SCENARIO_COVERAGE`。

## Scenario-Held-Out Model

效用加权可靠性模型每次留出一个完整 scenario。严格 OOF 结果为：

- 门控增益：+0.298 ms/event；
- harmful recall：75.56%；
- beneficial retention：92.54%；
- workflow bootstrap 95% CI：[-0.186, 0.828] ms/event；
- 场景 A/B/C/D 总增益：+198.5、-133.9、+316.5、+198.5 ms。

均值、召回和保留率通过，CI 下界与场景 B 未通过。模型方向获得部分支持，冻结仍被禁止。

## Threshold Diagnostic

对冻结 OOF probabilities 的事后阈值诊断选择 0.65。该阈值在 A/B/C/D 的总增益分别为
+198.5、+219.5、+147.0、+198.5 ms，总体为 +0.393 ms/event，harmful recall 为
68.89%，beneficial retention 为 97.76%。

0.65 只能作为下一轮新 seed prospective validation 的候选。正式下一步应创建未见场景 E，
冻结训练数据、L2 参数、0.65 threshold 和判据后一次性评估；场景 E 不再参与调参。
