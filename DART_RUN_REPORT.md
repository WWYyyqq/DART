# DART v0.1 完整调试运行报告

日期：2026-11-09。模型名称：**DART — Dynamic Anomaly Recognition and source Tracing（动态异常识别与故障源追踪）**。

**SN、TT、D1 均已从原始数据读取开始，完成真实训练、验证选模、正常集阈值校准、权重保存重载、测试和实际告警触发的根因排序。** 三套数据的状态均为 `complete`，逐条结果审计通过。

本次在 CPU 上运行，每个数据集的检测器和定位器各训练 3 轮，seed 为 20261109。它是完整的工程调试运行，不是收敛后的正式多 seed 实验。

## 实际结果

| 数据 | 检测窗口 F1 | 被检测到的测试故障 | 首次告警 Top-1 命中 / 全部测试故障 | E2E@1 | E2E@3 | E2E@5 |
|---|---:|---:|---:|---:|---:|---:|
| SN | 0.7773 | 7/9 | 5/9 | 55.56% | 66.67% | 66.67% |
| TT | 0.2140 | 11/27 | 7/27 | 25.93% | 29.63% | 29.63% |
| D1 | 0.0833 | 8/45 | 5/45 | 11.11% | 13.33% | 17.78% |

E2E@K 以全部合格测试故障为分母：漏检、首次告警历史不足、Top-k 未命中都算失败。它不是只在已经检测到的故障上计算的条件定位准确率。D1 按 600 秒评测观察范围匹配事件，其真实持续时间未知；主评测沿用原 REACR 案例子集。

窗口检测 F1 在有明确标签的窗口上计算，完整回放则保留全部无标签窗口网格。两者的样本口径不同，因此窗口误报数不能直接等同于全部运行告警中的非故障告警数。

## 真实告警与历史窗口

| 数据 | 测试网格窗口 | 阈值 | 实际告警数 | 成功执行定位 | 历史不足 |
|---|---:|---:|---:|---:|---:|
| SN | 279 | 0.500587476 | 97 | 97 | 0 |
| TT | 446 | 0.582113375 | 37 | 36 | 1 |
| D1 | 1436 | 0.168228935 | 24 | 24 | 0 |

阈值统一取各自选定检测器在训练干净正常窗口上的 99% 分位数。模型轮次只按验证结果选择，没有用测试标签调整阈值或挑选告警。TT 的一条历史不足记录被保留，没有通过复制观测或使用未来数据补齐。

## 哪个环节需要继续优化

| 数据 | 标注定位窗口 A@1 | 事件级检测召回 | 首次告警延迟均值（秒） | 定位调用计算均值（秒） |
|---|---:|---:|---:|---:|
| SN | 74.36% | 77.78% | 13.09 | 0.0247 |
| TT | 59.46% | 40.74% | 292.49 | 0.0221 |
| D1 | 62.80% | 17.78% | 405.75 | 0.0324 |

这轮中 TT 与 D1 的主要限制是检测漏报：分别漏掉 16/27、37/45 个合格测试事件。定位窗口指标说明定位模块能够运行并学习，但不能抵消检测漏报。后续应首先在训练/验证协议下研究检测边界、时间窗和训练收敛，不能根据这次测试结果直接反调阈值。

延迟是离线按事件时间回放的首次告警延迟；定位计算耗时单独测量。两者不包含采集、传输或遥测迟到，不能当成线上部署的总诊断延迟。

## 本轮补齐的运行能力

- 增加有限损失检查，阻止 NaN/Inf 进入优化更新。
- 每轮保存训练历史和验证结果，记录运行完成或失败状态。
- 保存后重新构造两个模型，加载权重和标准化参数，再执行最终测试。
- 导出全部测试网格分数、逐告警历史与 Top-5、逐故障首次告警及命中结果。
- 每个数据集独立重置随机 seed，避免模型初始化随运行顺序变化。
- 模型名称、版本、节点/模态布局和实现指纹随 checkpoint 保存。

19 项共享数据、模型和告警接口测试通过，其中包含保存重载与小型整轮训练检查。真实数据的逐条审计又确认：告警与实际阈值一一对应、历史桶在告警前完成、首次告警匹配正确、E2E 分子和全部故障分母一致。

## 产物与复现

[运行审计汇总](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/audit_summary.json) · [模型说明](DART.md)

- SN：[测试结果](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/SN/test_evaluation.json)、[运行状态](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/SN/run_status.json)、[逐故障结果](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/SN/case_results.jsonl)、[模型权重](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/SN/two_stage.pt)。
- TT：[测试结果](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/TT/test_evaluation.json)、[运行状态](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/TT/run_status.json)、[逐故障结果](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/TT/case_results.jsonl)、[模型权重](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/TT/two_stage.pt)。
- D1：[测试结果](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/D1/test_evaluation.json)、[运行状态](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/D1/run_status.json)、[逐故障结果](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/D1/case_results.jsonl)、[模型权重](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v01_full_run/D1/two_stage.pt)。

```bash
cd /home/wyq111/shiyan/TGSphere_REACR
./run.sh train --dataset SN TT D1 --epochs 3 --device cpu --output results/dart_v01_full_run
python3 audit_dart_run.py
```

本轮结果目录合计约 16 MB，包括三个两阶段 checkpoint 和小型预测结果。没有复制原始数据集，没有保存图或窗口特征数组。
