# DART v0.2 默认配置完整重跑

日期：2026-11-09。SN、TT、D1的六个原生阶段全部完成，逐样本审计通过。

本次运行在RTX 3090 Ti上完成，检测器均训练300轮；定位保持3轮正常预训练与原生早停。未使用`--epochs`覆盖，未根据测试结果调整配置、阈值或种子。原数据与缓存原地读取，本轮输出约20MB。

**当前最明显的问题是D1检测：F1为32.50%、召回率20.63%，ROC-AUC为0.555。定位Top-1为86.67%，检测与定位的短板不能混为一谈。**

## 测试结果

| 数据集 | 检测Precision | 检测Recall | 检测F1 | ROC-AUC | 定位Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SN | 94.34% | 94.34% | 94.34% | 0.981 | 66.67% | 83.33% | 88.89% |
| TT | 96.98% | 90.36% | 93.56% | 0.973 | 75.56% | 91.11% | 100.00% |
| D1 | 76.47% | 20.63% | 32.50% | 0.555 | 86.67% | 95.24% | 98.10% |

这些是原生检测窗口F1与给定故障案例的定位准确率。两模块仍使用各自原生划分，尚未报告共同划分、实际告警触发的E2E性能；也不能把v0.1不同样本/窗口的分数直接相减来估计算法提升。检测种子42、定位种子0，为单次运行，不等同于原论文多种子均值。

## 样本与命中核对

| 数据集 | 检测测试窗口 | TP / FP / FN / TN | 定位测试案例 | Top-1 / Top-3 / Top-5命中 |
|---|---:|---|---:|---|
| SN | 113 | 50 / 3 / 3 / 57 | 18 | 12 / 15 / 16 |
| TT | 361 | 225 / 7 / 24 / 105 | 45 | 34 / 41 / 45 |
| D1 | 104 | 13 / 4 / 50 / 37 | 105 | 91 / 100 / 103 |

## 实际训练与选模

| 数据集 | 检测训练轮数 | 检测选中轮次 | 正常预训练 | 定位实际/上限轮数 | 定位选中轮次 |
|---|---:|---:|---:|---:|---:|
| SN | 300 | 5 | 3 | 7/20 | 1 |
| TT | 300 | 35 | 3 | 19/25 | 12 |
| D1 | 300 | 45 | 3 | 20/20 | 11 |

轮次以1为起点。检测按原生验证ROC-AUC选模；阈值取选中模型训练正常分数的95%分位。定位按原生验证规则选模，SEC使用预先锁定的参数，最终仅拟合训练与验证案例。检测参考分布与验证使用方式保留各数据集配置。

## D1检测为何仍需处理

本轮能确认：已经跑满300轮，仍有63个测试异常窗口中的50个漏检；ROC-AUC为0.555，说明在现有标签与输入下分数排序也较弱。只降低阈值不能改变ROC-AUC，本轮没有利用测试集搜索更好的阈值。

当前D1沿用均值CABL核心配置，并使用原生Hawkes时序缓存；D1的专用高性能配方尚未锁定为原论文表格的完整来源。前次核查发现，本地幅值统计校准产物的F1/Precision/Recall舍入后与论文D3表格对应，这条分支尚未接入当前检测器。这是下一步应核查的具体配置/方法差异，而不是已经证明全部性能下降由该分支造成。

相关依据见[前次性能核查](DART_PERFORMANCE_DIAGNOSIS.md)和[核心恢复范围](DART_CORE_RESTORATION.md)。本轮结果保持原样，未在看到测试分数后更换D1配方重选成绩。

## 产物与审计

原生核心及配置指纹：`2ab5c233b24b46e877890e30482a3e8413ee7f6076848af689712ceed2d84f72`。30个上游文件哈希保持一致。六阶段保存/重载校验通过，SEC拟合案例与测试案例不相交；逐窗口阈值判定、混淆矩阵、逐案例候选袋Top-k命中均已独立重算。

复现命令：

```bash
cd /home/wyq111/shiyan/TGSphere_REACR
./run.sh train --dataset SN TT D1 --device cuda:0 --output results/dart_v02_full_new
/home/wyq111/shiyan/DeepHunt/DeepHunt-env/bin/python audit_native_results.py --output results/dart_v02_full_new
```

- [完整运行状态](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v02_full_20261109/run_status.json)
- [运行配置与设备记录](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v02_full_20261109/run_provenance.json)
- [独立审计及机器可读指标](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v02_full_20261109/audit_summary.json)
- [冻结配置](configs/dart_native.json)
- [审计脚本](audit_native_results.py)

每个数据集目录的`detector/result.json`、`localizer/result.json`包含详细指标；`test_predictions.csv`与`test_rankings.json`为逐样本预测；`detector.pt`、`localizer.pt`与`sec.pkl`为训练产物。旧结果未覆盖。
