# DART：动态异常识别与故障源追踪

GitHub代码快照的依赖、路径配置与运行方式见[环境与迁移说明](GITHUB_SETUP.md)。数据和模型产物保存在本地，不随代码上传。

**当前发布版本为 v0.4.0。** 版本差异见[变更记录](CHANGELOG.md)。

默认 `run.sh` 对 SN、TT 和 D1 使用同一套检测与定位主流程。检测采用 TGSphere 均值 CABL，以训练集正常样本和验证集异常样本选择模型，并由指定的正常样本分数确定阈值。定位采用关闭模态门控的 REACR V3.1，由 SEC 校准并输出候选根因排序。各数据集使用各自的输入特征、数据划分和校准参数。

- [核心恢复说明与验证](DART_CORE_RESTORATION.md)
- [默认检测配方](configs/dart_detection_tuned.json)
- [首轮数据集调优配置](configs/dart_tuned.json)
- [调优前的统一流程对照](configs/dart_unified.json)
- [历史原生配置与源码哈希](configs/dart_native.json)
- [历史原生 CABL 完整重跑报告](DART_V02_FULL_RUN_REPORT.md)

定位恢复实验：复用原REACR固定种子0权重和原锁定配方，Top-1为SN **66.67%**、TT **77.78%**、D1 **90.48%**。另行验证调参的候选未稳定超过该原生恢复对照，全部结果见[Top-1实验报告](DART_RCA_TOP1_REPORT.md)。通过 `./run.sh restore-rca --output 新目录` 导出清单，再使用 `RefinedLocalizer`；该命令使用历史原生配置。

## 运行

```bash
cd /home/wyq111/shiyan/TGSphere_REACR

# 核查源码锁定与任务清单，不训练
./run.sh plan --dataset SN TT D1 --output results/native_plan

# 读取原缓存，导出小型样本/划分清单，不导出数据集
./run.sh prepare --dataset SN TT D1 --output results/native_prepare

# 小样本入口检查，三个数据集各训练一轮 CABL 和定位模型
./run.sh smoke --dataset SN TT D1 --output results/native_smoke_new

# 三个数据集使用统一流程，直接运行 D1 时可只传 --dataset D1
./run.sh train --dataset SN TT D1 --output results/native_training_new

# 复现历史 v0.3.0 的 D1 幅值检测对照
./run.sh train --dataset D1 --stage detector --config configs/dart_native.json \
  --d1-detector amplitude --output results/d1_v030_amplitude

# 可单独验证某一模块；D3 是 D1 的别名
./run.sh train --dataset D3 --stage localizer --output results/native_d1_rca_new
```

`--epochs 1` 只影响神经训练阶段。D1 幅值分支将模型保存为 `detector.joblib`，并导出阈值选择记录、逐种子指标及 `test_predictions.csv`。可通过 `dart.amplitude.restore` 和 `predict_scores` 对已有同格式 D1 窗口评分。每次选择新的输出目录，程序会拒绝覆盖既有 checkpoint。两个模块在独立的现有 Python 环境中运行，日志为各输出目录下的 `worker.log`，不安装新环境。

## 验证集调优

CABL 和 REACR + SEC 主流程共用。SN 使用训练集正常分数第 95 百分位，TT 沿用历史参数。D1 使用原图和遥测特征，追加 64 个幅值统计通道，在训练划分内完成特征筛选及缩放。检测保留均值 CABL，并启用原生局部指标分数和时序判别头。D1 以 115 个训练异常窗口参与训练，由验证集正常分数第 82.5 百分位确定阈值。定位沿用首轮调优配置。

单次锁定测试中，SN、TT、D1 的检测 F1 分别为 94.34%、93.56%、88.89%，独立定位 A@1 为 66.67%、75.56%、90.48%。SN 的召回率为 94.34%，60 个正常测试窗口中误报 3 个。D1 的召回率为 95.24%，41 个正常测试窗口中误报 12 个。测试预测与配方锁位于本地 `results/dart_detection_target_20261208_200706/` 及同名的 `_fulltrain` 目录。

如需重建默认 D1 幅值视图，使用配置中的检测 Python 环境执行 `prepare_d1_detection_view.py --output <新目录>`，再将本地配置中 D1 的 `cabl_data` 指向新目录。

## 数据与评测范围

直接引用本地已经存在的原生预处理缓存，不复制 SN、TT、D1 原始数据，也不生成新窗口 pickle。检测保留时序与连续 Hawkes 特征；定位保留45维（SN/TT）或130维（D1）原输入。SEC 的 `sec.pkl` 是模型文件，不是数据集副本。

检测和定位仍采用各自原生划分。检测指标以窗口为单位，定位指标针对已知故障案例的候选排序；统一事件划分及告警触发端到端性能仍待评测。现有 `fusion_pipeline.py` 的历史可用性规则继续保留，其测试独立执行。

D1 在检测侧使用原 TGSphere 的案例窗口标签；定位侧沿用 REACR 案例根因标签。原标注没有故障结束字段，v0.2不再调用v0.1的固定600秒逐桶阳性标签构造。

## 历史记录

- [v0.1性能偏差核查](DART_PERFORMANCE_DIAGNOSIS.md)
- [v0.1运行报告](DART_RUN_REPORT.md)
- [前期实现记录](IMPLEMENTATION.md)

原 REACR GitHub `main` 此前已同步到本地正式 V3.1；本轮只修改DART代码，没有推送远端修改。
