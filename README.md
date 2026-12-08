# DART：动态异常识别与故障源追踪

GitHub代码快照的依赖、路径配置与运行方式见[环境与迁移说明](GITHUB_SETUP.md)。数据和模型产物保存在本地，不随代码上传。

**当前发布版本为 v0.3.0。** 版本差异见[变更记录](CHANGELOG.md)。

当前 `run.sh` 默认使用 **D1 幅值检测 + REACR V3.1 定位**。SN 和 TT 仍使用原生 TGSphere 均值 CABL 检测；所有数据集的定位仍使用 REACR V3.1 与 SEC。D1 幅值检测从原有的日志、指标、链路与动态图窗口计算统计特征，在 CPU 上训练五种子 Extra Trees 并等权融合。阈值由训练和验证窗口的五折分组折外预测确定，最终测试使用原有测试划分。需要复现原始 D1 弱监督检测配方时，传入 `--d1-detector cabl`。

- [核心恢复说明与验证](DART_CORE_RESTORATION.md)
- [原生配置与源码哈希](configs/dart_native.json)
- [历史原生 CABL 完整重跑报告](DART_V02_FULL_RUN_REPORT.md)

定位恢复实验：复用原REACR固定种子0权重和原锁定配方，Top-1为SN **66.67%**、TT **77.78%**、D1 **90.48%**。另行验证调参的候选未稳定超过该原生恢复对照，全部结果见[Top-1实验报告](DART_RCA_TOP1_REPORT.md)。通过 `./run.sh restore-rca --output 新目录` 导出清单，再使用 `RefinedLocalizer`；原默认训练入口与旧结果保留。

## 运行

```bash
cd /home/wyq111/shiyan/TGSphere_REACR

# 核查源码锁定与任务清单，不训练
./run.sh plan --dataset SN TT D1 --output results/native_plan

# 读取原缓存，导出小型样本/划分清单，不导出数据集
./run.sh prepare --dataset SN TT D1 --output results/native_prepare

# 小样本入口检查：CABL 和定位各训练1轮，D1 幅值拟合单个树集成模型
# 不执行测试集推理，仅验证训练/验证/SEC/权重重载
./run.sh smoke --dataset SN TT D1 --output results/native_smoke_new

# SN/TT 使用 CABL，D1 使用幅值检测；定位使用原生 REACR
./run.sh train --dataset SN TT D1 --output results/native_training_new

# 复现 D1 的历史 CABL 对照
./run.sh train --dataset D1 --stage detector --d1-detector cabl --device cuda:0 --output results/d1_cabl

# 可单独验证某一模块；D3 是 D1 的别名
./run.sh train --dataset D3 --stage localizer --output results/native_d1_rca_new
```

`--epochs 1` 只影响神经训练阶段。D1 幅值分支将模型保存为 `detector.joblib`，并导出阈值选择记录、逐种子指标及 `test_predictions.csv`。可通过 `dart.amplitude.restore` 和 `predict_scores` 对已有同格式 D1 窗口评分。每次选择新的输出目录，程序会拒绝覆盖既有 checkpoint。两个模块在独立的现有 Python 环境中运行，日志为各输出目录下的 `worker.log`，不安装新环境。

## 数据与评测范围

直接引用本地已经存在的原生预处理缓存，不复制 SN、TT、D1 原始数据，也不生成新窗口 pickle。检测保留时序与连续 Hawkes 特征；定位保留45维（SN/TT）或130维（D1）原输入。SEC 的 `sec.pkl` 是模型文件，不是数据集副本。

检测和定位仍采用各自原生划分。检测指标以窗口为单位，定位指标针对已知故障案例的候选排序；统一事件划分及告警触发端到端性能仍待评测。现有 `fusion_pipeline.py` 的历史可用性规则继续保留，其测试独立执行。

D1 在检测侧使用原 TGSphere 的案例窗口标签；定位侧沿用 REACR 案例根因标签。原标注没有故障结束字段，v0.2不再调用v0.1的固定600秒逐桶阳性标签构造。

## 历史记录

- [v0.1性能偏差核查](DART_PERFORMANCE_DIAGNOSIS.md)
- [v0.1运行报告](DART_RUN_REPORT.md)
- [前期实现记录](IMPLEMENTATION.md)

原 REACR GitHub `main` 此前已同步到本地正式 V3.1；本轮只修改DART代码，没有推送远端修改。
