# DART：动态异常识别与故障源追踪

GitHub代码快照的依赖、路径配置与运行方式见[环境与迁移说明](GITHUB_SETUP.md)。数据和模型产物保存在本地，不随代码上传。

当前默认实现为 **DART v0.2.0**，目标是保持 TGSphere 与 REACR V3.1 的核心算法一致。`run.sh` 已切换到 `dart/`；原 `diagnosis/` 与 v0.1 配置、权重、结果保持原样，仅供历史对照。

检测直接调用原 TGSphere 的时序数据集、3×1 CNN、GAT/GGNN、均值 CABL、训练函数、验证选模和正常分数阈值函数。定位直接调用原 REACR V3.1 的模型构造、正常预训练、完整损失和 SEC 统计校准。没有重新实现或修改这两套源码的核心函数。

- [核心恢复说明与验证](DART_CORE_RESTORATION.md)
- [原生配置与源码哈希](configs/dart_native.json)
- [SN / TT / D1 六阶段验证状态](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v02_core_verified/run_status.json)
- [全量数据、每阶段一轮的入口验证](/home/wyq111/shiyan/TGSphere_REACR/results/dart_v02_native_one_epoch/run_status.json)

默认完整配置已重跑，六阶段完成。检测F1：SN **94.34%**、TT **93.56%**、D1 **32.50%**；定位Top-1分别为 **66.67% / 75.56% / 86.67%**。详见[完整重跑报告](DART_V02_FULL_RUN_REPORT.md)。D1检测仍是当前短板，结果不代表实际告警触发的端到端性能。

定位恢复实验：复用原REACR固定种子0权重和原锁定配方，Top-1为SN **66.67%**、TT **77.78%**、D1 **90.48%**。另行验证调参的候选未稳定超过该原生恢复对照，全部结果见[Top-1实验报告](DART_RCA_TOP1_REPORT.md)。通过 `./run.sh restore-rca --output 新目录` 导出清单，再使用 `RefinedLocalizer`；原默认训练入口与旧结果保留。

## 运行

```bash
cd /home/wyq111/shiyan/TGSphere_REACR

# 核查源码锁定与任务清单，不训练
./run.sh plan --dataset SN TT D1 --output results/native_plan

# 读取原缓存，导出小型样本/划分清单，不导出数据集
./run.sh prepare --dataset SN TT D1 --output results/native_prepare

# 每池最多8个样本：原正常预训练3轮，检测与定位各训练1轮
# 不执行测试集推理，仅验证训练/验证/SEC/权重重载
./run.sh smoke --dataset SN TT D1 --output results/native_smoke_new

# 默认原生训练设置：检测300轮；定位SN20/TT25/D1 20轮，正常预训练3轮
./run.sh train --dataset SN TT D1 --output results/native_training_new

# 可单独验证某一模块；D3是D1的别名
./run.sh train --dataset D3 --stage localizer --output results/native_d1_rca_new
```

`--epochs 1` 是明确的调试覆盖；默认使用各自配置。每次选择新的输出目录，程序会拒绝覆盖既有 checkpoint。两个模块在独立的现有 Python 环境中运行，日志为各输出目录下的 `worker.log`，不安装新环境。

## 数据与评测范围

直接引用本地已经存在的原生预处理缓存，不复制 SN、TT、D1 原始数据，也不生成新窗口 pickle。检测保留时序与连续 Hawkes 特征；定位保留45维（SN/TT）或130维（D1）原输入。SEC 的 `sec.pkl` 是模型文件，不是数据集副本。

此版本首先恢复**原协议下的两套核心模块**。检测和定位仍采用各自原生划分，输出不宣称共同划分下的告警触发端到端性能。下一步才是统一索引/划分和告警窗口衔接，不能将原生模块分数直接当作完整流程指标。现有 `fusion_pipeline.py` 的历史可用性规则继续保留，其测试独立执行。

D1 在检测侧使用原 TGSphere 的案例窗口标签；定位侧沿用 REACR 案例根因标签。原标注没有故障结束字段，v0.2不再调用v0.1的固定600秒逐桶阳性标签构造。

## 历史记录

- [v0.1性能偏差核查](DART_PERFORMANCE_DIAGNOSIS.md)
- [v0.1运行报告](DART_RUN_REPORT.md)
- [前期实现记录](IMPLEMENTATION.md)

原 REACR GitHub `main` 此前已同步到本地正式 V3.1；本轮只修改DART代码，没有推送远端修改。
