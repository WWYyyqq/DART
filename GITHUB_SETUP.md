# GitHub代码快照与运行依赖

本仓库同步DART源码、测试、配置和Markdown实验报告。数据集、处理后的特征缓存、权重、SEC模型、逐样本实验产物、临时文件及`upstream/`历史源码快照不纳入Git。

## 当前状态

DART v0.3.0 默认在 D1 使用幅值统计检测，在 SN、TT 使用原生 TGSphere CABL。定位使用 REACR V3.1。共同划分下的告警触发评测尚未完成。`diagnosis/`保留v0.1历史代码；`dart/`是当前默认核心入口。

发布版本由 `./run.sh --version` 和 Git 标签标识。冻结配置保留历史原生配方和源码哈希，checkpoint 数据格式仍为 `dart-native-v2`。克隆到其他电脑后需要配置路径并准备依赖；此仓库不是下载后即可独立训练的数据与环境整包。

## 外部源码

- TGSphere：<https://github.com/WWYyyqq/TGSphere>
- REACR：<https://github.com/WWYyyqq/REACR-RCA>，本机要求`VERSION`为`3.1.0-reacr-rca`。

当前运行直接导入两个项目的本地源码。具体30个源文件的SHA-256锁定在`configs/dart_native.json`的`source_sha256`中。远端最新版与本地实验版本不一定一致，应先核对所需文件与哈希，不应为绕过检查而直接删除锁定。

## 本机运行

原WSL工作目录是`/home/wyq111/shiyan/TGSphere_REACR`。已有环境分别为：

| 模块 | Python环境 | 已验证的PyTorch |
|---|---|---|
| 检测 | `/home/wyq111/shiyan/Eadro/Eadro-env/bin/python` | 2.4.1+cu121 |
| 定位 | `/home/wyq111/shiyan/DeepHunt/DeepHunt-env/bin/python` | 1.12.1 |

除PyTorch外，代码使用对应环境中的DGL、NumPy、pandas、scikit-learn、PyYAML；TGSphere源码还导入matplotlib。两个上游项目的`utils`名称冲突，入口按原设计在独立进程中运行各阶段。

```bash
./run.sh plan --dataset SN TT D1 --output results/new_plan
./run.sh smoke --dataset SN TT D1 --output results/new_smoke
./run.sh train --dataset SN TT D1 --device cuda:0 --output results/new_full_run
```

## 迁移到其他路径

1. 准备匹配的外部源码、Python环境与已有数据缓存。无需复制数据到本仓库，可通过绝对路径引用。
2. 将`configs/dart_native.json`复制为被忽略的`configs/dart_native.local.json`，调整`paths`、各数据集的`data`与`data_config`以及`source_sha256`中的文件路径。相关`recipe_source`和`calibration_source`是实验来源路径，也应指向实际记录。
3. 启动时设置入口Python并传入本地配置，例如：

```bash
DIAGNOSIS_PYTHON=/path/to/reacr-env/bin/python \
  ./run.sh plan --config configs/dart_native.local.json \
  --dataset SN TT D1 --output results/new_plan
```

改变路径或配置会改变checkpoint指纹；旧checkpoint需在其原环境与配置下加载，或在新配置下重新训练。`restore-rca`和`refine-rca`还需要原REACR实验目录中的神经权重、运行配置与校准记录，GitHub仓库中不包含这些产物。

## 验证与结果说明

```bash
/path/to/reacr-env/bin/python -m unittest discover -s tests -v
/path/to/reacr-env/bin/python -m unittest test_fusion_pipeline -v
```

核心集成测试需要上述外部源码和数据环境；路由测试可以独立执行。历史报告中的本地`results/`链接用于原工作机查阅，GitHub中没有对应产物。公开可读的指标和评测范围见`DART_V02_FULL_RUN_REPORT.md`与`DART_RCA_TOP1_REPORT.md`；定位单独指标不等同于端到端诊断成功率。
