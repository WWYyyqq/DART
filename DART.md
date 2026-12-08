# DART：动态异常识别与故障源追踪

**DART — Dynamic Anomaly Recognition and source Tracing**，当前默认代码版本为 `0.3.0`，各版本差异见[变更记录](CHANGELOG.md)。

DART保留两个原方法的核心算法。SN 和 TT 的 TGSphere 检测采用多模态时空编码、SVDD 正常紧致约束和均值 CABL 边界校准。D1 默认采用幅值统计和 Extra Trees 集成检测；REACR V3.1负责正常动态学习、时滞关系、源/响应角色、候选源解释和SEC统计证据融合。名称中的source Tracing描述观测证据上的故障源追踪。

两侧保留各自原生输入视图，不强制共享聚合向量、编码器或潜在空间。默认入口为 `run.sh → dart`，历史 `diagnosis` 实现不进入默认训练路径。

本阶段已恢复并验证两个核心模块，采用各自原生划分；共同划分与实际告警窗口的衔接仍需单独实现和验证。详见 [核心恢复记录](DART_CORE_RESTORATION.md) 和 [使用说明](README.md)。

D1现有原始标注与REACR案例表都只有 `timestamp,level,cmdb_id,failure_type`，没有故障结束/恢复字段。REACR原D1配置以标注时刻t为中心取 `[t−300,t+300)` 的案例观测范围，标签是根因候选集合；v0.2不再将这类观测范围改成逐桶真实异常持续标签。
