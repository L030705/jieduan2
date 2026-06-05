# 阶段1：负迁移验证实验 (Phase 1: Negative Transfer Validation)

## 项目摘要
本项目是多变量时间序列预测的病理学诊断框架。核心目标是验证“负迁移 (Negative Transfer)”现象：在工业时间序列（如油温 OT）预测中，强制的全局特征融合（如 iTransformer）不仅无法提供协同增益，反而会引发严重的特征投毒，导致其性能劣于纯净的单变量基线（Self-only）。

## 核心分析脚本 (OT-Only 靶标对齐)
- `evaluate.py`: 宏观全景评估。
- `condition_analysis.py`: 细粒度工况切片。
- `horizon_analysis.py`: 预测步长时间衰减效应分析。
- `lovo_analysis.py`: 基于 LOVO 的协变量级物理归因。
- `find_failure_cases.py`: 极端负迁移样本挖掘。

## 快速复现
包含基础数据集 ETTh1。直接运行 `scripts/` 下的脚本即可生成完整图表。