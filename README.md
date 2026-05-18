# 🚀 工业非平稳多变量时序预测：统一实验基座 (Phase 0)

本项目旨在为多变量时间序列预测 (Multivariate Time Series Forecasting) 建立一个绝对公平、高度受控的基准测试框架（Baseline Framework）。

与传统的庞大集成库不同，本框架通过物理锁死超参数（`seq_len`, `pred_len`, `batch_size` 等），严格对齐数据集切分，并内嵌深度多维评估脚本（Overall, Horizon-wise, Variable-wise, Peak-period），旨在精准解剖和量化不同网络架构在面对**非平稳极端工况**时的真实表现与退化机制。

## 🛠️ 项目结构

```text
├── configs/
│   └── basic_config.py       # 全局统一配置与超参数控制中心
├── datasets/
│   └── etth1_dataset.py      # 标准化 DataLoader (严格 7:1:2 切分，Normalization 仅 fit Train)
├── models/
│   ├── dlinear.py            # 纯线性独立通道基线
│   ├── patchtst.py           # 深度独立通道基线 (CI + Patching)
│   ├── itransformer.py       # 全局变量交互基线 (Attention)
│   ├── agcrn.py              # 动态图卷积基线 (自适应图 + RNN)
│   └── mtgnn.py              # 图学习基线 (自适应图 + TCN)
├── scripts/
│   ├── train.py              # 标准化训练与早停脚本
│   └── evaluate.py           # 🏆 全维度深度评估与可视化脚本
└── README.md