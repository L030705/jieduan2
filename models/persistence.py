# models/persistence.py
import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Persistence Model (Naive Baseline)
    直接将输入序列的最后一个时间步的值，复制 pred_len 次作为预测输出。
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len

    def forward(self, x):
        # x shape: [Batch, seq_len, features]
        # 截取最后一个步长: [Batch, 1, features]
        last_step = x[:, -1:, :]
        # 复制 pred_len 次: [Batch, pred_len, features]
        out = last_step.repeat(1, self.pred_len, 1)
        return out