import torch
import torch.nn as nn

class Model(nn.Module):
    """
    绝对物理隔离模型：把多变量 [B, L, D] 强行拆解成 B*D 个单变量序列进行独立预测。
    """
    def __init__(self, configs):  # <--- 核心修改：统一接收 configs 对象
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        
        # input_dim = 1, 完全没有 D 的参与，纯自回归
        self.linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        # x shape: [Batch, Seq_len, Dim]
        B, L, D = x.shape
        
        # 将 D 维度融合到 Batch 维度进行隔离
        x_flat = x.transpose(1, 2).reshape(-1, L)
        
        # 独立线性映射
        out_flat = self.linear(x_flat)
        
        # 重新组装回多变量格式
        out = out_flat.reshape(B, D, self.pred_len).transpose(1, 2)
        return out