# models/patchtst.py
import torch
import torch.nn as nn

class Model(nn.Module):
    """
    PatchTST 极简实现 (Channel Independence + Patching)
    严格遵守设定参数，不添加多余的 norm 或 dropout 冗余层
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.d_model = configs.d_model

        # 计算 Patch 的数量
        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 1)
        
        # 1. 局部特征嵌入 (Value Embedding)
        self.value_embedding = nn.Linear(self.patch_len, self.d_model)
        
        # 2. 位置编码 (Position Embedding) - 可学习的绝对位置编码
        self.position_embedding = nn.Parameter(torch.randn(1, self.patch_num, self.d_model))

        # 3. Transformer 编码器 (作用于 Patch 之间)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=configs.n_heads, 
            dim_feedforward=self.d_model * 4, 
            dropout=0.1,  # 使用标准 0.1 防止过拟合
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)

        # 4. 预测头 (Flatten + Linear)
        # 将所有 patch 的 d_model 特征展平，直接映射到 pred_len
        self.head = nn.Linear(self.d_model * self.patch_num, self.pred_len)

    def forward(self, x):
        # x shape: [Batch, seq_len, Channels]
        B, L, M = x.shape

        # 核心：Channel Independence (CI)
        # 把不同变量的数据全部叠到 Batch 维度上，相当于 Batch 变成了 B * M
        # 此时输出 shape: [B * M, seq_len]
        x = x.permute(0, 2, 1).contiguous().view(B * M, L)

        # 核心：Patching 机制
        # 利用 unfold 沿着时间维度滑动切出 patch
        # 输出 shape: [B * M, patch_num, patch_len]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)

        # 投影到 d_model: [B * M, patch_num, d_model]
        x_enc = self.value_embedding(patches)
        
        # 加上位置编码 (利用广播机制应用到所有 Batch 和 Channel)
        x_enc = x_enc + self.position_embedding

        # 送入 Transformer 学习 Patch 之间的时序依赖
        # 输出 shape: [B * M, patch_num, d_model]
        enc_out = self.encoder(x_enc)

        # 展平: [B * M, patch_num * d_model]
        enc_out = enc_out.view(B * M, -1)
        
        # 线性预测: [B * M, pred_len]
        dec_out = self.head(enc_out)

        # 恢复回原本的形状: [Batch, pred_len, Channels]
        dec_out = dec_out.view(B, M, self.pred_len).permute(0, 2, 1).contiguous()
        
        return dec_out