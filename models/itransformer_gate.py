import torch
import torch.nn as nn

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super(EncoderLayer, self).__init__()
        # batch_first=True, 输入形状为 [Batch, Tokens, d_model]
        # 在 iTransformer 中，Tokens 的数量就是变量(特征)的数量 Channel
        self.self_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, C, d_model]
        attn_out, _ = self.self_attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class Model(nn.Module):
    """
    iTransformer 基础实现 (带极简全局静态 Gate 与权重侦察接口)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model

        # ========== 【核心改装：最简全局静态门】 ==========
        # 初始化为全 1，经过 sigmoid 后约为 0.73，允许模型在训练中上下调节权重
        # configs.enc_in 代表输入的变量数量 (Channel 数)
        self.gate = nn.Parameter(torch.ones(configs.enc_in))
        # ==================================================

        # 1. Embedding: 把每个变量的历史时间序列 (seq_len) 投影为 d_model 维度
        self.projector = nn.Linear(self.seq_len, self.d_model)

        # 2. Transformer Encoder: 在变量(特征)之间进行多头注意力交互
        d_ff = self.d_model * 4
        self.encoder = nn.ModuleList([
            EncoderLayer(self.d_model, configs.n_heads, d_ff, configs.dropout)
            for _ in range(configs.e_layers)
        ])

        # 3. Predictor: 把交互后的 d_model 维度重新投影回预测长度 pred_len
        self.predictor = nn.Linear(self.d_model, self.pred_len)

    def forward(self, x):
        # x shape: [Batch, seq_len, Channels]
        
        # ========== 【第一道防线：物理信息截断】 ==========
        # self.gate 形状为 [Channels]
        # torch.sigmoid 确保放行权重永远在 (0, 1) 之间
        # PyTorch 会自动在最后一步进行广播：[Batch, seq_len, Channels] * [Channels]
        gate_weights = torch.sigmoid(self.gate)
        x = x * gate_weights
        # ==================================================

        # 将序列长度维度移到最后 -> [Batch, Channels, seq_len]
        # 这样每个 Channel 的完整序列就成为了一个独立向量
        x = x.permute(0, 2, 1) 
        
        # 投影 -> [Batch, Channels, d_model]
        x_enc = self.projector(x)
        
        # 通过 Encoder 进行变量间关联学习
        for layer in self.encoder:
            x_enc = layer(x_enc)
            
        # 预测 -> [Batch, Channels, pred_len]
        dec_out = self.predictor(x_enc)
        
        # 换回标准输出形状 -> [Batch, pred_len, Channels]
        return dec_out.permute(0, 2, 1)

    # ========== 【新增侦察接口：一键提取 Gate 权重】 ==========
    def get_gate_weights(self):
        """
        返回经过 sigmoid 激活后的门控权重，并脱离计算图转移至 CPU。
        可直接用于 print 或转换为 numpy 绘制柱状图分析特征放行率。
        """
        return torch.sigmoid(self.gate).detach().cpu()
    # ==========================================================