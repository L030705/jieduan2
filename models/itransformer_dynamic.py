# models/itransformer_dynamic.py
import torch
import torch.nn as nn

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super(EncoderLayer, self).__init__()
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
        attn_out, _ = self.self_attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class Model(nn.Module):
    """
    iTransformer Stage 4 终极形态：Condition-aware Dynamic Gating (全样本完备版)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.enc_in = configs.enc_in  # 变量维度 (7)

        # ========== 【神经中枢：动态工况感知门控网络】 ==========
        gate_hidden = self.d_model 
        self.dynamic_gate = nn.Sequential(
            nn.Linear(self.enc_in, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.enc_in),
            nn.Sigmoid()  # 确保权重锁定在 0~1 之间
        )
        # ========================================================

        # 1. Embedding
        self.projector = nn.Linear(self.seq_len, self.d_model)

        # 2. Transformer Encoder
        d_ff = self.d_model * 4
        self.encoder = nn.ModuleList([
            EncoderLayer(self.d_model, configs.n_heads, d_ff, configs.dropout)
            for _ in range(configs.e_layers)
        ])

        # 3. Predictor
        self.predictor = nn.Linear(self.d_model, self.pred_len)
        
        # ========== 🚨 【全样本数据流核心改造】 ==========
        # 初始化全局缓存列表，杜绝 Batch 覆盖风险
        self._gate_history = []

    def forward(self, x):
        # x shape: [Batch, seq_len, Channels]
        
        # ========== 【火力网启动：动态感知与实时拦截】 ==========
        # 1. Pooling (当前选用时间轴均值池化): [Batch, seq_len, Channels] -> [Batch, Channels]
        current_condition = torch.mean(x, dim=1) 
        
        # 2. MLP 审讯生成当前 Batch 专属的动态门控权重: [Batch, Channels]
        gate_weights = self.dynamic_gate(current_condition)
        
        # 3. 核心机制：在评估或测试模式下，全量捕获门控历史，绝不漏掉一个样本！
        if not self.training:
            # 剥离计算图，移至 CPU，防止显存爆炸，[Batch, Channels]
            self._gate_history.append(gate_weights.detach().cpu())
        
        # 4. 广播相乘，实施逐样本动态截断: [Batch, seq_len, Channels] * [Batch, 1, Channels]
        x = x * gate_weights.unsqueeze(1)
        # ========================================================
        
        # 换轴进入 iTransformer 核心表征空间
        x = x.permute(0, 2, 1) 
        x_enc = self.projector(x)
        
        for layer in self.encoder:
            x_enc = layer(x_enc)
            
        dec_out = self.predictor(x_enc)
        return dec_out.permute(0, 2, 1)

    # ========== ⚖️ 【终极侦察接口：一键拼接并清空历史】 ==========
    def get_gate_weights(self):
        """
        全量收集整个测试集/验证集的所有历史门控权重。
        返回形状: [N_samples, 7] 的完整张量，完美支持后续的 Regime Analysis。
        """
        if len(self._gate_history) == 0:
            print("⚠️ 警告: 门控历史缓冲区为空！返回默认全放行权重。")
            return torch.ones(1, self.enc_in)
            
        # 将列表中所有 Batch 的 Tensor 在样本维度(dim=0)上进行完美拼接
        # 例如: 168个Batch * [16, 7] -> [2688, 7]
        full_gate_matrix = torch.cat(self._gate_history, dim=0)
        
        return full_gate_matrix

    def clear_gate_history(self):
        """
        一键清空历史缓冲区。
        在训练流水线中，每次开启新一轮 Val 或 Test 循环前调用，确保数据纯净。
        """
        self._gate_history = []
    # ==========================================================