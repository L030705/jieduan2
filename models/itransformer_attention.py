# models/itransformer_attention.py

import torch
import torch.nn as nn


# ============================================================
# 1. Encoder Layer：支持逐头Attention输出
# ============================================================
class EncoderLayer(nn.Module):
    """
    iTransformer Encoder Layer。

    输入：
        x: [Batch, Channels, d_model]

    当return_attn=True时返回：
        attention: [Batch, Heads, Query Channels, Key Channels]
    """

    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        dropout
    ):
        super(EncoderLayer, self).__init__()

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)

        self.self_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(
                self.d_model,
                d_ff
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                d_ff,
                self.d_model
            )
        )

        self.norm1 = nn.LayerNorm(
            self.d_model
        )

        self.norm2 = nn.LayerNorm(
            self.d_model
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x,
        return_attn=False
    ):
        """
        Parameters
        ----------
        x:
            [B, C, d_model]

        return_attn:
            False：只计算预测，不保留Attention；
            True：返回逐头Attention。

        Returns
        -------
        x:
            [B, C, d_model]

        attn_weights:
            return_attn=True时：
            [B, H, C, C]

            其中：
            attn_weights[b, h, i, j]
            表示第b个样本、第h个注意力头中，
            Query变量i对Key变量j的注意力。

            return_attn=False时为None。
        """

        if x.ndim != 3:
            raise RuntimeError(
                "EncoderLayer输入必须是三维张量"
                "[Batch, Channels, d_model]，"
                f"实际形状为：{tuple(x.shape)}"
            )

        if x.shape[-1] != self.d_model:
            raise RuntimeError(
                "EncoderLayer输入的最后一维与d_model不一致：\n"
                f"输入形状：{tuple(x.shape)}\n"
                f"d_model：{self.d_model}"
            )

        if return_attn:
            # 关闭各Head平均，保留逐头Attention：
            # [B, H, C, C]
            attn_out, attn_weights = self.self_attention(
                query=x,
                key=x,
                value=x,
                need_weights=True,
                average_attn_weights=False
            )
        else:
            # 普通训练和预测时不生成Attention矩阵，
            # 可以减少计算和显存开销。
            attn_out, _ = self.self_attention(
                query=x,
                key=x,
                value=x,
                need_weights=False
            )

            attn_weights = None

        # Attention残差连接
        x = self.norm1(
            x + self.dropout(attn_out)
        )

        # Feed-forward Network
        ffn_out = self.ffn(x)

        # FFN残差连接
        x = self.norm2(
            x + self.dropout(ffn_out)
        )

        return x, attn_weights


# ============================================================
# 2. iTransformer Attention输出版本
# ============================================================
class Model(nn.Module):
    """
    与基础iTransformer参数结构兼容的Attention提取版本。

    不增加新的可学习参数，因此在模型层名称和维度一致时，
    可以直接加载原Stage 2训练得到的iTransformer checkpoint。

    Attention中的变量顺序严格等于输入x的通道顺序，
    即Dataset_ETT_hour_Stage2.feature_names。
    """

    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = int(
            configs.seq_len
        )

        self.pred_len = int(
            configs.pred_len
        )

        self.d_model = int(
            configs.d_model
        )

        self.enc_in = int(
            configs.enc_in
        )

        self.n_heads = int(
            configs.n_heads
        )

        self.e_layers = int(
            configs.e_layers
        )

        # ----------------------------------------------------
        # 每个变量的历史序列：
        # seq_len -> d_model
        # ----------------------------------------------------
        self.projector = nn.Linear(
            self.seq_len,
            self.d_model
        )

        # ----------------------------------------------------
        # 变量Token之间的Transformer Encoder
        # ----------------------------------------------------
        d_ff = self.d_model * 4

        self.encoder = nn.ModuleList([
            EncoderLayer(
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=d_ff,
                dropout=configs.dropout
            )
            for _ in range(self.e_layers)
        ])

        # ----------------------------------------------------
        # 每个变量Token：
        # d_model -> pred_len
        # ----------------------------------------------------
        self.predictor = nn.Linear(
            self.d_model,
            self.pred_len
        )

    def forward(
        self,
        x,
        return_attn=False
    ):
        """
        Parameters
        ----------
        x:
            [Batch, seq_len, Channels]

        return_attn:
            False：
                返回预测结果：
                [Batch, pred_len, Channels]

            True：
                返回：
                predictions,
                attention_list

                attention_list长度为e_layers；
                每一层的形状为：
                [Batch, Heads, Channels, Channels]
        """

        if x.ndim != 3:
            raise RuntimeError(
                "模型输入必须是三维张量"
                "[Batch, seq_len, Channels]，"
                f"实际形状为：{tuple(x.shape)}"
            )

        if x.shape[1] != self.seq_len:
            raise RuntimeError(
                "输入序列长度与配置seq_len不一致：\n"
                f"输入形状：{tuple(x.shape)}\n"
                f"配置seq_len：{self.seq_len}"
            )

        if x.shape[2] != self.enc_in:
            raise RuntimeError(
                "输入通道数与配置enc_in不一致：\n"
                f"输入通道数：{x.shape[2]}\n"
                f"配置enc_in：{self.enc_in}"
            )

        # ----------------------------------------------------
        # [B, seq_len, C]
        # -> [B, C, seq_len]
        #
        # 这里只交换维度，不会改变变量之间的先后顺序。
        # ----------------------------------------------------
        x = x.permute(
            0,
            2,
            1
        )

        # [B, C, seq_len] -> [B, C, d_model]
        x = self.projector(x)

        attention_list = []

        for layer in self.encoder:
            x, attention = layer(
                x,
                return_attn=return_attn
            )

            if return_attn:
                if attention is None:
                    raise RuntimeError(
                        "请求返回Attention，"
                        "但EncoderLayer返回了None。"
                    )

                if attention.ndim != 4:
                    raise RuntimeError(
                        "逐头Attention必须为四维："
                        "[Batch, Heads, Channels, Channels]，"
                        f"实际形状为：{tuple(attention.shape)}"
                    )

                if attention.shape[1] != self.n_heads:
                    raise RuntimeError(
                        "Attention头数与配置不一致：\n"
                        f"实际头数：{attention.shape[1]}\n"
                        f"配置头数：{self.n_heads}"
                    )

                if (
                    attention.shape[2] != self.enc_in
                    or attention.shape[3] != self.enc_in
                ):
                    raise RuntimeError(
                        "Attention变量维度与enc_in不一致：\n"
                        f"Attention形状：{tuple(attention.shape)}\n"
                        f"enc_in：{self.enc_in}"
                    )

                attention_list.append(
                    attention
                )

        # [B, C, d_model] -> [B, C, pred_len]
        dec_out = self.predictor(x)

        # [B, C, pred_len] -> [B, pred_len, C]
        output = dec_out.permute(
            0,
            2,
            1
        )

        if return_attn:
            if len(attention_list) != self.e_layers:
                raise RuntimeError(
                    "保存的Attention层数与e_layers不一致：\n"
                    f"保存层数：{len(attention_list)}\n"
                    f"配置层数：{self.e_layers}"
                )

            return output, attention_list

        return output