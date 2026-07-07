import torch
import torch.nn as nn

class moving_avg(nn.Module):
    """
    滑动平均模块 (Moving average block to highlight the trend of time series)
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # 序列两端 padding，保证 sequence length 不变
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size // 2), 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class series_decomp(nn.Module):
    """
    序列分解模块 (Series decomposition block)
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class Model(nn.Module):
    """
    Decomposition-Linear (DLinear)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # Decomp 模块，通常 kernel_size 取 25 左右
        kernel_size = 25
        self.decomp = series_decomp(kernel_size)

        # 针对每个变量独立映射 (Channel Independence 思想)
        self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        # x shape: [Batch, Input length, Channel]
        
        # 1. 序列分解
        seasonal_init, trend_init = self.decomp(x)
        
        # 2. 维度转换，准备送入 Linear 层
        # PyTorch 的 nn.Linear 是作用在最后一个维度的，所以要把长度维放到最后
        seasonal_init = seasonal_init.permute(0, 2, 1)  # [B, C, seq_len]
        trend_init = trend_init.permute(0, 2, 1)        # [B, C, seq_len]
        
        # 3. 线性映射
        seasonal_output = self.Linear_Seasonal(seasonal_init) # [B, C, pred_len]
        trend_output = self.Linear_Trend(trend_init)          # [B, C, pred_len]

        # 4. 组合并转回标准维度
        x = seasonal_output + trend_output
        return x.permute(0, 2, 1) # 返回 shape: [B, pred_len, C]