# models/mtgnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphLearning(nn.Module):
    """自适应图学习模块"""
    def __init__(self, num_nodes, node_dim):
        super(GraphLearning, self).__init__()
        # 初始化两种节点嵌入：用于源节点和目标节点
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, node_dim))
        self.nodevec2 = nn.Parameter(torch.randn(num_nodes, node_dim))

    def forward(self):
        # 通过矩阵乘法生成变量间的邻接矩阵，并使用 ReLU 稀疏化，Softmax 归一化
        adj = torch.mm(self.nodevec1, self.nodevec2.T)
        adj = F.relu(adj)
        adj = F.softmax(adj, dim=1)
        return adj

class LayerNorm(nn.Module):
    def __init__(self, num_nodes, channels):
        super(LayerNorm, self).__init__()
        self.norm = nn.LayerNorm([num_nodes, channels])
        
    def forward(self, x):
        # x: [Batch, Channels, Nodes, Time] -> [Batch, Time, Nodes, Channels]
        x = x.permute(0, 3, 2, 1)
        x = self.norm(x)
        return x.permute(0, 3, 2, 1)

class MTGNNBlock(nn.Module):
    """MTGNN 核心层：包含时间卷积 (TCN) 和图卷积 (GCN)"""
    def __init__(self, in_channels, out_channels, num_nodes):
        super(MTGNNBlock, self).__init__()
        
        # TCN: 时间维度上的 1D 卷积 (使用 1x3 卷积核模拟时间滑动)
        self.tcn = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        
        # GCN 特征变换层
        self.gcn_mlp = nn.Linear(out_channels, out_channels)
        
        self.norm = LayerNorm(num_nodes, out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, adj):
        # x shape: [Batch, Channels, Nodes, Time]
        
        # 1. 抽取时间特征 (TCN)
        res = x
        x = self.tcn(x)
        
        # 2. 图特征聚合 (GCN): 在节点维度上与邻接矩阵相乘
        # x 转换为 [B, C, T, N]，以便与 [N, M] 的 adj 进行矩阵乘法
        x_gcn = torch.einsum('bctn,nm->bctm', x.transpose(2, 3), adj)
        x_gcn = x_gcn.transpose(2, 3) # 变回 [B, C, N, T]
        
        # 特征变换
        x_gcn = x_gcn.permute(0, 3, 2, 1) # [B, T, N, C]
        x_gcn = self.gcn_mlp(x_gcn)
        x_gcn = x_gcn.permute(0, 3, 2, 1) # [B, C, N, T]
        
        # 残差连接与归一化
        out = self.relu(x_gcn + x + res)
        out = self.norm(out)
        return out

class Model(nn.Module):
    """MTGNN 极简适配版"""
    def __init__(self, configs):
        super(Model, self).__init__()
        self.num_nodes = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.mtgnn_channels
        
        # 1. 图生成器
        self.graph_learning = GraphLearning(self.num_nodes, node_dim=10)
        
        # 2. 输入投影
        self.start_conv = nn.Conv2d(1, self.channels, kernel_size=(1, 1))
        
        # 3. MTGNN 块 (为防止过拟合，这里只堆叠一层做 Baseline 对比)
        self.block = MTGNNBlock(self.channels, self.channels, self.num_nodes)
        
        # 4. 预测头：压缩通道后，将 seq_len 映射为 pred_len
        self.end_conv = nn.Conv2d(self.channels, 1, kernel_size=(1, 1))
        self.fc = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        # 输入 x: [Batch, seq_len, num_nodes] -> 转换为 [Batch, Channels, num_nodes, seq_len]
        x = x.transpose(1, 2).unsqueeze(1) 
        
        # 生成图
        adj = self.graph_learning()
        
        x = self.start_conv(x)
        x = self.block(x, adj)
        x = self.end_conv(x)
        
        # 预测形状转换: [Batch, 1, num_nodes, seq_len] -> [Batch, seq_len, num_nodes]
        x = x.squeeze(1).transpose(1, 2) 
        
        # 最终时间步映射
        out = self.fc(x.transpose(1, 2)).transpose(1, 2)
        
        return out # [Batch, pred_len, num_nodes]