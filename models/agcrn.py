# models/agcrn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class AVWGCN(nn.Module):
    """
    自适应顶点加权图卷积 (Adaptive Vertex-Weighted Graph Convolution)
    """
    def __init__(self, dim_in, dim_out, embed_dim):
        super(AVWGCN, self).__init__()
        # NAPL: 节点自适应参数学习池
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
        nn.init.xavier_normal_(self.weights_pool)
        nn.init.zeros_(self.bias_pool)

    def forward(self, x, node_embeddings):
        # x shape: [Batch, Nodes, Channels_in]
        # node_embeddings shape: [Nodes, embed_dim]
        
        # 1. 核心：自适应生成变量之间的“关系图” (Adjacency Matrix)
        # 通过节点嵌入的内积学习变量相关性
        A = F.softmax(F.relu(torch.mm(node_embeddings, node_embeddings.transpose(0, 1))), dim=1)
        
        # 2. 为每个节点动态生成卷积权重
        weights = torch.einsum('nd, dio -> nio', node_embeddings, self.weights_pool)
        bias = torch.matmul(node_embeddings, self.bias_pool)
        
        # 3. 图卷积聚合信息
        # 先利用关系图 A 聚合邻居特征
        x_g = torch.einsum("nm, bmc -> bnc", A, x)
        # 再通过动态权重进行特征变换
        out = torch.einsum("bnc, nco -> bno", x_g, weights) + bias
        return out

class AGCRNCell(nn.Module):
    """
    将 GCN 嵌入 GRU 单元
    """
    def __init__(self, node_num, dim_in, dim_out, embed_dim):
        super(AGCRNCell, self).__init__()
        self.hidden_dim = dim_out
        # 遗忘门与更新门
        self.gate = AVWGCN(dim_in + dim_out, 2 * dim_out, embed_dim)
        # 候选状态
        self.update = AVWGCN(dim_in + dim_out, dim_out, embed_dim)

    def forward(self, x, state, node_embeddings):
        state = state.to(x.device)
        input_and_state = torch.cat((x, state), dim=-1)
        
        # 图卷积替代了传统 GRU 里的全连接层
        z_r = torch.sigmoid(self.gate(input_and_state, node_embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(self.update(candidate, node_embeddings))
        
        h = r * state + (1 - r) * hc
        return h

class Model(nn.Module):
    """
    AGCRN 整体架构 (适配当前预测流水线)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.num_nodes = configs.enc_in
        self.input_dim = 1
        self.rnn_units = configs.rnn_units
        self.embed_dim = configs.embed_dim
        self.pred_len = configs.pred_len
        
        # 初始化所有变量的随机嵌入 (这就是模型用来找关系的种子)
        self.node_embeddings = nn.Parameter(torch.randn(self.num_nodes, self.embed_dim), requires_grad=True)
        
        self.agcrn_cell = AGCRNCell(self.num_nodes, self.input_dim, self.rnn_units, self.embed_dim)
        
        # 预测头：将 RNN 的最终隐藏状态直接映射到预测步长
        self.predictor = nn.Linear(self.rnn_units, self.pred_len)

    def forward(self, x):
        # 输入 x: [Batch, seq_len, num_nodes]
        B, L, N = x.shape
        x = x.unsqueeze(-1) # [B, seq_len, N, 1]
        
        # 初始化隐藏状态
        current_state = torch.zeros(B, N, self.rnn_units).to(x.device)
        
        # 时序展开计算 (RNN 特性)
        for t in range(L):
            current_state = self.agcrn_cell(x[:, t, :, :], current_state, self.node_embeddings)
        
        # 取最后一个时间步的隐藏状态进行多步预测: [B, N, rnn_units] -> [B, N, pred_len]
        out = self.predictor(current_state) 
        
        # 转换回流水线标准维度: [Batch, pred_len, Channels]
        return out.transpose(1, 2)