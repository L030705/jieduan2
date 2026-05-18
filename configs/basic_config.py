import torch

class BaseConfig:
    """阶段 0：强制统一的基础参数（所有实验的共性）"""
    # 数据与切分
    root_path = './data/'
    data_path = 'ETTh1.csv'
    seq_len = 96
    label_len = 48  # <-- 把这行补回来！
    pred_len = 96
    
    # 统一的训练策略
    batch_size = 32
    train_epochs = 50
    learning_rate = 1e-3
    patience = 5
    
    # 设备与记录
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    wandb_project = "Electricity_Load_Project"

class PersistenceConfig(BaseConfig):
    """Persistence 特有配置"""
    model_name = 'Persistence'

class DLinearConfig(BaseConfig):
    """DLinear 特有配置（可以在这里覆盖基类的参数进行消融）"""
    model_name = 'DLinear'
    # 如果做消融实验想改 lr，可以直接在这里重写，不影响其他模型
    # learning_rate = 1e-4 
    enc_in = 14
    kernel_size = 25

# 在 configs/basic_config.py 底部追加以下内容：

class iTransformerConfig(BaseConfig):
    """iTransformer 特有配置与参数覆盖"""
    model_name = 'iTransformer'
    
    # 覆盖基础参数
    batch_size = 16
    learning_rate = 1e-4
    
    # 专属超参数
    d_model = 64
    n_heads = 4
    e_layers = 2
    dropout = 0.1

# 在 configs/basic_config.py 底部追加：

class PatchTSTConfig(BaseConfig):
    """PatchTST 特有配置"""
    model_name = 'PatchTST'
    
    # 按照你的要求覆盖基础参数
    batch_size = 8
    learning_rate = 1e-4
    
    # Patching 专属超参数
    patch_len = 16
    stride = 8
    d_model = 64
    n_heads = 4
    e_layers = 2

# 在 configs/basic_config.py 底部追加：

class AGCRNConfig(BaseConfig):
    """AGCRN (Model B: 强制图关系基线) 特有配置"""
    model_name = 'AGCRN'
    
    # 覆盖基础参数 (AGCRN 是 RNN 架构，收敛需要更稳定的学习率)
    batch_size = 32
    learning_rate = 1e-3
    
    # AGCRN 专属超参数
    enc_in = 14         # ETTh1 的变量数量 (节点数)
    rnn_units = 64      # GRU 隐藏层维度
    embed_dim = 10      # 节点嵌入维度 (决定了生成的关系图的表达能力)

# 在 configs/basic_config.py 底部追加：

class MTGNNConfig(BaseConfig):
    """MTGNN (Model B: 图卷积基线) 特有配置"""
    model_name = 'MTGNN'
    
    # MTGNN 因为使用 TCN 容易过拟合，适当减小 batch 和 lr
    batch_size = 16
    learning_rate = 1e-4
    
    enc_in = 14
    mtgnn_channels = 16 # 隐藏层通道数

def get_exp_config(name):
    configs = {
        'persistence': PersistenceConfig,
        'dlinear': DLinearConfig,
        'itransformer': iTransformerConfig,
        'patchtst': PatchTSTConfig,
        'agcrn': AGCRNConfig,
        'mtgnn': MTGNNConfig,  # <--- 注册 MTGNN
    }
    return configs[name.lower()]