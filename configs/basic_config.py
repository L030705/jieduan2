import torch

class BaseConfig:
    """阶段 0：强制统一的基础参数（所有实验的共性）"""
    # ------------------
    # 1. 数据与切分
    # ------------------
    root_path = './data/'
    data_path = 'ETTh1.csv'
    features = 'M'       # <--- 加上这一行！M 代表 Multivariate (多变量默认值)
    seq_len = 96
    label_len = 48  
    pred_len = 96
    
    # ------------------
    # 2. 核心维度锁死 (彻底杜绝 14 维污染)
    # ------------------
    enc_in = 7   # 编码器输入维度
    dec_in = 7   # 解码器输入维度
    c_out = 7    # 最终输出预测维度
    
    # ------------------
    # 3. 统一的训练策略
    # ------------------
    batch_size = 32
    train_epochs = 50
    learning_rate = 1e-3
    patience = 5
    
    # ------------------
    # 4. 设备与记录
    # ------------------
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    wandb_project = "Electricity_Load_Project"


class PersistenceConfig(BaseConfig):
    """Persistence 特有配置"""
    model_name = 'Persistence'


class DLinearConfig(BaseConfig):
    """DLinear 特有配置"""
    model_name = 'DLinear'
    kernel_size = 25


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


class PatchTSTConfig(BaseConfig):
    """PatchTST 特有配置"""
    model_name = 'PatchTST'
    # 覆盖基础参数
    batch_size = 8
    learning_rate = 1e-4
    # Patching 专属超参数
    patch_len = 16
    stride = 8
    d_model = 64
    n_heads = 4
    e_layers = 2


class AGCRNConfig(BaseConfig):
    """AGCRN (Model B: 强制图关系基线) 特有配置"""
    model_name = 'AGCRN'
    # 覆盖基础参数
    batch_size = 8
    learning_rate = 5e-4
    # AGCRN 专属超参数
    rnn_units = 64      # GRU 隐藏层维度
    embed_dim = 10      # 节点嵌入维度


class MTGNNConfig(BaseConfig):
    """MTGNN (Model B: 图卷积基线) 特有配置"""
    model_name = 'MTGNN'
    # 覆盖基础参数
    batch_size = 16
    learning_rate = 1e-4
    # MTGNN 专属超参数
    mtgnn_channels = 16 # 隐藏层通道数


class StrictSelfOnlyConfig(BaseConfig):
    """Model A: 纯物理隔离基线 (严格切断变量交互)"""
    model_name = 'self_only'
    # 覆盖基础参数
    batch_size = 32
    learning_rate = 1e-3


class iTransformer_1D_Config(iTransformerConfig):
    """专门用于 U vs M 终极验证的 OT-only 单变量配置"""
    model_name = 'iTransformer_1D'
    
    # 强制锁死为 1 维 (只输入 OT, 只输出 OT)
    enc_in = 1
    dec_in = 1
    c_out = 1
    
    # 告诉 Dataset 只取一列数据
    features = 'S'  # S 代表 Single (Univariate)

class iTransformerAttentionConfig(iTransformerConfig):
    """专门用于提取 Attention Map 的 iTransformer 侦察机配置"""
    model_name = 'itransformer_attention'  # 必须与 models/itransformer_attention.py 的文件名完美对应

class iTransformerGateConfig(iTransformerConfig):
    """专门用于 Stage 3 验证的极简静态全局门控模型配置"""
    model_name = 'itransformer_gate'  # 必须与 models/itransformer_gate.py 的文件名完美对应

class iTransformerDynamicConfig(iTransformerConfig):
    """Stage 4: 动态门控模型"""
    model_name = 'itransformer_dynamic'  # 必须与上面的文件名一致


def get_exp_config(name):
    configs = {
        'persistence': PersistenceConfig,
        'dlinear': DLinearConfig,
        'itransformer': iTransformerConfig,
        'patchtst': PatchTSTConfig,
        'agcrn': AGCRNConfig,
        'mtgnn': MTGNNConfig,
        'self_only': StrictSelfOnlyConfig,
        'itransformer_1d': iTransformer_1D_Config,
        'itransformer_attention': iTransformerAttentionConfig, 
        'itransformer_gate': iTransformerGateConfig,  # <--- 新增这一行！
        'itransformer_dynamic': iTransformerDynamicConfig
    }
    return configs[name.lower()]