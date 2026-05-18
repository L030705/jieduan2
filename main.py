import torch
from torch.utils.data import DataLoader
from datasets.etth1_dataset import Dataset_ETT_hour

# 1. 模拟配置参数
# 严格执行阶段 0 的要求：seq_len=96, pred_len=96 [cite: 97, 98]
batch_size = 32
size = [96, 48, 96]  # [seq_len, label_len, pred_len]

# 2. 实例化数据集 (以测试集为例)
# 确保数据文件已放在 ./data/ETTh1.csv
data_set = Dataset_ETT_hour(
    root_path='./data/',
    flag='test', 
    size=size,
    data_path='ETTh1.csv'
)

# 3. 创建 DataLoader
data_loader = DataLoader(
    data_set,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    drop_last=True
)

# 4. 验证输出标志
for i, (batch_x, batch_y) in enumerate(data_loader):
    # 预期输出: 
    # torch.Size([32, 96, 7]) torch.Size([32, 96, 7]) 
    # (注：ETTh1 包含 7 个特征列)
    print(f"Batch {i+1}:")
    print(f"  x.shape: {batch_x.shape}")
    print(f"  y.shape: {batch_y.shape}")
    
    # 我们只看第一个 batch 的结果进行确认
    if i == 0:
        break