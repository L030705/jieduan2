import torch
from torch.utils.data import DataLoader
from datasets.etth1_dataset import Dataset_ETT_hour


# 1. 模拟配置参数
# 严格执行阶段 0 的要求：seq_len=96, pred_len=96 
batch_size = 32
size = [96, 48, 96]  # [seq_len, label_len, pred_len]

# 2. 实例化数据集 (以测试集为例)
# 确保数据文件已放在 ./data/ETTh1.csv
data_set = Dataset_ETT_hour(
    root_path='./data/',
    flag='test', 
    size=size,
    data_path='ETTh1.csv',
    features='S',  # <--- 狙击指令：S 代表 Single (单变量)
    target='OT'    # <--- 锁定目标：只留 OT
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
print("\n" + "="*50)
print("🎯 启动数据管道单元测试 (OT-Only 单变量)")
print("="*50)

for i, (batch_x, batch_y) in enumerate(data_loader):
    # 预期输出: 
    # x.shape: torch.Size([32, 96, 1]) 
    # y.shape: torch.Size([32, 96, 1]) 
    print(f"Batch {i+1}:")
    print(f"  x.shape: {batch_x.shape}")
    print(f"  y.shape: {batch_y.shape}")

    # 我们只看第一个 batch 的结果进行确认
    if i == 0:
        if batch_x.shape[-1] == 1:
            print("\n✅ 测试完美通过！提货员成功切出了 1 维纯粹数据！你可以放心去跑 train.py 了！")
        else:
            print(f"\n🚨 警告！维度不对！当前维度是 {batch_x.shape[-1]}，请检查 etth1_dataset.py 是否保存！")
        break