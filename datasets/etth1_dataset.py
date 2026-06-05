# datasets/etth1_dataset.py
import os
import sys
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))
# 1. 【新增】引入你在 utils/condition_builder.py 中写好的打标函数
from utils.condition_builder import add_condition_meta

class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 data_path='ETTh1.csv',features='M', target='OT', scale=True):
        # size 传入应为 [seq_len, label_len, pred_len]，例如 [96, 48, 96]
        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features # <--- 新增这一行，把指令存下来
        self.target = target
        self.scale = scale
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # ==================== 【修改点 1：工况打标与特征隔离】 ====================
        # 1. 先把原始的纯物理特征列名备份下来（跳过第一列 date）
        # 这样可以确保后面追加的 5 个工况标签列，不会被误当成特征输入给模型或做归一化
        cols_data = df_raw.columns[1:].tolist()
        
        # 2. 调用打标函数，为 df_raw 原位追加 5 个工况列
        df_raw = add_condition_meta(df_raw, train_ratio=0.7, temp_col='OT', load_col='OT')
        # =========================================================================

        # 计算 7:1:2 的边界点
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_val = len(df_raw) - num_train - num_test
        
        # 边界数组: [训练起始, 验证起始, 测试起始, 结束]
        border1s = [0, num_train, num_train + num_val]
        border2s = [num_train, num_train + num_val, len(df_raw)]
        
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # 3. 提取数据列：这里严格使用前面备份的纯物理特征列名，实现完美解耦
        # 修改后：
        if self.features == 'M' or self.features == 'MS':
            df_data = df_raw[cols_data]      # 拿 7 维全列
        elif self.features == 'S':
            df_data = df_raw[[self.target]]  # 只拿 OT 这 1 列

        # 4. 归一化逻辑：只在训练集上 fit
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # 5. 截取对应集合的数据
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        
        # ==================== 【修改点 2：同步切分并保存工况元数据】 ====================
        # 提取工况标签列
        meta_cols = ['is_weekend', 'is_holiday', 'temperature_level', 'is_peak', 'is_ramp']
        # 同样根据 border1:border2 截取当前集合（例如 test 集）的工况，保持时间轴绝对对齐
        # reset_index 保证后续在 evaluate 脚本里用行索引 index 访问时不会错位
        self.sample_meta = df_raw[meta_cols].iloc[border1:border2].reset_index(drop=True)
        # ==============================================================================

    def __getitem__(self, index):
        # 这里的索引和返回逻辑 100% 保持原样，完全不破坏原有的 train.py 训练流程
        s_begin = index
        s_end = s_begin + self.seq_len
        
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        return seq_x, seq_y[-self.pred_len:]

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)