# datasets/etth1_dataset.py
import os
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 data_path='ETTh1.csv', target='OT', scale=True):
        # size 传入应为 [seq_len, label_len, pred_len]，例如 [96, 48, 96]
        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        
        self.target = target
        self.scale = scale
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # 1. 计算 7:1:2 的边界点
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_val = len(df_raw) - num_train - num_test
        
        # 边界数组: [训练起始, 验证起始, 测试起始, 结束]
        border1s = [0, num_train, num_train + num_val]
        border2s = [num_train, num_train + num_val, len(df_raw)]
        
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # 2. 提取数据列 (跳过第一列 date)
        cols_data = df_raw.columns[1:]
        df_data = df_raw[cols_data]

        # 3. 归一化逻辑：只在训练集上 fit
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # 4. 截取对应集合的数据
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        # 这里的索引逻辑保证了 x 的长度为 seq_len，y 的后半段为 pred_len
        s_begin = index
        s_end = s_begin + self.seq_len
        
        # 为了保证 y 包含足够的长度供切片，y 的起始范围需要覆盖 [seq_len - label_len : seq_len + pred_len]
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        # 统一输出格式: x[B, 96, D], y[B, 96, D]
        # 根据你的要求，y 只取最后的预测长度部分
        return seq_x, seq_y[-self.pred_len:]

    def __len__(self):
        # 减去窗口长度，防止越界
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)