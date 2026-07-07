# datasets/dataset_stage2.py

import os
import sys

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from utils.condition_builder import add_condition_meta


class Dataset_ETT_hour_Stage2(Dataset):
    """
    Stage 2专用ETTh1数据集。

    核心约束：
    1. 只使用use_cols中指定的物理变量；
    2. 自动将目标变量OT放到最后一个通道；
    3. 模型输入为多变量序列；
    4. 监督标签始终只返回OT；
    5. StandardScaler只在训练集上拟合；
    6. 保存真实输入变量顺序和目标索引；
    7. 不原地修改调用者传入的use_cols列表。
    """

    VALID_FLAGS = {
        "train": 0,
        "val": 1,
        "test": 2
    }

    META_COLUMNS = [
        "is_weekend",
        "is_holiday",
        "temperature_level",
        "is_peak",
        "is_ramp"
    ]

    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        data_path="ETTh1.csv",
        target="OT",
        scale=True,
        use_cols=None
    ):
        super().__init__()

        # ====================================================
        # 1. 基础参数校验
        # ====================================================
        if size is None or len(size) != 3:
            raise ValueError(
                "size必须是[seq_len, label_len, pred_len]，"
                f"当前收到：{size}"
            )

        if flag not in self.VALID_FLAGS:
            raise ValueError(
                f"flag必须是{list(self.VALID_FLAGS.keys())}之一，"
                f"当前收到：{flag}"
            )

        self.seq_len = int(size[0])
        self.label_len = int(size[1])
        self.pred_len = int(size[2])

        if self.seq_len <= 0:
            raise ValueError("seq_len必须大于0。")

        if self.label_len < 0:
            raise ValueError("label_len不能小于0。")

        if self.pred_len <= 0:
            raise ValueError("pred_len必须大于0。")

        self.flag = flag
        self.set_type = self.VALID_FLAGS[flag]

        self.target = str(target)
        self.scale = bool(scale)

        self.root_path = os.path.abspath(root_path)
        self.data_path = data_path

        # ====================================================
        # 2. 安全复制变量列表
        # ====================================================
        # 不能直接写self.use_cols = use_cols，
        # 否则后面的remove/append会修改调用者传入的原列表。
        requested_cols = (
            list(use_cols)
            if use_cols is not None
            else [self.target]
        )

        if len(requested_cols) == 0:
            requested_cols = [self.target]

        if not all(
            isinstance(column, str)
            for column in requested_cols
        ):
            raise TypeError(
                "use_cols中的变量名称必须全部是字符串，"
                f"当前收到：{requested_cols}"
            )

        # 不允许重复变量，防止同一变量被输入两次
        duplicate_columns = sorted({
            column
            for column in requested_cols
            if requested_cols.count(column) > 1
        })

        if duplicate_columns:
            raise ValueError(
                f"use_cols中存在重复变量：{duplicate_columns}"
            )

        # 保存调用者最初请求的变量集合，仅用于追溯
        self.requested_use_cols = list(requested_cols)

        # 如果没有传入OT，自动加入
        if self.target not in requested_cols:
            requested_cols.append(self.target)

        # 强制OT放到最后，其余变量保持原有相对顺序
        self.use_cols = [
            column
            for column in requested_cols
            if column != self.target
        ] + [self.target]

        # 模型真实输入顺序
        self.feature_names = list(self.use_cols)

        # OT在真实输入中的位置
        self.target_idx = self.feature_names.index(
            self.target
        )

        # 输入变量数量
        self.n_features = len(self.feature_names)

        self.__read_data__()

    # ========================================================
    # 3. 读取与处理数据
    # ========================================================
    def __read_data__(self):
        data_file = (
            self.data_path
            if os.path.isabs(self.data_path)
            else os.path.join(
                self.root_path,
                self.data_path
            )
        )

        if not os.path.exists(data_file):
            raise FileNotFoundError(
                f"找不到数据文件：{data_file}"
            )

        df_raw = pd.read_csv(data_file)

        if len(df_raw) == 0:
            raise ValueError(
                f"数据文件为空：{data_file}"
            )

        # ====================================================
        # 3.1 检查物理变量是否真实存在
        # ====================================================
        missing_columns = [
            column
            for column in self.feature_names
            if column not in df_raw.columns
        ]

        if missing_columns:
            raise ValueError(
                "请求的变量在ETTh1.csv中不存在：\n"
                f"缺失变量：{missing_columns}\n"
                f"可用列：{df_raw.columns.tolist()}"
            )

        if self.target not in df_raw.columns:
            raise ValueError(
                f"目标变量{self.target}不在数据集中。"
            )

        # ====================================================
        # 3.2 保存原始时间信息
        # ====================================================
        if "date" in df_raw.columns:
            self.full_timestamps = pd.to_datetime(
                df_raw["date"],
                errors="coerce"
            ).reset_index(drop=True)
        else:
            self.full_timestamps = None

        # ====================================================
        # 3.3 添加工况标签
        # ====================================================
        df_raw = add_condition_meta(
            df_raw,
            train_ratio=0.7,
            temp_col=self.target,
            load_col=self.target
        )

        missing_meta_columns = [
            column
            for column in self.META_COLUMNS
            if column not in df_raw.columns
        ]

        if missing_meta_columns:
            raise ValueError(
                "工况打标后仍缺少以下字段："
                f"{missing_meta_columns}"
            )

        # ====================================================
        # 3.4 严格时间顺序划分：70% / 10% / 20%
        # ====================================================
        total_length = len(df_raw)

        num_train = int(total_length * 0.7)
        num_test = int(total_length * 0.2)
        num_val = total_length - num_train - num_test

        border1s = [
            0,
            num_train,
            num_train + num_val
        ]

        border2s = [
            num_train,
            num_train + num_val,
            total_length
        ]

        self.border1 = border1s[self.set_type]
        self.border2 = border2s[self.set_type]

        self.split_start_index = self.border1
        self.split_end_index = self.border2

        split_length = self.border2 - self.border1

        minimum_required_length = (
            self.seq_len + self.pred_len
        )

        if split_length < minimum_required_length:
            raise ValueError(
                f"{self.flag}集合长度不足以构造滑动窗口：\n"
                f"集合长度：{split_length}\n"
                f"至少需要：seq_len + pred_len "
                f"= {minimum_required_length}"
            )

        # ====================================================
        # 3.5 提取真实输入变量
        # ====================================================
        df_data = df_raw.loc[
            :,
            self.feature_names
        ].copy()

        # 再次确认DataFrame列顺序与真实输入顺序一致
        actual_columns = df_data.columns.tolist()

        if actual_columns != self.feature_names:
            raise RuntimeError(
                "数据列顺序异常：\n"
                f"期望：{self.feature_names}\n"
                f"实际：{actual_columns}"
            )

        # ====================================================
        # 3.6 只使用训练集拟合Scaler
        # ====================================================
        self.scaler = StandardScaler()

        if self.scale:
            train_data = df_data.iloc[
                border1s[0]:border2s[0]
            ]

            self.scaler.fit(
                train_data.to_numpy(
                    dtype=np.float32
                )
            )

            all_data = self.scaler.transform(
                df_data.to_numpy(
                    dtype=np.float32
                )
            ).astype(np.float32)

            self.target_mean = float(
                self.scaler.mean_[self.target_idx]
            )

            self.target_scale = float(
                self.scaler.scale_[self.target_idx]
            )

        else:
            all_data = df_data.to_numpy(
                dtype=np.float32
            )

            self.target_mean = 0.0
            self.target_scale = 1.0

        # ====================================================
        # 3.7 截取当前集合
        # ====================================================
        self.data_x = all_data[
            self.border1:self.border2
        ]

        self.data_y = all_data[
            self.border1:self.border2
        ]

        # 当前集合逐时间点工况元数据
        self.sample_meta = (
            df_raw.loc[
                :,
                self.META_COLUMNS
            ]
            .iloc[self.border1:self.border2]
            .reset_index(drop=True)
        )

        # 当前集合逐时间点时间戳
        if self.full_timestamps is not None:
            self.split_timestamps = (
                self.full_timestamps
                .iloc[self.border1:self.border2]
                .reset_index(drop=True)
            )
        else:
            self.split_timestamps = None

        # ====================================================
        # 3.8 预先生成“预测起点”对齐后的元数据
        # ====================================================
        # 第i个样本：
        # 输入窗口为[i : i + seq_len]
        # 预测起点为i + seq_len
        number_of_samples = (
            len(self.data_x)
            - self.seq_len
            - self.pred_len
            + 1
        )

        forecast_meta_start = self.seq_len
        forecast_meta_end = (
            forecast_meta_start
            + number_of_samples
        )

        self.forecast_meta = (
            self.sample_meta
            .iloc[
                forecast_meta_start:
                forecast_meta_end
            ]
            .reset_index(drop=True)
        )

        if self.split_timestamps is not None:
            self.forecast_timestamps = (
                self.split_timestamps
                .iloc[
                    forecast_meta_start:
                    forecast_meta_end
                ]
                .reset_index(drop=True)
            )
        else:
            self.forecast_timestamps = None

        if len(self.forecast_meta) != number_of_samples:
            raise RuntimeError(
                "预测样本与工况元数据对齐失败：\n"
                f"预测样本数：{number_of_samples}\n"
                f"对齐元数据数：{len(self.forecast_meta)}"
            )

        # ====================================================
        # 3.9 终端信息
        # ====================================================
        print(
            f"[Dataset Stage2 | {self.flag}] "
            f"samples={number_of_samples}, "
            f"features={self.feature_names}, "
            f"target_idx={self.target_idx}"
        )

    # ========================================================
    # 4. 滑动窗口
    # ========================================================
    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(
                f"样本索引越界：{index}，"
                f"合法范围为[0, {len(self) - 1}]"
            )

        input_start = index
        input_end = input_start + self.seq_len

        forecast_start = input_end
        forecast_end = (
            forecast_start + self.pred_len
        )

        # 多变量历史输入：
        # [seq_len, n_features]
        seq_x = self.data_x[
            input_start:input_end
        ]

        # 只返回OT预测目标：
        # [pred_len, 1]
        target_y = self.data_y[
            forecast_start:forecast_end,
            self.target_idx:self.target_idx + 1
        ]

        # 保持与原Stage2脚本兼容：
        # 第三个返回值仍然是当前集合内部的局部样本索引
        local_sample_index = int(index)

        return (
            seq_x,
            target_y,
            local_sample_index
        )

    def __len__(self):
        return (
            len(self.data_x)
            - self.seq_len
            - self.pred_len
            + 1
        )

    # ========================================================
    # 5. 索引与元数据工具
    # ========================================================
    def get_absolute_input_start_index(
        self,
        local_sample_index
    ):
        """
        返回该样本输入窗口在原始CSV中的起始行号。
        """
        return (
            self.split_start_index
            + int(local_sample_index)
        )

    def get_absolute_forecast_start_index(
        self,
        local_sample_index
    ):
        """
        返回该样本首个预测时间点在原始CSV中的行号。
        """
        return (
            self.split_start_index
            + int(local_sample_index)
            + self.seq_len
        )

    def get_all_absolute_forecast_start_indices(self):
        """
        返回当前集合全部预测样本在原始CSV中的预测起始行号。
        """
        return (
            np.arange(
                len(self),
                dtype=np.int64
            )
            + self.split_start_index
            + self.seq_len
        )

    # ========================================================
    # 6. 反归一化
    # ========================================================
    def inverse_transform(self, data):
        """
        对包含全部输入变量的数据进行反归一化。

        data最后一维必须等于n_features。
        支持二维或更高维数组。
        """
        data_array = np.asarray(
            data,
            dtype=np.float64
        )

        if not self.scale:
            return data_array.copy()

        if data_array.shape[-1] != self.n_features:
            raise ValueError(
                "完整反归一化要求最后一维等于输入变量数：\n"
                f"数据形状：{data_array.shape}\n"
                f"输入变量数：{self.n_features}\n"
                f"变量顺序：{self.feature_names}"
            )

        original_shape = data_array.shape

        flattened_data = data_array.reshape(
            -1,
            self.n_features
        )

        restored_data = self.scaler.inverse_transform(
            flattened_data
        )

        return restored_data.reshape(
            original_shape
        )

    def inverse_transform_target(self, target_data):
        """
        只对OT目标变量进行反归一化。

        支持形状：
        [N]
        [N, 1]
        [N, pred_len, 1]
        等任意数组形状。
        """
        target_array = np.asarray(
            target_data,
            dtype=np.float64
        )

        if not self.scale:
            return target_array.copy()

        return (
            target_array * self.target_scale
            + self.target_mean
        )