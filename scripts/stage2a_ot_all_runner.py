# scripts/stage2a_ot_all_runner.py
# Stage 2A：OT_all全变量实验
#
# 使用普通 models/itransformer.py 完成训练。
# 训练完成后，再由 models/itransformer_attention.py
# 加载OT_all_best.pth提取Attention。
#
# 本脚本不会训练itransformer_attention.py。

from __future__ import annotations

import copy
import importlib
import json
import os
import random
import shutil
import sys
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_ROOT = os.path.dirname(
    CURRENT_DIR
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from configs.basic_config import get_exp_config
from datasets.dataset_stage2 import Dataset_ETT_hour_Stage2
from utils.early_stopping import EarlyStopping


# ============================================================
# 1. 实验配置
# ============================================================
SEED = 42

EXPERIMENT_NAME = "OT_all"
TARGET = "OT"

# 调用时的变量集合。
# Dataset_ETT_hour_Stage2会自动把OT移动到最后。
REQUESTED_FEATURES = [
    "OT",
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL"
]

EXPECTED_ACTUAL_ORDER = [
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL",
    "OT"
]

OUTPUT_ROOT = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_ot_all"
)

EXPERIMENT_DIR = os.path.join(
    OUTPUT_ROOT,
    EXPERIMENT_NAME
)

# 用刚重新训练的OT-only结果作为基准
COMPREHENSIVE_SUMMARY_PATH = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_comprehensive",
    "comprehensive_summary_linear.csv"
)


# ============================================================
# 2. 随机性控制
# ============================================================
def set_seed(seed: int = SEED) -> None:
    """
    固定Python、NumPy、PyTorch及CUDA随机性。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """
    固定DataLoader子进程的随机性。
    """
    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# 3. 路径及JSON工具
# ============================================================
def resolve_project_path(path: str) -> str:
    """
    将配置中的相对路径转换为项目根目录下的绝对路径。
    """
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            path
        )
    )


def reset_output_directory() -> None:
    """
    删除旧的OT_all结果，只保留本轮新结果。
    """
    expected_path = os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "stage2a_ot_all"
        )
    )

    actual_path = os.path.abspath(
        OUTPUT_ROOT
    )

    if actual_path != expected_path:
        raise RuntimeError(
            "拒绝删除非预期目录：\n"
            f"实际目录：{actual_path}\n"
            f"允许目录：{expected_path}"
        )

    if os.path.exists(actual_path):
        shutil.rmtree(actual_path)

    os.makedirs(
        EXPERIMENT_DIR,
        exist_ok=True
    )


def to_json_compatible(value: Any) -> Any:
    """
    递归转换成JSON可保存的Python对象。

    支持：
    - dict
    - list / tuple
    - NumPy数组与标量
    - torch.device
    - 普通Python类型
    """
    if isinstance(value, dict):
        return {
            str(key): to_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_json_compatible(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, torch.device):
        return str(value)

    return value


def save_json(
    data: Any,
    file_path: str
) -> None:
    """
    保存字典、列表等任意可转换对象。

    这里已经修复：
    list对象没有items()的问题。
    """
    serializable_data = to_json_compatible(
        data
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            serializable_data,
            file,
            ensure_ascii=False,
            indent=2
        )


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device
) -> None:
    """
    严格加载最佳Checkpoint。
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到最佳Checkpoint：{checkpoint_path}"
        )

    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        state_dict = torch.load(
            checkpoint_path,
            map_location=device
        )

    model.load_state_dict(
        state_dict,
        strict=True
    )


# ============================================================
# 4. 模型输出处理
# ============================================================
def extract_target_prediction(
    model_output: torch.Tensor,
    target_idx: int,
    pred_len: int
) -> torch.Tensor:
    """
    从模型多变量输出中提取OT预测。

    输入：
        [Batch, pred_len, Channels]

    输出：
        [Batch, pred_len, 1]
    """
    if isinstance(model_output, tuple):
        model_output = model_output[0]

    if not torch.is_tensor(model_output):
        raise TypeError(
            "模型输出必须是Tensor，"
            f"当前类型：{type(model_output)}"
        )

    if model_output.ndim != 3:
        raise RuntimeError(
            "模型输出必须为三维："
            "[Batch, Prediction Length, Channels]，"
            f"实际形状：{tuple(model_output.shape)}"
        )

    if model_output.shape[1] < pred_len:
        raise RuntimeError(
            "模型输出时间长度小于pred_len：\n"
            f"输出形状：{tuple(model_output.shape)}\n"
            f"pred_len：{pred_len}"
        )

    if (
        target_idx < 0
        or target_idx >= model_output.shape[-1]
    ):
        raise RuntimeError(
            "target_idx超出模型通道范围：\n"
            f"target_idx：{target_idx}\n"
            f"通道数：{model_output.shape[-1]}"
        )

    return model_output[
        :,
        -pred_len:,
        target_idx:target_idx + 1
    ]


# ============================================================
# 5. 构建数据集与DataLoader
# ============================================================
def build_data_loaders(
    config,
    seed: int
) -> Tuple[
    Dataset_ETT_hour_Stage2,
    Dataset_ETT_hour_Stage2,
    Dataset_ETT_hour_Stage2,
    DataLoader,
    DataLoader,
    DataLoader
]:
    """
    构建训练、验证和测试数据。
    """
    data_root = resolve_project_path(
        config.root_path
    )

    common_arguments = {
        "root_path": data_root,
        "size": [
            config.seq_len,
            config.label_len,
            config.pred_len
        ],
        "data_path": config.data_path,
        "target": TARGET,
        "scale": True,
        "use_cols": list(
            REQUESTED_FEATURES
        )
    }

    train_set = Dataset_ETT_hour_Stage2(
        flag="train",
        **common_arguments
    )

    val_set = Dataset_ETT_hour_Stage2(
        flag="val",
        **common_arguments
    )

    test_set = Dataset_ETT_hour_Stage2(
        flag="test",
        **common_arguments
    )

    actual_input_order = list(
        train_set.feature_names
    )

    if actual_input_order != EXPECTED_ACTUAL_ORDER:
        raise RuntimeError(
            "OT_all真实变量顺序异常：\n"
            f"期望：{EXPECTED_ACTUAL_ORDER}\n"
            f"实际：{actual_input_order}"
        )

    if list(val_set.feature_names) != actual_input_order:
        raise RuntimeError(
            "训练集与验证集的变量顺序不一致。"
        )

    if list(test_set.feature_names) != actual_input_order:
        raise RuntimeError(
            "训练集与测试集的变量顺序不一致。"
        )

    if not (
        train_set.target_idx
        == val_set.target_idx
        == test_set.target_idx
    ):
        raise RuntimeError(
            "训练、验证、测试集的target_idx不一致。"
        )

    if actual_input_order[
        train_set.target_idx
    ] != TARGET:
        raise RuntimeError(
            "target_idx没有指向OT：\n"
            f"变量顺序：{actual_input_order}\n"
            f"target_idx：{train_set.target_idx}"
        )

    if not (
        train_set.n_features
        == val_set.n_features
        == test_set.n_features
    ):
        raise RuntimeError(
            "训练、验证、测试集的变量数量不一致。"
        )

    # 三个集合都应该使用训练集拟合得到的同一Scaler
    if not np.isclose(
        train_set.target_mean,
        val_set.target_mean
    ):
        raise RuntimeError(
            "训练集与验证集OT归一化均值不一致。"
        )

    if not np.isclose(
        train_set.target_mean,
        test_set.target_mean
    ):
        raise RuntimeError(
            "训练集与测试集OT归一化均值不一致。"
        )

    if not np.isclose(
        train_set.target_scale,
        val_set.target_scale
    ):
        raise RuntimeError(
            "训练集与验证集OT归一化标准差不一致。"
        )

    if not np.isclose(
        train_set.target_scale,
        test_set.target_scale
    ):
        raise RuntimeError(
            "训练集与测试集OT归一化标准差不一致。"
        )

    num_workers = int(
        getattr(
            config,
            "num_workers",
            0
        )
    )

    pin_memory = torch.cuda.is_available()

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    val_generator = torch.Generator()
    val_generator.manual_seed(seed)

    test_generator = torch.Generator()
    test_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=train_generator,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=val_generator,
        persistent_workers=num_workers > 0
    )

    test_loader = DataLoader(
        test_set,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=test_generator,
        persistent_workers=num_workers > 0
    )

    return (
        train_set,
        val_set,
        test_set,
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# 6. 单轮训练
# ============================================================
def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    pred_len: int,
    target_idx: int
) -> float:
    """
    完成一个训练Epoch。

    返回完整训练集上的元素级平均MSE。
    """
    model.train()

    total_squared_error = 0.0
    total_elements = 0

    for batch_x, batch_y, _ in train_loader:
        batch_x = batch_x.float().to(
            device,
            non_blocking=True
        )

        batch_y = batch_y.float().to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(batch_x)

        prediction = extract_target_prediction(
            model_output=outputs,
            target_idx=target_idx,
            pred_len=pred_len
        )

        if prediction.shape != batch_y.shape:
            raise RuntimeError(
                "训练预测与标签形状不一致：\n"
                f"Prediction：{tuple(prediction.shape)}\n"
                f"Target：{tuple(batch_y.shape)}"
            )

        loss = criterion(
            prediction,
            batch_y
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"训练Loss出现NaN或Inf：{loss.item()}"
            )

        loss.backward()
        optimizer.step()

        element_count = int(
            batch_y.numel()
        )

        total_squared_error += (
            float(loss.item())
            * element_count
        )

        total_elements += element_count

    if total_elements == 0:
        raise RuntimeError(
            "训练DataLoader为空。"
        )

    return (
        total_squared_error
        / total_elements
    )


# ============================================================
# 7. 验证集评估
# ============================================================
def evaluate_normalized_mse(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    pred_len: int,
    target_idx: int
) -> float:
    """
    在归一化空间计算完整验证集MSE。
    """
    model.eval()

    total_squared_error = 0.0
    total_elements = 0

    with torch.no_grad():
        for batch_x, batch_y, _ in data_loader:
            batch_x = batch_x.float().to(
                device,
                non_blocking=True
            )

            batch_y = batch_y.float().to(
                device,
                non_blocking=True
            )

            outputs = model(batch_x)

            prediction = extract_target_prediction(
                model_output=outputs,
                target_idx=target_idx,
                pred_len=pred_len
            )

            if prediction.shape != batch_y.shape:
                raise RuntimeError(
                    "验证预测与标签形状不一致：\n"
                    f"Prediction：{tuple(prediction.shape)}\n"
                    f"Target：{tuple(batch_y.shape)}"
                )

            squared_error = torch.sum(
                (prediction - batch_y) ** 2
            )

            total_squared_error += float(
                squared_error.item()
            )

            total_elements += int(
                batch_y.numel()
            )

    if total_elements == 0:
        raise RuntimeError(
            "验证DataLoader为空。"
        )

    return (
        total_squared_error
        / total_elements
    )


# ============================================================
# 8. 测试集评估
# ============================================================
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    test_set: Dataset_ETT_hour_Stage2,
    device: torch.device,
    pred_len: int,
    target_idx: int
) -> Dict[str, Any]:
    """
    对完整测试集推理，并在OT原始物理尺度计算指标。
    """
    model.eval()

    predictions_normalized = []
    targets_normalized = []
    local_indices = []

    with torch.no_grad():
        for (
            batch_x,
            batch_y,
            batch_indices
        ) in test_loader:

            batch_x = batch_x.float().to(
                device,
                non_blocking=True
            )

            outputs = model(batch_x)

            prediction = extract_target_prediction(
                model_output=outputs,
                target_idx=target_idx,
                pred_len=pred_len
            )

            predictions_normalized.append(
                prediction
                .detach()
                .cpu()
                .numpy()
            )

            targets_normalized.append(
                batch_y
                .detach()
                .cpu()
                .numpy()
            )

            local_indices.append(
                batch_indices
                .detach()
                .cpu()
                .numpy()
            )

    if len(predictions_normalized) == 0:
        raise RuntimeError(
            "测试DataLoader为空。"
        )

    predictions_normalized = np.concatenate(
        predictions_normalized,
        axis=0
    )

    targets_normalized = np.concatenate(
        targets_normalized,
        axis=0
    )

    local_indices = np.concatenate(
        local_indices,
        axis=0
    ).astype(np.int64)

    expected_indices = np.arange(
        len(test_set),
        dtype=np.int64
    )

    if not np.array_equal(
        local_indices,
        expected_indices
    ):
        raise RuntimeError(
            "测试样本索引顺序异常，"
            "请确认shuffle=False。"
        )

    if (
        predictions_normalized.shape
        != targets_normalized.shape
    ):
        raise RuntimeError(
            "测试预测与真实值形状不一致：\n"
            f"Prediction：{predictions_normalized.shape}\n"
            f"Target：{targets_normalized.shape}"
        )

    predictions_original = (
        test_set.inverse_transform_target(
            predictions_normalized
        )
    )

    targets_original = (
        test_set.inverse_transform_target(
            targets_normalized
        )
    )

    errors = (
        predictions_original
        - targets_original
    )

    mae = float(
        np.mean(
            np.abs(errors)
        )
    )

    mse = float(
        np.mean(
            errors ** 2
        )
    )

    rmse = float(
        np.sqrt(mse)
    )

    absolute_forecast_indices = (
        test_set
        .get_all_absolute_forecast_start_indices()
    )

    if (
        len(absolute_forecast_indices)
        != len(local_indices)
    ):
        raise RuntimeError(
            "绝对预测起始索引数量与测试样本数不一致。"
        )

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,

        "predictions_normalized": (
            predictions_normalized
        ),

        "targets_normalized": (
            targets_normalized
        ),

        "predictions_original": (
            predictions_original
        ),

        "targets_original": (
            targets_original
        ),

        "local_indices": local_indices,

        "absolute_forecast_indices": (
            absolute_forecast_indices
        )
    }


# ============================================================
# 9. 加载新版OT-only基准
# ============================================================
def load_ot_only_baseline() -> Dict[str, float]:
    """
    从刚重跑的综合实验中读取OT-only指标。
    """
    if not os.path.exists(
        COMPREHENSIVE_SUMMARY_PATH
    ):
        return {}

    summary_df = pd.read_csv(
        COMPREHENSIVE_SUMMARY_PATH
    )

    required_columns = [
        "experiment_name",
        "mae",
        "mse",
        "rmse"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in summary_df.columns
    ]

    if missing_columns:
        return {}

    baseline_rows = summary_df[
        summary_df["experiment_name"]
        == "OT_only"
    ]

    if len(baseline_rows) != 1:
        return {}

    baseline_row = baseline_rows.iloc[0]

    return {
        "mae": float(
            baseline_row["mae"]
        ),
        "mse": float(
            baseline_row["mse"]
        ),
        "rmse": float(
            baseline_row["rmse"]
        )
    }


# ============================================================
# 10. 保存实验结果
# ============================================================
def save_experiment_outputs(
    experiment_config: Dict[str, Any],
    training_history: List[Dict[str, float]],
    test_results: Dict[str, Any],
    test_set: Dataset_ETT_hour_Stage2
) -> None:
    """
    保存OT_all实验全部结果。
    """
    os.makedirs(
        EXPERIMENT_DIR,
        exist_ok=True
    )

    # 字典
    save_json(
        experiment_config,
        os.path.join(
            EXPERIMENT_DIR,
            "config.json"
        )
    )

    # 列表：新版save_json已支持
    save_json(
        list(test_set.feature_names),
        os.path.join(
            EXPERIMENT_DIR,
            "feature_order.json"
        )
    )

    pd.DataFrame(
        training_history
    ).to_csv(
        os.path.join(
            EXPERIMENT_DIR,
            "training_history.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # 原始物理尺度预测
    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "all_pred.npy"
        ),
        test_results[
            "predictions_original"
        ]
    )

    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "all_true.npy"
        ),
        test_results[
            "targets_original"
        ]
    )

    # 归一化尺度预测
    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "all_pred_normalized.npy"
        ),
        test_results[
            "predictions_normalized"
        ]
    )

    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "all_true_normalized.npy"
        ),
        test_results[
            "targets_normalized"
        ]
    )

    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "sample_indices.npy"
        ),
        test_results[
            "local_indices"
        ]
    )

    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "absolute_forecast_indices.npy"
        ),
        test_results[
            "absolute_forecast_indices"
        ]
    )

    # 测试样本对应的工况与时间信息
    sample_metadata = (
        test_set.forecast_meta.copy()
    )

    sample_metadata.insert(
        0,
        "local_sample_index",
        test_results["local_indices"]
    )

    sample_metadata.insert(
        1,
        "absolute_forecast_index",
        test_results[
            "absolute_forecast_indices"
        ]
    )

    if test_set.forecast_timestamps is not None:
        sample_metadata.insert(
            2,
            "forecast_start_time",
            test_set
            .forecast_timestamps
            .astype(str)
            .to_numpy()
        )

    sample_metadata.to_csv(
        os.path.join(
            EXPERIMENT_DIR,
            "sample_metadata.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 11. 主实验流程
# ============================================================
def run_ot_all_experiment() -> None:
    print(
        "🚀 正在启动Stage 2A OT_all全变量实验……"
    )

    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"结果目录：{OUTPUT_ROOT}")

    print(
        "⚠️ 本次运行将删除并覆盖旧的"
        "stage2a_ot_all结果。"
    )

    reset_output_directory()
    set_seed(SEED)

    config = copy.deepcopy(
        get_exp_config("itransformer")
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    config.device = device

    # ========================================================
    # 11.1 数据
    # ========================================================
    (
        train_set,
        val_set,
        test_set,
        train_loader,
        val_loader,
        test_loader
    ) = build_data_loaders(
        config=config,
        seed=SEED
    )

    actual_input_order = list(
        train_set.feature_names
    )

    target_idx = int(
        train_set.target_idx
    )

    input_dim = int(
        train_set.n_features
    )

    config.enc_in = input_dim
    config.dec_in = input_dim
    config.c_out = input_dim

    print("\n" + "=" * 85)
    print(f"实验名称：{EXPERIMENT_NAME}")
    print(f"请求变量集合：{REQUESTED_FEATURES}")
    print(f"真实输入顺序：{actual_input_order}")
    print(f"OT索引：{target_idx}")
    print(f"输入维度：{input_dim}")
    print(f"训练样本数：{len(train_set)}")
    print(f"验证样本数：{len(val_set)}")
    print(f"测试样本数：{len(test_set)}")
    print(f"设备：{device}")
    print("=" * 85)

    # ========================================================
    # 11.2 模型
    # ========================================================
    # 模型初始化前再次固定种子
    set_seed(SEED)

    model_module = importlib.import_module(
        f"models.{str(config.model_name).lower()}"
    )

    model_class = getattr(
        model_module,
        "Model"
    )

    model = model_class(
        config
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate
    )

    criterion = nn.MSELoss()

    early_stopping = EarlyStopping(
        patience=config.patience,
        verbose=False,
        path=EXPERIMENT_DIR
    )

    # ========================================================
    # 11.3 初始配置保存
    # ========================================================
    experiment_config = {
        "experiment_name": EXPERIMENT_NAME,
        "model_name": config.model_name,

        "requested_feature_set": list(
            REQUESTED_FEATURES
        ),

        "actual_input_order": (
            actual_input_order
        ),

        "target": TARGET,
        "target_idx": target_idx,
        "input_dim": input_dim,

        "seq_len": int(
            config.seq_len
        ),

        "label_len": int(
            config.label_len
        ),

        "pred_len": int(
            config.pred_len
        ),

        "batch_size": int(
            config.batch_size
        ),

        "learning_rate": float(
            config.learning_rate
        ),

        "train_epochs": int(
            config.train_epochs
        ),

        "patience": int(
            config.patience
        ),

        "d_model": int(
            getattr(
                config,
                "d_model",
                -1
            )
        ),

        "n_heads": int(
            getattr(
                config,
                "n_heads",
                -1
            )
        ),

        "e_layers": int(
            getattr(
                config,
                "e_layers",
                -1
            )
        ),

        "dropout": float(
            getattr(
                config,
                "dropout",
                0.0
            )
        ),

        "seed": SEED,
        "device": str(device),

        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "test_samples": len(test_set),

        "train_drop_last": False,
        "val_drop_last": False,
        "test_drop_last": False,

        "scaler_fit_scope": (
            "training split only"
        ),

        "metric_scale": (
            "original OT scale"
        )
    }

    save_json(
        experiment_config,
        os.path.join(
            EXPERIMENT_DIR,
            "config.json"
        )
    )

    save_json(
        actual_input_order,
        os.path.join(
            EXPERIMENT_DIR,
            "feature_order.json"
        )
    )

    # ========================================================
    # 11.4 训练
    # ========================================================
    training_history = []

    best_val_mse = float("inf")
    best_epoch = -1

    print("\n开始训练OT_all……")

    for epoch in range(
        int(config.train_epochs)
    ):
        train_mse = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            pred_len=config.pred_len,
            target_idx=target_idx
        )

        val_mse = evaluate_normalized_mse(
            model=model,
            data_loader=val_loader,
            device=device,
            pred_len=config.pred_len,
            target_idx=target_idx
        )

        if not np.isfinite(train_mse):
            raise FloatingPointError(
                f"Epoch {epoch + 1}训练MSE异常："
                f"{train_mse}"
            )

        if not np.isfinite(val_mse):
            raise FloatingPointError(
                f"Epoch {epoch + 1}验证MSE异常："
                f"{val_mse}"
            )

        if val_mse < best_val_mse:
            best_val_mse = float(
                val_mse
            )

            best_epoch = epoch + 1

        training_history.append({
            "epoch": epoch + 1,
            "train_mse_normalized": (
                float(train_mse)
            ),
            "val_mse_normalized": (
                float(val_mse)
            )
        })

        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train MSE={train_mse:.6f} | "
            f"Val MSE={val_mse:.6f}"
        )

        early_stopping(
            val_mse,
            model,
            EXPERIMENT_NAME
        )

        if early_stopping.early_stop:
            print(
                f"触发Early Stopping："
                f"Epoch {epoch + 1}"
            )
            break

    # ========================================================
    # 11.5 加载最佳Checkpoint
    # ========================================================
    checkpoint_path = os.path.join(
        EXPERIMENT_DIR,
        f"{EXPERIMENT_NAME}_best.pth"
    )

    load_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device
    )

    print(
        "\n✅ 已加载最佳Checkpoint："
        f"{checkpoint_path}"
    )

    # ========================================================
    # 11.6 测试
    # ========================================================
    test_results = evaluate_test_set(
        model=model,
        test_loader=test_loader,
        test_set=test_set,
        device=device,
        pred_len=config.pred_len,
        target_idx=target_idx
    )

    baseline_metrics = (
        load_ot_only_baseline()
    )

    metrics = {
        "experiment_name": (
            EXPERIMENT_NAME
        ),

        "mae": test_results["mae"],
        "mse": test_results["mse"],
        "rmse": test_results["rmse"],

        "best_epoch": best_epoch,

        "best_val_mse_normalized": (
            best_val_mse
        ),

        "test_samples": len(test_set),

        "metric_scale": (
            "original OT scale"
        )
    }

    # 与新版OT-only结果比较
    if baseline_metrics:
        for metric_name in [
            "mae",
            "mse",
            "rmse"
        ]:
            baseline_value = float(
                baseline_metrics[
                    metric_name
                ]
            )

            current_value = float(
                metrics[
                    metric_name
                ]
            )

            degradation = (
                current_value
                - baseline_value
            )

            degradation_percent = (
                degradation
                / baseline_value
                * 100.0
            )

            metrics[
                f"ot_only_{metric_name}"
            ] = baseline_value

            metrics[
                f"degradation_{metric_name}"
            ] = degradation

            metrics[
                f"degradation_{metric_name}_percent"
            ] = degradation_percent

    # ========================================================
    # 11.7 保存结果
    # ========================================================
    experiment_config.update({
        "best_epoch": best_epoch,
        "best_val_mse_normalized": (
            best_val_mse
        ),
        "epochs_completed": len(
            training_history
        )
    })

    save_experiment_outputs(
        experiment_config=experiment_config,
        training_history=training_history,
        test_results=test_results,
        test_set=test_set
    )

    metrics_path = os.path.join(
        EXPERIMENT_DIR,
        "metrics.json"
    )

    save_json(
        metrics,
        metrics_path
    )

    summary_df = pd.DataFrame([
        metrics
    ])

    summary_path = os.path.join(
        OUTPUT_ROOT,
        "ot_all_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 11.8 终端汇总
    # ========================================================
    print("\n" + "=" * 100)
    print("Stage 2A OT_all实验完成")
    print("=" * 100)

    print(
        f"MAE  ：{metrics['mae']:.6f}"
    )

    print(
        f"MSE  ：{metrics['mse']:.6f}"
    )

    print(
        f"RMSE ：{metrics['rmse']:.6f}"
    )

    if baseline_metrics:
        print("\n相对新版OT-only：")

        print(
            "ΔMAE ："
            f"{metrics['degradation_mae']:+.6f} "
            f"({metrics['degradation_mae_percent']:+.2f}%)"
        )

        print(
            "ΔMSE ："
            f"{metrics['degradation_mse']:+.6f} "
            f"({metrics['degradation_mse_percent']:+.2f}%)"
        )

        print(
            "ΔRMSE："
            f"{metrics['degradation_rmse']:+.6f} "
            f"({metrics['degradation_rmse_percent']:+.2f}%)"
        )

    else:
        print(
            "\n⚠️ 未找到新版OT-only汇总表，"
            "没有计算相对退化量。"
        )

    print("\n结果文件：")
    print(f"  Checkpoint：{checkpoint_path}")
    print(f"  配置：{os.path.join(EXPERIMENT_DIR, 'config.json')}")
    print(f"  变量顺序：{os.path.join(EXPERIMENT_DIR, 'feature_order.json')}")
    print(f"  指标：{metrics_path}")
    print(f"  汇总：{summary_path}")

    print(
        "\n下一步不需要训练Attention模型。"
    )

    print(
        "下一步让extract_attention.py加载"
        "OT_all_best.pth并提取7×7 Attention。"
    )


# ============================================================
# 12. 程序入口
# ============================================================
if __name__ == "__main__":
    try:
        run_ot_all_experiment()

    except Exception:
        print(
            "\n❌ OT_all实验运行失败："
        )

        traceback.print_exc()

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()