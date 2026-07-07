# scripts/stage2a_runner.py
# Stage 2A：OT-only基准 vs OT + 单协变量前向加入实验

from __future__ import annotations

import copy
import importlib
import json
import os
import random
import shutil
import sys
import traceback
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from configs.basic_config import get_exp_config
from datasets.dataset_stage2 import Dataset_ETT_hour_Stage2
from utils.early_stopping import EarlyStopping


# ============================================================
# 1. 全局实验配置
# ============================================================
SEED = 42

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_forward_addition"
)

TARGET_NAME = "OT"

EXPERIMENTS = [
    ["OT"],
    ["OT", "HUFL"],
    ["OT", "HULL"],
    ["OT", "MUFL"],
    ["OT", "MULL"],
    ["OT", "LUFL"],
    ["OT", "LULL"],
]


# ============================================================
# 2. 可复现性
# ============================================================
def set_seed(seed: int = SEED) -> None:
    """
    在每一个独立实验开始前重新设置随机种子。

    这样所有相同结构的双变量实验会使用一致的模型初始化、
    DataLoader随机顺序和Dropout随机状态。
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
    为DataLoader子进程设置确定性随机种子。
    """
    del worker_id

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# 3. 通用工具
# ============================================================
def resolve_project_path(path: str) -> str:
    """
    将配置中的相对路径转换为相对于项目根目录的绝对路径。
    """
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(PROJECT_ROOT, path)
    )


def reset_output_directory(directory: str) -> None:
    """
    安全清空Stage2A旧结果目录。

    为避免路径配置错误导致误删，只允许删除固定目录：
    analysis_results/stage2a_forward_addition
    """
    expected_directory = os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "stage2a_forward_addition"
        )
    )

    actual_directory = os.path.abspath(directory)

    if actual_directory != expected_directory:
        raise RuntimeError(
            "拒绝清空非预期目录：\n"
            f"实际目录：{actual_directory}\n"
            f"允许目录：{expected_directory}"
        )

    if os.path.exists(actual_directory):
        shutil.rmtree(actual_directory)

    os.makedirs(actual_directory, exist_ok=True)


def make_experiment_name(use_cols: list[str]) -> str:
    """
    根据变量集合生成不会冲突的实验名。

    ['OT'] -> OT_only
    ['OT', 'MULL'] -> OT_MULL
    ['OT', 'HULL', 'MULL'] -> OT_HULL_MULL
    """
    covariates = [
        column
        for column in use_cols
        if column != TARGET_NAME
    ]

    if len(covariates) == 0:
        return "OT_only"

    return "OT_" + "_".join(covariates)


def to_json_compatible(value: Any) -> Any:
    """
    将常见NumPy/PyTorch对象转换为JSON可保存类型。
    """
    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, torch.device):
        return str(value)

    return value


def save_json(data: dict, file_path: str) -> None:
    """
    保存UTF-8 JSON文件。
    """
    serializable_data = {
        key: to_json_compatible(value)
        for key, value in data.items()
    }

    with open(file_path, "w", encoding="utf-8") as file:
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
    兼容不同PyTorch版本加载checkpoint。
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到最佳模型checkpoint：{checkpoint_path}"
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

    model.load_state_dict(state_dict)


def extract_target_prediction(
    model_output,
    target_idx: int,
    pred_len: int
) -> torch.Tensor:
    """
    从模型多变量输出中准确提取OT预测。

    模型输出：
        [Batch, pred_len, Channels]

    返回：
        [Batch, pred_len, 1]
    """
    if isinstance(model_output, tuple):
        model_output = model_output[0]

    if not torch.is_tensor(model_output):
        raise TypeError(
            "模型输出必须是Tensor或以Tensor为第一项的Tuple，"
            f"当前类型为：{type(model_output)}"
        )

    if model_output.ndim != 3:
        raise RuntimeError(
            "模型输出应为三维张量"
            "[Batch, Prediction Length, Channels]，"
            f"实际形状为：{tuple(model_output.shape)}"
        )

    if model_output.shape[1] < pred_len:
        raise RuntimeError(
            "模型输出长度小于pred_len：\n"
            f"输出形状：{tuple(model_output.shape)}\n"
            f"pred_len：{pred_len}"
        )

    if target_idx < 0 or target_idx >= model_output.shape[-1]:
        raise RuntimeError(
            "target_idx超出模型输出通道范围：\n"
            f"target_idx：{target_idx}\n"
            f"输出通道数：{model_output.shape[-1]}"
        )

    return model_output[
        :,
        -pred_len:,
        target_idx:target_idx + 1
    ]


# ============================================================
# 4. DataLoader
# ============================================================
def build_data_loaders(
    config,
    use_cols: list[str],
    seed: int
):
    """
    构建训练、验证和测试集。

    所有集合必须拥有完全一致的：
    - 真实输入顺序
    - target_idx
    - 输入维度
    """
    data_root = resolve_project_path(
        config.root_path
    )

    dataset_common_args = {
        "root_path": data_root,
        "size": [
            config.seq_len,
            config.label_len,
            config.pred_len
        ],
        "data_path": config.data_path,
        "target": TARGET_NAME,
        "scale": True,
        "use_cols": list(use_cols)
    }

    train_set = Dataset_ETT_hour_Stage2(
        flag="train",
        **dataset_common_args
    )

    val_set = Dataset_ETT_hour_Stage2(
        flag="val",
        **dataset_common_args
    )

    test_set = Dataset_ETT_hour_Stage2(
        flag="test",
        **dataset_common_args
    )

    actual_input_order = list(
        train_set.feature_names
    )

    if list(val_set.feature_names) != actual_input_order:
        raise RuntimeError(
            "训练集与验证集的变量顺序不一致：\n"
            f"Train：{actual_input_order}\n"
            f"Val：{val_set.feature_names}"
        )

    if list(test_set.feature_names) != actual_input_order:
        raise RuntimeError(
            "训练集与测试集的变量顺序不一致：\n"
            f"Train：{actual_input_order}\n"
            f"Test：{test_set.feature_names}"
        )

    if not (
        train_set.target_idx
        == val_set.target_idx
        == test_set.target_idx
    ):
        raise RuntimeError(
            "训练、验证、测试集的target_idx不一致。"
        )

    if not (
        train_set.n_features
        == val_set.n_features
        == test_set.n_features
    ):
        raise RuntimeError(
            "训练、验证、测试集的输入维度不一致。"
        )

    # OT在不同集合中应该使用完全相同的训练集归一化参数
    if not np.isclose(
        train_set.target_mean,
        val_set.target_mean
    ):
        raise RuntimeError(
            "训练集与验证集的OT均值不一致。"
        )

    if not np.isclose(
        train_set.target_mean,
        test_set.target_mean
    ):
        raise RuntimeError(
            "训练集与测试集的OT均值不一致。"
        )

    if not np.isclose(
        train_set.target_scale,
        val_set.target_scale
    ):
        raise RuntimeError(
            "训练集与验证集的OT标准差不一致。"
        )

    if not np.isclose(
        train_set.target_scale,
        test_set.target_scale
    ):
        raise RuntimeError(
            "训练集与测试集的OT标准差不一致。"
        )

    num_workers = int(
        getattr(config, "num_workers", 0)
    )

    pin_memory = torch.cuda.is_available()

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    val_generator = torch.Generator()
    val_generator.manual_seed(seed)

    test_generator = torch.Generator()
    test_generator.manual_seed(seed)

    # 当前模型使用LayerNorm，不依赖固定Batch大小。
    # 因此三个集合都保留最后一个不完整Batch，避免丢弃数据。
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
# 5. 单轮训练与验证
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
    完成一轮训练，并返回按元素加权后的平均MSE。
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

        model_output = model(batch_x)

        prediction = extract_target_prediction(
            model_output=model_output,
            target_idx=target_idx,
            pred_len=pred_len
        )

        if prediction.shape != batch_y.shape:
            raise RuntimeError(
                "训练阶段预测与标签形状不一致：\n"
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

        batch_elements = int(
            batch_y.numel()
        )

        total_squared_error += (
            float(loss.item())
            * batch_elements
        )

        total_elements += batch_elements

    if total_elements == 0:
        raise RuntimeError(
            "训练DataLoader为空。"
        )

    return (
        total_squared_error
        / total_elements
    )


def evaluate_normalized_mse(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    pred_len: int,
    target_idx: int
) -> float:
    """
    在归一化空间计算完整数据集的精确MSE。

    用于验证集Early Stopping。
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

            model_output = model(batch_x)

            prediction = extract_target_prediction(
                model_output=model_output,
                target_idx=target_idx,
                pred_len=pred_len
            )

            if prediction.shape != batch_y.shape:
                raise RuntimeError(
                    "验证阶段预测与标签形状不一致：\n"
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
# 6. 测试集推理
# ============================================================
def predict_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    test_set: Dataset_ETT_hour_Stage2,
    device: torch.device,
    pred_len: int,
    target_idx: int
) -> dict:
    """
    对完整测试集推理，并在OT原始物理尺度下计算指标。
    """
    model.eval()

    normalized_predictions = []
    normalized_targets = []
    local_indices = []

    with torch.no_grad():
        for batch_x, batch_y, batch_idx in test_loader:
            batch_x = batch_x.float().to(
                device,
                non_blocking=True
            )

            model_output = model(batch_x)

            prediction = extract_target_prediction(
                model_output=model_output,
                target_idx=target_idx,
                pred_len=pred_len
            )

            normalized_predictions.append(
                prediction
                .detach()
                .cpu()
                .numpy()
            )

            normalized_targets.append(
                batch_y
                .detach()
                .cpu()
                .numpy()
            )

            if torch.is_tensor(batch_idx):
                batch_idx_array = (
                    batch_idx
                    .detach()
                    .cpu()
                    .numpy()
                )
            else:
                batch_idx_array = np.asarray(
                    batch_idx
                )

            local_indices.append(
                batch_idx_array
            )

    if len(normalized_predictions) == 0:
        raise RuntimeError(
            "测试DataLoader为空。"
        )

    predictions_norm = np.concatenate(
        normalized_predictions,
        axis=0
    )

    targets_norm = np.concatenate(
        normalized_targets,
        axis=0
    )

    sample_indices = np.concatenate(
        local_indices,
        axis=0
    ).astype(np.int64)

    expected_indices = np.arange(
        len(test_set),
        dtype=np.int64
    )

    if not np.array_equal(
        sample_indices,
        expected_indices
    ):
        raise RuntimeError(
            "测试集样本顺序异常："
            "shuffle必须为False，且索引应连续。"
        )

    if predictions_norm.shape != targets_norm.shape:
        raise RuntimeError(
            "测试集预测与标签形状不一致：\n"
            f"Prediction：{predictions_norm.shape}\n"
            f"Target：{targets_norm.shape}"
        )

    predictions_original = (
        test_set.inverse_transform_target(
            predictions_norm
        )
    )

    targets_original = (
        test_set.inverse_transform_target(
            targets_norm
        )
    )

    errors = (
        predictions_original
        - targets_original
    )

    mse = float(
        np.mean(errors ** 2)
    )

    mae = float(
        np.mean(np.abs(errors))
    )

    rmse = float(
        np.sqrt(mse)
    )

    absolute_forecast_indices = (
        test_set
        .get_all_absolute_forecast_start_indices()
    )

    if len(absolute_forecast_indices) != len(
        sample_indices
    ):
        raise RuntimeError(
            "测试样本数与绝对预测起点索引数不一致。"
        )

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,

        "predictions_normalized": predictions_norm,
        "targets_normalized": targets_norm,

        "predictions_original": predictions_original,
        "targets_original": targets_original,

        "local_sample_indices": sample_indices,
        "absolute_forecast_indices": (
            absolute_forecast_indices
        )
    }


# ============================================================
# 7. 保存单实验结果
# ============================================================
def save_experiment_outputs(
    experiment_dir: str,
    experiment_config: dict,
    training_history: list[dict],
    test_results: dict,
    test_set: Dataset_ETT_hour_Stage2
) -> None:
    """
    保存单个实验的全部可复查结果。
    """
    os.makedirs(
        experiment_dir,
        exist_ok=True
    )

    save_json(
        experiment_config,
        os.path.join(
            experiment_dir,
            "config.json"
        )
    )

    history_df = pd.DataFrame(
        training_history
    )

    history_df.to_csv(
        os.path.join(
            experiment_dir,
            "training_history.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # 保留原来的文件名语义：
    # all_pred.npy和all_true.npy为原始物理尺度结果
    np.save(
        os.path.join(
            experiment_dir,
            "all_pred.npy"
        ),
        test_results["predictions_original"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "all_true.npy"
        ),
        test_results["targets_original"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "all_pred_normalized.npy"
        ),
        test_results["predictions_normalized"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "all_true_normalized.npy"
        ),
        test_results["targets_normalized"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "sample_indices.npy"
        ),
        test_results["local_sample_indices"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "absolute_forecast_indices.npy"
        ),
        test_results["absolute_forecast_indices"]
    )

    metrics = {
        "mae": test_results["mae"],
        "mse": test_results["mse"],
        "rmse": test_results["rmse"],
        "test_samples": len(
            test_results["local_sample_indices"]
        ),
        "metric_scale": "original OT scale"
    }

    save_json(
        metrics,
        os.path.join(
            experiment_dir,
            "metrics.json"
        )
    )

    # 保存预测起点与工况标签，便于后续Failure Case和工况分析
    sample_info = test_set.forecast_meta.copy()

    sample_info.insert(
        0,
        "local_sample_index",
        test_results["local_sample_indices"]
    )

    sample_info.insert(
        1,
        "absolute_forecast_index",
        test_results["absolute_forecast_indices"]
    )

    if test_set.forecast_timestamps is not None:
        sample_info.insert(
            2,
            "forecast_start_time",
            test_set
            .forecast_timestamps
            .astype(str)
            .to_numpy()
        )

    sample_info.to_csv(
        os.path.join(
            experiment_dir,
            "sample_metadata.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 8. 单实验完整流程
# ============================================================
def run_single_experiment(
    requested_use_cols: list[str],
    experiment_name: str,
    experiment_dir: str,
    seed: int = SEED
) -> dict:
    """
    完成单个Stage2A实验：
    数据构建 -> 训练 -> Early Stopping -> 测试 -> 保存。
    """
    # 每个实验独立重新设置种子
    set_seed(seed)

    config = copy.deepcopy(
        get_exp_config("itransformer")
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    config.device = device

    # --------------------------------------------------------
    # 8.1 构建数据
    # --------------------------------------------------------
    (
        train_set,
        val_set,
        test_set,
        train_loader,
        val_loader,
        test_loader
    ) = build_data_loaders(
        config=config,
        use_cols=requested_use_cols,
        seed=seed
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

    # 模型真实输入输出维度必须与数据集完全一致
    config.enc_in = input_dim
    config.dec_in = input_dim
    config.c_out = input_dim

    print("\n" + "-" * 70)
    print(f"实验名称：{experiment_name}")
    print(f"选择变量集合：{requested_use_cols}")
    print(f"模型真实输入顺序：{actual_input_order}")
    print(f"OT真实索引：{target_idx}")
    print(f"输入维度：{input_dim}")
    print(f"设备：{device}")
    print("-" * 70)

    if actual_input_order[target_idx] != TARGET_NAME:
        raise RuntimeError(
            "target_idx对应的变量不是OT：\n"
            f"输入顺序：{actual_input_order}\n"
            f"target_idx：{target_idx}"
        )

    # --------------------------------------------------------
    # 8.2 构建模型
    # --------------------------------------------------------
    # 在模型初始化前再次锁种子，确保相同维度实验初始化一致
    set_seed(seed)

    model_module = importlib.import_module(
        f"models.{config.model_name.lower()}"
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
        path=experiment_dir
    )

    # --------------------------------------------------------
    # 8.3 保存实验配置
    # --------------------------------------------------------
    experiment_config = {
        "experiment_name": experiment_name,
        "model_name": config.model_name,

        "requested_feature_set": list(
            requested_use_cols
        ),
        "actual_input_order": actual_input_order,

        "target": TARGET_NAME,
        "target_idx": target_idx,
        "input_dim": input_dim,

        "seq_len": int(config.seq_len),
        "label_len": int(config.label_len),
        "pred_len": int(config.pred_len),

        "batch_size": int(config.batch_size),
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
            getattr(config, "d_model", -1)
        ),
        "n_heads": int(
            getattr(config, "n_heads", -1)
        ),
        "e_layers": int(
            getattr(config, "e_layers", -1)
        ),
        "dropout": float(
            getattr(config, "dropout", 0.0)
        ),

        "seed": int(seed),
        "device": str(device),

        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "test_samples": len(test_set),

        "train_drop_last": False,
        "val_drop_last": False,
        "test_drop_last": False,

        "scaler_fit_scope": "training split only",
        "metric_scale": "original OT scale"
    }

    save_json(
        experiment_config,
        os.path.join(
            experiment_dir,
            "config.json"
        )
    )

    # --------------------------------------------------------
    # 8.4 训练与Early Stopping
    # --------------------------------------------------------
    training_history = []

    best_val_loss = float("inf")
    best_epoch = -1

    print("开始训练……")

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

        if val_mse < best_val_loss:
            best_val_loss = float(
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

        # 保持与现有EarlyStopping类接口一致
        early_stopping(
            val_mse,
            model,
            experiment_name
        )

        if early_stopping.early_stop:
            print(
                f"触发Early Stopping："
                f"Epoch {epoch + 1}"
            )
            break

    checkpoint_path = os.path.join(
        experiment_dir,
        f"{experiment_name}_best.pth"
    )

    load_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device
    )

    model.eval()

    # --------------------------------------------------------
    # 8.5 完整测试集评估
    # --------------------------------------------------------
    print("加载最佳Checkpoint并评估完整测试集……")

    test_results = predict_test_set(
        model=model,
        test_loader=test_loader,
        test_set=test_set,
        device=device,
        pred_len=config.pred_len,
        target_idx=target_idx
    )

    experiment_config.update({
        "best_epoch": int(
            best_epoch
        ),
        "best_val_mse_normalized": float(
            best_val_loss
        ),
        "epochs_completed": len(
            training_history
        )
    })

    save_experiment_outputs(
        experiment_dir=experiment_dir,
        experiment_config=experiment_config,
        training_history=training_history,
        test_results=test_results,
        test_set=test_set
    )

    print(
        f"实验完成：{experiment_name}\n"
        f"MAE={test_results['mae']:.6f} | "
        f"MSE={test_results['mse']:.6f} | "
        f"RMSE={test_results['rmse']:.6f}"
    )

    return {
        "experiment_name": experiment_name,
        "requested_features": "+".join(
            requested_use_cols
        ),
        "actual_input_order": "+".join(
            actual_input_order
        ),
        "target_idx": target_idx,
        "input_dim": input_dim,

        "mae": test_results["mae"],
        "mse": test_results["mse"],
        "rmse": test_results["rmse"],

        "best_epoch": best_epoch,
        "best_val_mse_normalized": (
            best_val_loss
        ),

        "status": "success"
    }


# ============================================================
# 9. Stage2A批量实验
# ============================================================
def run_stage2a_experiments() -> None:
    print(
        "🚀 启动Stage 2A："
        "OT-only基准 vs OT+单协变量前向加入实验"
    )

    print(
        f"项目根目录：{PROJECT_ROOT}"
    )

    print(
        f"结果目录：{OUTPUT_DIR}"
    )

    print(
        "⚠️ 本次运行将清空并覆盖旧的"
        "stage2a_forward_addition结果。"
    )

    reset_output_directory(
        OUTPUT_DIR
    )

    results_summary = []
    base_mae = None

    for requested_use_cols in EXPERIMENTS:
        experiment_name = make_experiment_name(
            requested_use_cols
        )

        experiment_dir = os.path.join(
            OUTPUT_DIR,
            experiment_name
        )

        os.makedirs(
            experiment_dir,
            exist_ok=True
        )

        print("\n" + "=" * 80)
        print(
            f"Stage 2A实验：{experiment_name}"
        )
        print(
            f"请求变量：{requested_use_cols}"
        )
        print("=" * 80)

        try:
            result = run_single_experiment(
                requested_use_cols=list(
                    requested_use_cols
                ),
                experiment_name=experiment_name,
                experiment_dir=experiment_dir,
                seed=SEED
            )

            if experiment_name == "OT_only":
                base_mae = float(
                    result["mae"]
                )

                degradation = 0.0
                degradation_percent = 0.0

            elif base_mae is not None:
                degradation = (
                    float(result["mae"])
                    - base_mae
                )

                degradation_percent = (
                    degradation
                    / base_mae
                    * 100.0
                )

            else:
                degradation = np.nan
                degradation_percent = np.nan

            result["degradation_mae"] = (
                degradation
            )

            result[
                "degradation_percent"
            ] = degradation_percent

            results_summary.append(
                result
            )

            print(
                f"相对OT-only的MAE变化："
                f"{degradation:+.6f} "
                f"({degradation_percent:+.2f}%)"
            )

        except Exception:
            print(
                f"❌ 实验失败：{experiment_name}"
            )

            traceback.print_exc()

            results_summary.append({
                "experiment_name": (
                    experiment_name
                ),
                "requested_features": "+".join(
                    requested_use_cols
                ),
                "actual_input_order": None,
                "target_idx": None,
                "input_dim": len(
                    requested_use_cols
                ),

                "mae": np.nan,
                "mse": np.nan,
                "rmse": np.nan,

                "degradation_mae": np.nan,
                "degradation_percent": np.nan,

                "best_epoch": None,
                "best_val_mse_normalized": (
                    np.nan
                ),

                "status": "failed"
            })

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ========================================================
    # 10. 保存汇总结果
    # ========================================================
    summary_df = pd.DataFrame(
        results_summary
    )

    summary_columns = [
        "experiment_name",
        "requested_features",
        "actual_input_order",
        "target_idx",
        "input_dim",

        "mae",
        "mse",
        "rmse",

        "degradation_mae",
        "degradation_percent",

        "best_epoch",
        "best_val_mse_normalized",
        "status"
    ]

    summary_df = summary_df[
        summary_columns
    ]

    summary_path = os.path.join(
        OUTPUT_DIR,
        "stage2a_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    successful_df = summary_df[
        summary_df["status"] == "success"
    ].copy()

    if len(successful_df) > 1:
        ranking_df = successful_df[
            successful_df[
                "experiment_name"
            ] != "OT_only"
        ].sort_values(
            by="degradation_mae",
            ascending=False
        )

        ranking_path = os.path.join(
            OUTPUT_DIR,
            "stage2a_harmfulness_ranking.csv"
        )

        ranking_df.to_csv(
            ranking_path,
            index=False,
            encoding="utf-8-sig"
        )
    else:
        ranking_path = None

    print("\n" + "=" * 100)
    print("Stage 2A实验汇总")
    print("=" * 100)

    print_columns = [
        "experiment_name",
        "requested_features",
        "actual_input_order",
        "mae",
        "mse",
        "rmse",
        "degradation_mae",
        "degradation_percent",
        "status"
    ]

    print(
        summary_df[
            print_columns
        ].to_string(
            index=False,
            formatters={
                "mae": lambda value: (
                    ""
                    if pd.isna(value)
                    else f"{value:.6f}"
                ),
                "mse": lambda value: (
                    ""
                    if pd.isna(value)
                    else f"{value:.6f}"
                ),
                "rmse": lambda value: (
                    ""
                    if pd.isna(value)
                    else f"{value:.6f}"
                ),
                "degradation_mae": (
                    lambda value: (
                        ""
                        if pd.isna(value)
                        else f"{value:+.6f}"
                    )
                ),
                "degradation_percent": (
                    lambda value: (
                        ""
                        if pd.isna(value)
                        else f"{value:+.2f}%"
                    )
                )
            }
        )
    )

    print("\n结果已保存：")
    print(f"  汇总表：{summary_path}")

    if ranking_path is not None:
        print(
            f"  协变量危害排序：{ranking_path}"
        )

    print(
        "\n注意：degradation_mae > 0表示加入该协变量后"
        "OT预测MAE恶化；< 0表示预测得到改善。"
    )


if __name__ == "__main__":
    run_stage2a_experiments()