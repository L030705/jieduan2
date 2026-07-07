# scripts/stage2a_comprehensive_runner.py
# Stage 2A Comprehensive:
# OT-only + 6 single-covariate + 15 pairwise-covariate experiments

from __future__ import annotations

import copy
import importlib
import itertools
import json
import os
import random
import shutil
import sys
import traceback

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
# 1. 实验配置
# ============================================================
SEED = 42
TARGET = "OT"

COVARIATES = [
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL"
]

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_comprehensive"
)

# 交互残差小于基准指标的0.5%时，
# 暂时视为Near-additive，避免对极小差异过度解释。
INTERACTION_TOLERANCE_RATIO = 0.005


# ============================================================
# 2. 随机性控制
# ============================================================
def set_seed(seed=SEED):
    """
    每个独立实验开始前重新设置随机种子。

    对相同输入维度的实验，保证：
    - 模型初始化一致；
    - DataLoader打乱顺序一致；
    - Dropout随机序列一致。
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


def seed_worker(worker_id):
    """给DataLoader子进程设置可复现随机种子。"""
    del worker_id

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# 3. 通用工具
# ============================================================
def resolve_project_path(path):
    """将配置中的相对路径转换为项目绝对路径。"""
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(PROJECT_ROOT, path)
    )


def reset_output_directory():
    """
    删除旧的stage2a_comprehensive结果，
    确保目录里只留下本轮正确结果。
    """
    expected_path = os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "stage2a_comprehensive"
        )
    )

    actual_path = os.path.abspath(OUTPUT_DIR)

    if actual_path != expected_path:
        raise RuntimeError(
            "拒绝删除非预期目录：\n"
            f"实际目录：{actual_path}\n"
            f"允许目录：{expected_path}"
        )

    if os.path.exists(actual_path):
        shutil.rmtree(actual_path)

    os.makedirs(actual_path, exist_ok=True)


def save_json(data, file_path):
    """保存JSON文件。"""
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def make_experiment_name(use_cols):
    """
    生成不会冲突的实验名称。

    ['OT']                    -> OT_only
    ['OT', 'MULL']            -> OT_MULL
    ['OT', 'HULL', 'MULL']    -> OT_HULL_MULL
    """
    covariates = [
        variable
        for variable in use_cols
        if variable != TARGET
    ]

    if not covariates:
        return "OT_only"

    return "OT_" + "_".join(covariates)


def load_checkpoint(model, checkpoint_path, device):
    """兼容不同PyTorch版本加载权重。"""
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

    model.load_state_dict(state_dict)


def extract_target_prediction(
    outputs,
    target_idx,
    pred_len
):
    """
    从多变量模型输出中提取OT预测。

    输入：
        [Batch, Output Length, Channels]

    输出：
        [Batch, pred_len, 1]
    """
    if isinstance(outputs, tuple):
        outputs = outputs[0]

    if not torch.is_tensor(outputs):
        raise TypeError(
            f"模型输出类型异常：{type(outputs)}"
        )

    if outputs.ndim != 3:
        raise RuntimeError(
            "模型输出必须为三维："
            "[Batch, Prediction Length, Channels]，"
            f"实际形状：{tuple(outputs.shape)}"
        )

    if outputs.shape[1] < pred_len:
        raise RuntimeError(
            f"模型输出长度{outputs.shape[1]}小于"
            f"pred_len={pred_len}"
        )

    if target_idx >= outputs.shape[-1]:
        raise RuntimeError(
            f"target_idx={target_idx}超出模型输出通道数"
            f"{outputs.shape[-1]}"
        )

    return outputs[
        :,
        -pred_len:,
        target_idx:target_idx + 1
    ]


# ============================================================
# 4. 构建数据集和DataLoader
# ============================================================
def build_data_loaders(config, use_cols, seed):
    data_root = resolve_project_path(
        config.root_path
    )

    common_args = {
        "root_path": data_root,
        "size": [
            config.seq_len,
            config.label_len,
            config.pred_len
        ],
        "data_path": config.data_path,
        "target": TARGET,
        "scale": True,
        "use_cols": list(use_cols)
    }

    train_set = Dataset_ETT_hour_Stage2(
        flag="train",
        **common_args
    )

    val_set = Dataset_ETT_hour_Stage2(
        flag="val",
        **common_args
    )

    test_set = Dataset_ETT_hour_Stage2(
        flag="test",
        **common_args
    )

    actual_order = list(
        train_set.feature_names
    )

    if list(val_set.feature_names) != actual_order:
        raise RuntimeError(
            "训练集与验证集输入顺序不一致。"
        )

    if list(test_set.feature_names) != actual_order:
        raise RuntimeError(
            "训练集与测试集输入顺序不一致。"
        )

    if not (
        train_set.target_idx
        == val_set.target_idx
        == test_set.target_idx
    ):
        raise RuntimeError(
            "训练、验证、测试集target_idx不一致。"
        )

    if actual_order[train_set.target_idx] != TARGET:
        raise RuntimeError(
            "target_idx没有指向OT：\n"
            f"顺序：{actual_order}\n"
            f"target_idx：{train_set.target_idx}"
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

    # 三个集合均不丢弃最后一个Batch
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
# 5. 单轮训练
# ============================================================
def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    pred_len,
    target_idx
):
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
            outputs=outputs,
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

    return total_squared_error / total_elements


# ============================================================
# 6. 验证集评估
# ============================================================
def evaluate_normalized_mse(
    model,
    data_loader,
    device,
    pred_len,
    target_idx
):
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
                outputs=outputs,
                target_idx=target_idx,
                pred_len=pred_len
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

    return total_squared_error / total_elements


# ============================================================
# 7. 完整测试集推理
# ============================================================
def predict_test_set(
    model,
    test_loader,
    test_set,
    device,
    pred_len,
    target_idx
):
    model.eval()

    predictions_norm = []
    targets_norm = []
    local_indices = []

    with torch.no_grad():
        for batch_x, batch_y, batch_idx in test_loader:
            batch_x = batch_x.float().to(
                device,
                non_blocking=True
            )

            outputs = model(batch_x)

            prediction = extract_target_prediction(
                outputs=outputs,
                target_idx=target_idx,
                pred_len=pred_len
            )

            predictions_norm.append(
                prediction.detach().cpu().numpy()
            )

            targets_norm.append(
                batch_y.detach().cpu().numpy()
            )

            local_indices.append(
                batch_idx.detach().cpu().numpy()
            )

    predictions_norm = np.concatenate(
        predictions_norm,
        axis=0
    )

    targets_norm = np.concatenate(
        targets_norm,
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
            "测试集索引顺序异常，"
            "请确认shuffle=False。"
        )

    predictions = test_set.inverse_transform_target(
        predictions_norm
    )

    targets = test_set.inverse_transform_target(
        targets_norm
    )

    error = predictions - targets

    mae = float(
        np.mean(np.abs(error))
    )

    mse = float(
        np.mean(error ** 2)
    )

    rmse = float(
        np.sqrt(mse)
    )

    absolute_forecast_indices = (
        test_set
        .get_all_absolute_forecast_start_indices()
    )

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,

        "predictions": predictions,
        "targets": targets,

        "predictions_normalized": predictions_norm,
        "targets_normalized": targets_norm,

        "local_indices": local_indices,
        "absolute_forecast_indices": (
            absolute_forecast_indices
        )
    }


# ============================================================
# 8. 单实验完整流程
# ============================================================
def run_single_experiment(
    requested_use_cols,
    experiment_name,
    experiment_dir,
    seed=SEED
):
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

    config.enc_in = input_dim
    config.dec_in = input_dim
    config.c_out = input_dim

    print("\n" + "-" * 75)
    print(f"实验：{experiment_name}")
    print(f"请求变量集合：{requested_use_cols}")
    print(f"真实输入顺序：{actual_input_order}")
    print(f"OT索引：{target_idx}")
    print(f"输入维度：{input_dim}")
    print("-" * 75)

    # 模型初始化前重新设种子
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

    covariates = [
        variable
        for variable in requested_use_cols
        if variable != TARGET
    ]

    config_record = {
        "experiment_name": experiment_name,
        "requested_feature_set": (
            list(requested_use_cols)
        ),
        "actual_input_order": actual_input_order,

        "covariates": covariates,
        "target": TARGET,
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

        "seed": int(seed),
        "device": str(device),

        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "test_samples": len(test_set),

        "train_drop_last": False,
        "val_drop_last": False,
        "test_drop_last": False,

        "metric_scale": "original OT scale"
    }

    save_json(
        config_record,
        os.path.join(
            experiment_dir,
            "config.json"
        )
    )

    training_history = []

    best_val_loss = float("inf")
    best_epoch = -1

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

        if val_mse < best_val_loss:
            best_val_loss = float(val_mse)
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

    test_result = predict_test_set(
        model=model,
        test_loader=test_loader,
        test_set=test_set,
        device=device,
        pred_len=config.pred_len,
        target_idx=target_idx
    )

    # --------------------------------------------------------
    # 保存单实验结果
    # --------------------------------------------------------
    np.save(
        os.path.join(
            experiment_dir,
            "all_pred.npy"
        ),
        test_result["predictions"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "all_true.npy"
        ),
        test_result["targets"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "all_pred_normalized.npy"
        ),
        test_result["predictions_normalized"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "all_true_normalized.npy"
        ),
        test_result["targets_normalized"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "sample_indices.npy"
        ),
        test_result["local_indices"]
    )

    np.save(
        os.path.join(
            experiment_dir,
            "absolute_forecast_indices.npy"
        ),
        test_result["absolute_forecast_indices"]
    )

    pd.DataFrame(
        training_history
    ).to_csv(
        os.path.join(
            experiment_dir,
            "training_history.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    sample_metadata = test_set.forecast_meta.copy()

    sample_metadata.insert(
        0,
        "local_sample_index",
        test_result["local_indices"]
    )

    sample_metadata.insert(
        1,
        "absolute_forecast_index",
        test_result[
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
            experiment_dir,
            "sample_metadata.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    metrics = {
        "mae": test_result["mae"],
        "mse": test_result["mse"],
        "rmse": test_result["rmse"],
        "best_epoch": int(best_epoch),
        "best_val_mse_normalized": float(
            best_val_loss
        )
    }

    save_json(
        metrics,
        os.path.join(
            experiment_dir,
            "metrics.json"
        )
    )

    print(
        f"完成：{experiment_name} | "
        f"MAE={test_result['mae']:.6f} | "
        f"MSE={test_result['mse']:.6f} | "
        f"RMSE={test_result['rmse']:.6f}"
    )

    return {
        "experiment_name": experiment_name,

        "requested_features": "+".join(
            requested_use_cols
        ),

        "actual_input_order": "+".join(
            actual_input_order
        ),

        "covariate_count": len(covariates),

        "covariate_1": (
            covariates[0]
            if len(covariates) >= 1
            else ""
        ),

        "covariate_2": (
            covariates[1]
            if len(covariates) >= 2
            else ""
        ),

        "target_idx": target_idx,
        "input_dim": input_dim,

        "mae": test_result["mae"],
        "mse": test_result["mse"],
        "rmse": test_result["rmse"],

        "best_epoch": best_epoch,
        "best_val_mse_normalized": (
            best_val_loss
        ),

        "status": "success"
    }


# ============================================================
# 9. 生成22组实验
# ============================================================
def build_experiments():
    experiments = [[TARGET]]

    for covariate in COVARIATES:
        experiments.append(
            [TARGET, covariate]
        )

    for first, second in itertools.combinations(
        COVARIATES,
        2
    ):
        experiments.append(
            [TARGET, first, second]
        )

    return experiments


# ============================================================
# 10. 交互分类
# ============================================================
def classify_interaction(
    interaction_residual,
    baseline_metric
):
    """
    interaction_residual > 0：
        双变量组合比单变量退化之和更差，Amplifying

    interaction_residual < 0：
        双变量组合比单变量退化之和更好，Mitigating
    """
    tolerance = (
        abs(baseline_metric)
        * INTERACTION_TOLERANCE_RATIO
    )

    if interaction_residual > tolerance:
        return "Amplifying"

    if interaction_residual < -tolerance:
        return "Mitigating"

    return "Near-additive"


# ============================================================
# 11. 结果分析
# ============================================================
def analyze_results(results_df):
    successful_df = results_df[
        results_df["status"] == "success"
    ].copy()

    baseline_rows = successful_df[
        successful_df["covariate_count"] == 0
    ]

    if len(baseline_rows) != 1:
        raise RuntimeError(
            "未找到唯一的OT-only基准结果。"
        )

    baseline = baseline_rows.iloc[0]

    baseline_mae = float(
        baseline["mae"]
    )

    baseline_mse = float(
        baseline["mse"]
    )

    baseline_rmse = float(
        baseline["rmse"]
    )

    # --------------------------------------------------------
    # 所有实验相对基准的退化
    # --------------------------------------------------------
    for metric in ["mae", "mse", "rmse"]:
        baseline_value = float(
            baseline[metric]
        )

        successful_df[
            f"degradation_{metric}"
        ] = (
            successful_df[metric]
            - baseline_value
        )

        successful_df[
            f"degradation_{metric}_percent"
        ] = (
            successful_df[
                f"degradation_{metric}"
            ]
            / baseline_value
            * 100.0
        )

    # --------------------------------------------------------
    # 单变量主效应
    # --------------------------------------------------------
    single_df = successful_df[
        successful_df["covariate_count"] == 1
    ].copy()

    single_lookup = {}

    for _, row in single_df.iterrows():
        variable = row["covariate_1"]
        single_lookup[variable] = row

    if set(single_lookup.keys()) != set(COVARIATES):
        raise RuntimeError(
            "单变量结果不完整：\n"
            f"实际变量：{sorted(single_lookup.keys())}"
        )

    # --------------------------------------------------------
    # 双变量总效应与纯交互残差
    # --------------------------------------------------------
    pair_df = successful_df[
        successful_df["covariate_count"] == 2
    ].copy()

    pair_rows = []

    for _, pair_row in pair_df.iterrows():
        variable_a = pair_row["covariate_1"]
        variable_b = pair_row["covariate_2"]

        single_a = single_lookup[variable_a]
        single_b = single_lookup[variable_b]

        result = {
            "experiment_name": (
                pair_row["experiment_name"]
            ),
            "variable_a": variable_a,
            "variable_b": variable_b,

            "pair_mae": float(
                pair_row["mae"]
            ),
            "pair_mse": float(
                pair_row["mse"]
            ),
            "pair_rmse": float(
                pair_row["rmse"]
            )
        }

        for metric in ["mae", "mse", "rmse"]:
            baseline_value = float(
                baseline[metric]
            )

            single_a_value = float(
                single_a[metric]
            )

            single_b_value = float(
                single_b[metric]
            )

            pair_value = float(
                pair_row[metric]
            )

            single_a_degradation = (
                single_a_value
                - baseline_value
            )

            single_b_degradation = (
                single_b_value
                - baseline_value
            )

            pair_degradation = (
                pair_value
                - baseline_value
            )

            expected_additive = (
                single_a_degradation
                + single_b_degradation
            )

            interaction_residual = (
                pair_degradation
                - expected_additive
            )

            pair_vs_best_single = (
                pair_value
                - min(
                    single_a_value,
                    single_b_value
                )
            )

            pair_vs_worst_single = (
                pair_value
                - max(
                    single_a_value,
                    single_b_value
                )
            )

            result[
                f"single_a_degradation_{metric}"
            ] = single_a_degradation

            result[
                f"single_b_degradation_{metric}"
            ] = single_b_degradation

            result[
                f"pair_degradation_{metric}"
            ] = pair_degradation

            result[
                f"expected_additive_{metric}"
            ] = expected_additive

            result[
                f"interaction_residual_{metric}"
            ] = interaction_residual

            result[
                f"interaction_residual_{metric}_percent"
            ] = (
                interaction_residual
                / baseline_value
                * 100.0
            )

            result[
                f"pair_vs_best_single_{metric}"
            ] = pair_vs_best_single

            result[
                f"pair_vs_worst_single_{metric}"
            ] = pair_vs_worst_single

        # 主交互分类使用MAE
        result["interaction_type_mae"] = (
            classify_interaction(
                result[
                    "interaction_residual_mae"
                ],
                baseline_mae
            )
        )

        pair_rows.append(result)

    pair_analysis_df = pd.DataFrame(
        pair_rows
    )

    return (
        successful_df,
        single_df,
        pair_analysis_df,
        {
            "mae": baseline_mae,
            "mse": baseline_mse,
            "rmse": baseline_rmse
        }
    )


# ============================================================
# 12. 构建6×6矩阵
# ============================================================
def build_matrices(
    single_df,
    pair_analysis_df
):
    # 总退化矩阵：
    # 对角线=单变量退化
    # 非对角线=双变量组合总退化
    total_matrix = pd.DataFrame(
        np.nan,
        index=COVARIATES,
        columns=COVARIATES,
        dtype=float
    )

    # 纯交互残差矩阵：
    # 非对角线=Pair - SingleA - SingleB
    interaction_matrix = pd.DataFrame(
        np.nan,
        index=COVARIATES,
        columns=COVARIATES,
        dtype=float
    )

    interaction_type_matrix = pd.DataFrame(
        "",
        index=COVARIATES,
        columns=COVARIATES,
        dtype=object
    )

    for _, row in single_df.iterrows():
        variable = row["covariate_1"]

        total_matrix.loc[
            variable,
            variable
        ] = float(
            row["degradation_mae"]
        )

        interaction_matrix.loc[
            variable,
            variable
        ] = 0.0

        interaction_type_matrix.loc[
            variable,
            variable
        ] = "Single effect"

    for _, row in pair_analysis_df.iterrows():
        variable_a = row["variable_a"]
        variable_b = row["variable_b"]

        pair_degradation = float(
            row["pair_degradation_mae"]
        )

        interaction_residual = float(
            row["interaction_residual_mae"]
        )

        interaction_type = row[
            "interaction_type_mae"
        ]

        total_matrix.loc[
            variable_a,
            variable_b
        ] = pair_degradation

        total_matrix.loc[
            variable_b,
            variable_a
        ] = pair_degradation

        interaction_matrix.loc[
            variable_a,
            variable_b
        ] = interaction_residual

        interaction_matrix.loc[
            variable_b,
            variable_a
        ] = interaction_residual

        interaction_type_matrix.loc[
            variable_a,
            variable_b
        ] = interaction_type

        interaction_type_matrix.loc[
            variable_b,
            variable_a
        ] = interaction_type

    return (
        total_matrix,
        interaction_matrix,
        interaction_type_matrix
    )


# ============================================================
# 13. 主程序
# ============================================================
def run_comprehensive_experiments():
    print(
        "🚀 启动Stage 2A综合变量交互实验"
    )

    print(
        "实验数量："
        "1个OT-only + 6个单变量 + 15个双变量 = 22"
    )

    print(
        f"结果目录：{OUTPUT_DIR}"
    )

    print(
        "⚠️ 运行前将删除并覆盖旧的"
        "stage2a_comprehensive结果。"
    )

    reset_output_directory()

    experiments = build_experiments()
    results = []

    for use_cols in experiments:
        experiment_name = make_experiment_name(
            use_cols
        )

        experiment_dir = os.path.join(
            OUTPUT_DIR,
            experiment_name
        )

        os.makedirs(
            experiment_dir,
            exist_ok=True
        )

        print("\n" + "=" * 85)
        print(f"实验：{experiment_name}")
        print(f"请求变量：{use_cols}")
        print("=" * 85)

        try:
            result = run_single_experiment(
                requested_use_cols=list(use_cols),
                experiment_name=experiment_name,
                experiment_dir=experiment_dir,
                seed=SEED
            )

            results.append(result)

        except Exception:
            print(
                f"❌ 实验失败：{experiment_name}"
            )

            traceback.print_exc()

            covariates = [
                variable
                for variable in use_cols
                if variable != TARGET
            ]

            results.append({
                "experiment_name": (
                    experiment_name
                ),
                "requested_features": "+".join(
                    use_cols
                ),
                "actual_input_order": "",
                "covariate_count": len(
                    covariates
                ),
                "covariate_1": (
                    covariates[0]
                    if len(covariates) >= 1
                    else ""
                ),
                "covariate_2": (
                    covariates[1]
                    if len(covariates) >= 2
                    else ""
                ),
                "target_idx": np.nan,
                "input_dim": len(
                    use_cols
                ),
                "mae": np.nan,
                "mse": np.nan,
                "rmse": np.nan,
                "best_epoch": np.nan,
                "best_val_mse_normalized": (
                    np.nan
                ),
                "status": "failed"
            })

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_results_df = pd.DataFrame(
        results
    )

    raw_path = os.path.join(
        OUTPUT_DIR,
        "comprehensive_raw_results.csv"
    )

    raw_results_df.to_csv(
        raw_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 如果有实验失败，不生成交互结论
    failed_count = int(
        (
            raw_results_df["status"]
            != "success"
        ).sum()
    )

    if failed_count > 0:
        print(
            f"\n❌ 有{failed_count}个实验失败。"
            "请先修复失败实验，再重新运行，"
            "否则不能形成完整交互矩阵。"
        )
        print(f"原始结果已保存：{raw_path}")
        return

    (
        complete_results_df,
        single_df,
        pair_analysis_df,
        baseline_metrics
    ) = analyze_results(
        raw_results_df
    )

    # ========================================================
    # 14. 保存线性结果
    # ========================================================
    comprehensive_path = os.path.join(
        OUTPUT_DIR,
        "comprehensive_summary_linear.csv"
    )

    complete_results_df.to_csv(
        comprehensive_path,
        index=False,
        encoding="utf-8-sig"
    )

    single_path = os.path.join(
        OUTPUT_DIR,
        "single_variable_effects.csv"
    )

    single_df.sort_values(
        by="degradation_mae",
        ascending=False
    ).to_csv(
        single_path,
        index=False,
        encoding="utf-8-sig"
    )

    pair_path = os.path.join(
        OUTPUT_DIR,
        "pairwise_interaction_analysis.csv"
    )

    pair_analysis_df.sort_values(
        by="interaction_residual_mae",
        ascending=False
    ).to_csv(
        pair_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 15. 保存矩阵
    # ========================================================
    (
        total_matrix,
        interaction_matrix,
        interaction_type_matrix
    ) = build_matrices(
        single_df=single_df,
        pair_analysis_df=pair_analysis_df
    )

    # 保留原文件名：
    # 对角线单变量退化，非对角线双变量总退化
    total_matrix_path = os.path.join(
        OUTPUT_DIR,
        "comprehensive_matrix_6x6.csv"
    )

    total_matrix.to_csv(
        total_matrix_path,
        encoding="utf-8-sig"
    )

    interaction_matrix_path = os.path.join(
        OUTPUT_DIR,
        "interaction_residual_matrix_6x6.csv"
    )

    interaction_matrix.to_csv(
        interaction_matrix_path,
        encoding="utf-8-sig"
    )

    interaction_type_path = os.path.join(
        OUTPUT_DIR,
        "interaction_type_matrix_6x6.csv"
    )

    interaction_type_matrix.to_csv(
        interaction_type_path,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 16. 保存分析定义
    # ========================================================
    metadata = {
        "baseline_metrics": baseline_metrics,
        "seed": SEED,
        "target": TARGET,
        "covariates": COVARIATES,

        "pair_total_degradation_definition": (
            "Metric(OT+A+B) - Metric(OT-only)"
        ),

        "interaction_residual_definition": (
            "[Metric(OT+A+B)-Metric(OT-only)] "
            "- [Metric(OT+A)-Metric(OT-only)] "
            "- [Metric(OT+B)-Metric(OT-only)]"
        ),

        "interaction_interpretation": {
            "positive": (
                "Amplifying: pair is worse than "
                "the additive expectation"
            ),
            "negative": (
                "Mitigating: pair is better than "
                "the additive expectation"
            ),
            "near_zero": (
                "Near-additive"
            )
        },

        "interaction_tolerance_ratio": (
            INTERACTION_TOLERANCE_RATIO
        ),

        "warning": (
            "Results are based on one random seed. "
            "Interaction rankings should ideally be "
            "validated with multiple seeds."
        )
    }

    metadata_path = os.path.join(
        OUTPUT_DIR,
        "interaction_analysis_metadata.json"
    )

    save_json(
        metadata,
        metadata_path
    )

    # ========================================================
    # 17. 终端汇总
    # ========================================================
    print("\n" + "=" * 110)
    print("Stage 2A综合实验完成")
    print("=" * 110)

    print("\n单变量MAE退化排序：")

    single_print = single_df[
        [
            "experiment_name",
            "covariate_1",
            "mae",
            "degradation_mae",
            "degradation_mae_percent"
        ]
    ].sort_values(
        by="degradation_mae",
        ascending=False
    )

    print(
        single_print.to_string(
            index=False,
            formatters={
                "mae": "{:.6f}".format,
                "degradation_mae": (
                    "{:+.6f}".format
                ),
                "degradation_mae_percent": (
                    "{:+.2f}%".format
                )
            }
        )
    )

    print("\n交互放大最强的前5组：")

    amplifying_top = pair_analysis_df.sort_values(
        by="interaction_residual_mae",
        ascending=False
    ).head(5)

    print(
        amplifying_top[
            [
                "variable_a",
                "variable_b",
                "pair_degradation_mae",
                "expected_additive_mae",
                "interaction_residual_mae",
                "interaction_type_mae"
            ]
        ].to_string(
            index=False,
            formatters={
                "pair_degradation_mae": (
                    "{:+.6f}".format
                ),
                "expected_additive_mae": (
                    "{:+.6f}".format
                ),
                "interaction_residual_mae": (
                    "{:+.6f}".format
                )
            }
        )
    )

    print("\n交互缓解最强的前5组：")

    mitigating_top = pair_analysis_df.sort_values(
        by="interaction_residual_mae",
        ascending=True
    ).head(5)

    print(
        mitigating_top[
            [
                "variable_a",
                "variable_b",
                "pair_degradation_mae",
                "expected_additive_mae",
                "interaction_residual_mae",
                "interaction_type_mae"
            ]
        ].to_string(
            index=False,
            formatters={
                "pair_degradation_mae": (
                    "{:+.6f}".format
                ),
                "expected_additive_mae": (
                    "{:+.6f}".format
                ),
                "interaction_residual_mae": (
                    "{:+.6f}".format
                )
            }
        )
    )

    print("\n结果文件：")
    print(f"  原始结果：{raw_path}")
    print(f"  完整线性表：{comprehensive_path}")
    print(f"  单变量效应：{single_path}")
    print(f"  双变量交互：{pair_path}")
    print(f"  总退化矩阵：{total_matrix_path}")
    print(f"  交互残差矩阵：{interaction_matrix_path}")
    print(f"  交互类型矩阵：{interaction_type_path}")
    print(f"  分析定义：{metadata_path}")

    print(
        "\n解释规则：\n"
        "  pair_degradation_mae > 0："
        "双变量组合相对OT-only恶化。\n"
        "  interaction_residual_mae > 0："
        "双变量产生额外放大效应。\n"
        "  interaction_residual_mae < 0："
        "双变量产生缓解或抵消效应。"
    )


if __name__ == "__main__":
    run_comprehensive_experiments()