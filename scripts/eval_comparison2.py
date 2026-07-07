# scripts/eval_comparison2.py
# Baseline vs Static Gate vs Dynamic Gate
#
# 最终修正版：
# 1. 自动读取真实变量顺序；
# 2. 自动定位OT通道；
# 3. 在完整测试集上统一计算指标；
# 4. 对OT单独反归一化；
# 5. 保存Static/Dynamic Gate及其真实标签；
# 6. 不需要重新训练任何模型。

from __future__ import annotations

import importlib
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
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
from datasets.etth1_dataset import Dataset_ETT_hour


# ============================================================
# 1. 基础配置
# ============================================================
MODEL_NAMES = [
    "itransformer",
    "itransformer_gate",
    "itransformer_dynamic"
]

MODEL_DISPLAY_NAMES = {
    "itransformer": "Baseline (iTransformer)",
    "itransformer_gate": "Static Gate",
    "itransformer_dynamic": "Dynamic Gate"
}

TARGET = "OT"


# ============================================================
# 2. 路径及JSON工具
# ============================================================
def resolve_project_path(path: str) -> str:
    """
    将配置中的相对路径转换为相对于项目根目录的绝对路径。
    """
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            path
        )
    )


def to_json_compatible(value: Any) -> Any:
    """
    递归转换为JSON可保存对象。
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
    保存JSON文件。
    """
    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            to_json_compatible(data),
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# 3. 读取模型配置并检查一致性
# ============================================================
def load_all_configs() -> Dict[str, Any]:
    """
    读取三个模型的配置，并检查会影响公平评估的关键参数。
    """
    configs = {
        model_name: get_exp_config(model_name)
        for model_name in MODEL_NAMES
    }

    reference_name = MODEL_NAMES[0]
    reference_config = configs[reference_name]

    critical_parameters = [
        "seq_len",
        "label_len",
        "pred_len",
        "features",
        "data_path",
        "enc_in"
    ]

    for model_name in MODEL_NAMES[1:]:
        current_config = configs[model_name]

        for parameter_name in critical_parameters:
            reference_value = getattr(
                reference_config,
                parameter_name
            )

            current_value = getattr(
                current_config,
                parameter_name
            )

            if current_value != reference_value:
                raise RuntimeError(
                    "三个模型的关键配置不一致，"
                    "不能直接进行公平比较：\n"
                    f"参数：{parameter_name}\n"
                    f"{reference_name}：{reference_value}\n"
                    f"{model_name}：{current_value}"
                )

        reference_root = resolve_project_path(
            reference_config.root_path
        )

        current_root = resolve_project_path(
            current_config.root_path
        )

        if reference_root != current_root:
            raise RuntimeError(
                "三个模型的数据根目录不一致：\n"
                f"{reference_name}：{reference_root}\n"
                f"{model_name}：{current_root}"
            )

    print("\n✅ 三个模型的关键实验配置一致")

    for parameter_name in critical_parameters:
        print(
            f"   {parameter_name}: "
            f"{getattr(reference_config, parameter_name)}"
        )

    return configs


# ============================================================
# 4. 读取真实变量顺序
# ============================================================
def get_feature_order(
    config,
    test_set: Dataset_ETT_hour
) -> Tuple[List[str], int]:
    """
    完全复刻Dataset_ETT_hour的变量提取顺序。

    Dataset_ETT_hour中：
        cols_data = df_raw.columns[1:].tolist()

    因此M/MS模式下，真实输入顺序就是CSV中除date外的顺序。
    """
    csv_path = os.path.join(
        resolve_project_path(config.root_path),
        config.data_path
    )

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"找不到ETTh1数据文件：{csv_path}"
        )

    csv_columns = pd.read_csv(
        csv_path,
        nrows=0
    ).columns.tolist()

    if len(csv_columns) < 2:
        raise ValueError(
            f"CSV列数异常：{csv_columns}"
        )

    if config.features in ["M", "MS"]:
        feature_names = csv_columns[1:]

    elif config.features == "S":
        feature_names = [TARGET]

    else:
        raise ValueError(
            f"不支持的features模式：{config.features}"
        )

    dataset_channels = int(
        test_set.data_x.shape[-1]
    )

    if len(feature_names) != dataset_channels:
        raise RuntimeError(
            "CSV变量数量与Dataset输入维度不一致：\n"
            f"CSV变量顺序：{feature_names}\n"
            f"CSV变量数：{len(feature_names)}\n"
            f"Dataset通道数：{dataset_channels}"
        )

    if TARGET not in feature_names:
        raise RuntimeError(
            f"真实变量顺序中没有OT：{feature_names}"
        )

    target_idx = feature_names.index(
        TARGET
    )

    print("\n" + "=" * 72)
    print("真实输入变量顺序")
    print("=" * 72)

    for channel_index, feature_name in enumerate(
        feature_names
    ):
        target_mark = (
            "  ← Target"
            if feature_name == TARGET
            else ""
        )

        print(
            f"Channel {channel_index}: "
            f"{feature_name}{target_mark}"
        )

    print("-" * 72)
    print(f"OT真实索引：{target_idx}")
    print(f"输入通道数：{dataset_channels}")

    if target_idx == dataset_channels - 1:
        print("✅ OT位于最后一个通道。")
    else:
        print(
            "ℹ️ OT不在最后一个通道，"
            "本脚本将使用真实target_idx。"
        )

    return feature_names, target_idx


# ============================================================
# 5. 构建统一测试集
# ============================================================
def build_test_loader(
    base_config
) -> Tuple[Dataset_ETT_hour, DataLoader]:
    """
    为三个模型构建完全相同的测试集。
    """
    data_root = resolve_project_path(
        base_config.root_path
    )

    test_set = Dataset_ETT_hour(
        root_path=data_root,
        flag="test",
        size=[
            base_config.seq_len,
            base_config.label_len,
            base_config.pred_len
        ],
        data_path=base_config.data_path,
        features=base_config.features,
        target=TARGET,
        scale=True
    )

    num_workers = int(
        getattr(
            base_config,
            "num_workers",
            0
        )
    )

    test_loader = DataLoader(
        test_set,
        batch_size=base_config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0
    )

    if len(test_set) <= 0:
        raise RuntimeError(
            "测试集为空。"
        )

    print("\n✅ 统一测试集构建完成")
    print(f"   测试样本数：{len(test_set)}")
    print(f"   Batch size：{base_config.batch_size}")
    print(f"   输入数据形状：{test_set.data_x.shape}")

    return test_set, test_loader


# ============================================================
# 6. 加载模型与Checkpoint
# ============================================================
def load_model_and_weights(
    model_name: str,
    config,
    device: torch.device
):
    """
    严格加载模型和最佳Checkpoint。
    """
    model_module = importlib.import_module(
        f"models.{model_name.lower()}"
    )

    model_class = getattr(
        model_module,
        "Model"
    )

    model = model_class(
        config
    ).to(device)

    checkpoint_path = os.path.join(
        PROJECT_ROOT,
        "checkpoints",
        f"{config.model_name}_best.pth"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到{model_name}的Checkpoint：\n"
            f"{checkpoint_path}"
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

    model.eval()

    print(
        f"✅ 已加载：{MODEL_DISPLAY_NAMES[model_name]}\n"
        f"   Checkpoint：{checkpoint_path}"
    )

    return model, checkpoint_path


# ============================================================
# 7. OT反归一化工具
# ============================================================
def get_target_scaler_parameters(
    test_set: Dataset_ETT_hour,
    target_idx: int
) -> Tuple[float, float]:
    """
    获取OT在StandardScaler中的均值和标准差。

    Dataset_ETT_hour的Scaler由训练集拟合，
    因此可以安全用于测试预测反归一化。
    """
    if not hasattr(test_set, "scaler"):
        raise AttributeError(
            "Dataset中不存在scaler。"
        )

    scaler_mean = np.asarray(
        test_set.scaler.mean_
    )

    scaler_scale = np.asarray(
        test_set.scaler.scale_
    )

    if target_idx >= len(scaler_mean):
        raise RuntimeError(
            "target_idx超出Scaler范围。"
        )

    target_mean = float(
        scaler_mean[target_idx]
    )

    target_scale = float(
        scaler_scale[target_idx]
    )

    if not np.isfinite(target_mean):
        raise RuntimeError(
            "OT归一化均值不是有限数。"
        )

    if (
        not np.isfinite(target_scale)
        or target_scale <= 0
    ):
        raise RuntimeError(
            f"OT归一化标准差异常：{target_scale}"
        )

    print("\n✅ 已读取OT反归一化参数")
    print(f"   Mean：{target_mean:.6f}")
    print(f"   Scale：{target_scale:.6f}")

    return target_mean, target_scale


def inverse_transform_target(
    normalized_data: np.ndarray,
    target_mean: float,
    target_scale: float
) -> np.ndarray:
    """
    对OT预测或真实值进行单变量反归一化。
    """
    return (
        normalized_data
        * target_scale
        + target_mean
    )


# ============================================================
# 8. 完整测试集评估
# ============================================================
def evaluate_model(
    model,
    data_loader: DataLoader,
    test_set: Dataset_ETT_hour,
    device: torch.device,
    pred_len: int,
    target_idx: int,
    target_mean: float,
    target_scale: float
) -> Dict[str, Any]:
    """
    在完整测试集上评估OT。

    不再对每个Batch的Loss简单平均，而是：
        1. 收集所有测试样本；
        2. 提取真实OT通道；
        3. 进行OT反归一化；
        4. 对完整预测矩阵统一计算指标。
    """
    model.eval()

    prediction_batches = []
    target_batches = []

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.float().to(
                device,
                non_blocking=True
            )

            batch_y = batch_y.float().to(
                device,
                non_blocking=True
            )

            outputs = model(
                batch_x
            )

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            if not torch.is_tensor(outputs):
                raise TypeError(
                    "模型输出必须是Tensor。"
                )

            if outputs.ndim != 3:
                raise RuntimeError(
                    "模型输出应为三维："
                    "[Batch, pred_len, Channels]，"
                    f"实际形状：{tuple(outputs.shape)}"
                )

            prediction = outputs[
                :,
                -pred_len:,
                target_idx:target_idx + 1
            ]

            target = batch_y[
                :,
                -pred_len:,
                target_idx:target_idx + 1
            ]

            if prediction.shape != target.shape:
                raise RuntimeError(
                    "预测与真实值形状不一致：\n"
                    f"Prediction：{tuple(prediction.shape)}\n"
                    f"Target：{tuple(target.shape)}"
                )

            prediction_batches.append(
                prediction
                .detach()
                .cpu()
                .numpy()
            )

            target_batches.append(
                target
                .detach()
                .cpu()
                .numpy()
            )

    if len(prediction_batches) == 0:
        raise RuntimeError(
            "测试DataLoader为空。"
        )

    predictions_normalized = np.concatenate(
        prediction_batches,
        axis=0
    )

    targets_normalized = np.concatenate(
        target_batches,
        axis=0
    )

    if predictions_normalized.shape[0] != len(
        test_set
    ):
        raise RuntimeError(
            "预测样本数与测试集长度不一致：\n"
            f"预测样本数：{predictions_normalized.shape[0]}\n"
            f"测试集长度：{len(test_set)}"
        )

    if (
        predictions_normalized.shape
        != targets_normalized.shape
    ):
        raise RuntimeError(
            "完整预测与真实值形状不一致。"
        )

    if not np.all(
        np.isfinite(predictions_normalized)
    ):
        raise RuntimeError(
            "模型预测中包含NaN或Inf。"
        )

    predictions_original = inverse_transform_target(
        normalized_data=predictions_normalized,
        target_mean=target_mean,
        target_scale=target_scale
    )

    targets_original = inverse_transform_target(
        normalized_data=targets_normalized,
        target_mean=target_mean,
        target_scale=target_scale
    )

    # 原始OT尺度指标
    original_errors = (
        predictions_original
        - targets_original
    )

    mae_original = float(
        np.mean(
            np.abs(original_errors)
        )
    )

    mse_original = float(
        np.mean(
            original_errors ** 2
        )
    )

    rmse_original = float(
        np.sqrt(mse_original)
    )

    # 归一化尺度指标，仅用于核查
    normalized_errors = (
        predictions_normalized
        - targets_normalized
    )

    mae_normalized = float(
        np.mean(
            np.abs(normalized_errors)
        )
    )

    mse_normalized = float(
        np.mean(
            normalized_errors ** 2
        )
    )

    rmse_normalized = float(
        np.sqrt(mse_normalized)
    )

    return {
        "original": {
            "mae": mae_original,
            "mse": mse_original,
            "rmse": rmse_original
        },

        "normalized": {
            "mae": mae_normalized,
            "mse": mse_normalized,
            "rmse": rmse_normalized
        },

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
        )
    }


# ============================================================
# 9. 改善率
# ============================================================
def calculate_improvement_percent(
    baseline_value: float,
    model_value: float
) -> float:
    """
    正值表示模型相对Baseline改善；
    负值表示模型相对Baseline恶化。
    """
    if (
        not np.isfinite(baseline_value)
        or not np.isfinite(model_value)
        or baseline_value == 0
    ):
        return np.nan

    return (
        (baseline_value - model_value)
        / baseline_value
        * 100.0
    )


# ============================================================
# 10. 保存变量顺序
# ============================================================
def save_feature_order(
    feature_names: List[str],
    gate_save_dir: str
) -> str:
    """
    保存Gate矩阵的真实变量顺序。
    """
    feature_order_path = os.path.join(
        gate_save_dir,
        "gate_feature_order.json"
    )

    save_json(
        feature_names,
        feature_order_path
    )

    print(
        "💾 Gate真实变量顺序已保存："
        f"{feature_order_path}"
    )

    return feature_order_path


# ============================================================
# 11. Gate保存
# ============================================================
def save_static_gate(
    model,
    labels: List[str],
    gate_save_dir: str,
    table_save_dir: str
) -> None:
    """
    保存Static Gate权重和带标签CSV。
    """
    if not hasattr(
        model,
        "get_gate_weights"
    ):
        print(
            "⚠️ Static Gate模型没有get_gate_weights接口。"
        )
        return

    static_tensor = (
        model
        .get_gate_weights()
        .detach()
        .cpu()
    )

    static_weights = static_tensor.numpy()

    if static_weights.ndim != 1:
        raise RuntimeError(
            "Static Gate权重应为一维："
            f"[N_variables]，实际为{static_weights.shape}"
        )

    if len(static_weights) != len(labels):
        raise RuntimeError(
            "Static Gate权重数与变量数不一致。"
        )

    static_path = os.path.join(
        gate_save_dir,
        "gate_weight_static.npy"
    )

    np.save(
        static_path,
        static_weights
    )

    static_df = pd.DataFrame({
        "Channel Index": np.arange(
            len(labels)
        ),
        "Variable": labels,
        "Static Gate Weight": static_weights
    })

    static_csv_path = os.path.join(
        table_save_dir,
        "static_gate_summary.csv"
    )

    static_df.to_csv(
        static_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n💾 Static Gate结果已保存")
    print(f"   NPY：{static_path}")
    print(f"   CSV：{static_csv_path}")
    print(f"   Shape：{static_weights.shape}")


def save_dynamic_gate(
    model,
    test_set: Dataset_ETT_hour,
    labels: List[str],
    gate_save_dir: str,
    table_save_dir: str
) -> None:
    """
    保存完整测试集Dynamic Gate矩阵。
    """
    if not hasattr(
        model,
        "get_gate_weights"
    ):
        print(
            "⚠️ Dynamic Gate模型没有get_gate_weights接口。"
        )
        return

    dynamic_tensor = (
        model
        .get_gate_weights()
        .detach()
        .cpu()
    )

    dyn_matrix = dynamic_tensor.numpy()

    if dyn_matrix.ndim != 2:
        raise RuntimeError(
            "Dynamic Gate矩阵应为二维："
            "[Samples, Variables]，"
            f"实际形状：{dyn_matrix.shape}"
        )

    if dyn_matrix.shape[0] != len(test_set):
        raise RuntimeError(
            "Dynamic Gate样本数与测试集不一致：\n"
            f"Gate样本数：{dyn_matrix.shape[0]}\n"
            f"测试集样本数：{len(test_set)}"
        )

    if dyn_matrix.shape[1] != len(labels):
        raise RuntimeError(
            "Dynamic Gate变量数与真实标签不一致：\n"
            f"Gate变量数：{dyn_matrix.shape[1]}\n"
            f"标签数：{len(labels)}"
        )

    if not np.all(
        np.isfinite(dyn_matrix)
    ):
        raise RuntimeError(
            "Dynamic Gate矩阵中包含NaN或Inf。"
        )

    mean_dyn = np.mean(
        dyn_matrix,
        axis=0
    )

    std_dyn = np.std(
        dyn_matrix,
        axis=0,
        ddof=0
    )

    min_dyn = np.min(
        dyn_matrix,
        axis=0
    )

    max_dyn = np.max(
        dyn_matrix,
        axis=0
    )

    print(
        "\n"
        + "=" * 18
        + " Dynamic Gate样本级核查 "
        + "=" * 18
    )

    print(
        "完整Dynamic Gate矩阵形状："
        f"{dyn_matrix.shape}\n"
    )

    print(
        f"{'Index':<7}"
        f"{'Variable':<10}"
        f"{'Mean':<12}"
        f"{'Std':<12}"
        f"{'Min':<12}"
        f"{'Max':<12}"
    )

    print("-" * 65)

    for index, (
        variable_name,
        mean_value,
        std_value,
        min_value,
        max_value
    ) in enumerate(
        zip(
            labels,
            mean_dyn,
            std_dyn,
            min_dyn,
            max_dyn
        )
    ):
        print(
            f"{index:<7}"
            f"{variable_name:<10}"
            f"{mean_value:<12.4f}"
            f"{std_value:<12.4f}"
            f"{min_value:<12.4f}"
            f"{max_value:<12.4f}"
        )

    dynamic_full_path = os.path.join(
        gate_save_dir,
        "gate_weight_dynamic_full.npy"
    )

    dynamic_mean_path = os.path.join(
        gate_save_dir,
        "gate_weight_dynamic_mean.npy"
    )

    dynamic_std_path = os.path.join(
        gate_save_dir,
        "gate_weight_dynamic_std.npy"
    )

    np.save(
        dynamic_full_path,
        dyn_matrix
    )

    np.save(
        dynamic_mean_path,
        mean_dyn
    )

    np.save(
        dynamic_std_path,
        std_dyn
    )

    gate_summary_df = pd.DataFrame({
        "Channel Index": np.arange(
            len(labels)
        ),
        "Variable": labels,
        "Mean": mean_dyn,
        "Std": std_dyn,
        "Min": min_dyn,
        "Max": max_dyn
    })

    gate_summary_path = os.path.join(
        table_save_dir,
        "dynamic_gate_summary.csv"
    )

    gate_summary_df.to_csv(
        gate_summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n💾 Dynamic Gate结果已保存")
    print(f"   完整矩阵：{dynamic_full_path}")
    print(f"   均值向量：{dynamic_mean_path}")
    print(f"   标准差向量：{dynamic_std_path}")
    print(f"   带标签统计：{gate_summary_path}")
    print(f"   真实变量顺序：{labels}")


# ============================================================
# 12. 主流程
# ============================================================
def run_comparison() -> None:
    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "📡 正在启动Baseline、Static Gate、"
        "Dynamic Gate最终对比评估"
    )

    print(f"Device：{device}")
    print(f"Project root：{PROJECT_ROOT}")

    # --------------------------------------------------------
    # 12.1 读取和校验配置
    # --------------------------------------------------------
    configs = load_all_configs()

    base_config = configs[
        "itransformer"
    ]

    # --------------------------------------------------------
    # 12.2 测试集
    # --------------------------------------------------------
    test_set, test_loader = build_test_loader(
        base_config
    )

    labels, target_idx = get_feature_order(
        base_config,
        test_set
    )

    target_mean, target_scale = (
        get_target_scaler_parameters(
            test_set,
            target_idx
        )
    )

    pred_len = int(
        base_config.pred_len
    )

    # --------------------------------------------------------
    # 12.3 输出目录
    # --------------------------------------------------------
    gate_save_dir = os.path.join(
        PROJECT_ROOT,
        "analysis_results",
        "attention_maps"
    )

    table_save_dir = os.path.join(
        PROJECT_ROOT,
        "analysis_results",
        "tables"
    )

    os.makedirs(
        gate_save_dir,
        exist_ok=True
    )

    os.makedirs(
        table_save_dir,
        exist_ok=True
    )

    feature_order_path = save_feature_order(
        labels,
        gate_save_dir
    )

    # --------------------------------------------------------
    # 12.4 加载三个模型
    # --------------------------------------------------------
    models = {}
    checkpoint_paths = {}

    for model_name in MODEL_NAMES:
        print(
            f"\n⏳ 正在加载并评估："
            f"{MODEL_DISPLAY_NAMES[model_name]}"
        )

        model, checkpoint_path = (
            load_model_and_weights(
                model_name=model_name,
                config=configs[model_name],
                device=device
            )
        )

        models[model_name] = model
        checkpoint_paths[
            model_name
        ] = checkpoint_path

    # --------------------------------------------------------
    # 12.5 Dynamic Gate历史清空
    # --------------------------------------------------------
    dynamic_model = models[
        "itransformer_dynamic"
    ]

    if hasattr(
        dynamic_model,
        "clear_gate_history"
    ):
        dynamic_model.clear_gate_history()

    # --------------------------------------------------------
    # 12.6 三个模型统一评估
    # --------------------------------------------------------
    evaluation_results = {}

    for model_name in MODEL_NAMES:
        print(
            f"\n🔍 正在评估："
            f"{MODEL_DISPLAY_NAMES[model_name]}"
        )

        evaluation_results[
            model_name
        ] = evaluate_model(
            model=models[model_name],
            data_loader=test_loader,
            test_set=test_set,
            device=device,
            pred_len=pred_len,
            target_idx=target_idx,
            target_mean=target_mean,
            target_scale=target_scale
        )

        original_metrics = (
            evaluation_results[
                model_name
            ]["original"]
        )

        normalized_metrics = (
            evaluation_results[
                model_name
            ]["normalized"]
        )

        print(
            "   原始OT尺度："
            f"MAE={original_metrics['mae']:.6f}, "
            f"MSE={original_metrics['mse']:.6f}, "
            f"RMSE={original_metrics['rmse']:.6f}"
        )

        print(
            "   归一化尺度："
            f"MAE={normalized_metrics['mae']:.6f}, "
            f"MSE={normalized_metrics['mse']:.6f}, "
            f"RMSE={normalized_metrics['rmse']:.6f}"
        )

    # --------------------------------------------------------
    # 12.7 提取最终指标
    # --------------------------------------------------------
    base_metrics = evaluation_results[
        "itransformer"
    ]["original"]

    static_metrics = evaluation_results[
        "itransformer_gate"
    ]["original"]

    dynamic_metrics = evaluation_results[
        "itransformer_dynamic"
    ]["original"]

    metric_names = [
        "mae",
        "mse",
        "rmse"
    ]

    improvements = {
        metric_name: calculate_improvement_percent(
            baseline_value=base_metrics[
                metric_name
            ],
            model_value=dynamic_metrics[
                metric_name
            ]
        )
        for metric_name in metric_names
    }

    # ========================================================
    # 13. 最终性能表
    # ========================================================
    print("\n" + "🔥" * 30)
    print("       STAGE 4 三模型最终性能对比")
    print("       Metric scale: original OT scale")
    print("🔥" * 30)

    print(
        f"{'Metric':<8} | "
        f"{'Baseline':<15} | "
        f"{'Static Gate':<15} | "
        f"{'Dynamic Gate':<15} | "
        f"{'Dyn vs Base'}"
    )

    print("-" * 82)

    for metric_name in metric_names:
        print(
            f"{metric_name.upper():<8} | "
            f"{base_metrics[metric_name]:<15.6f} | "
            f"{static_metrics[metric_name]:<15.6f} | "
            f"{dynamic_metrics[metric_name]:<15.6f} | "
            f"{improvements[metric_name]:+.2f}%"
        )

    print("-" * 82)

    # --------------------------------------------------------
    # 13.1 保存原始尺度性能表
    # --------------------------------------------------------
    original_metrics_df = pd.DataFrame({
        "Metric": [
            "MAE",
            "MSE",
            "RMSE"
        ],

        "Metric Scale": [
            "Original OT scale"
        ] * 3,

        "Baseline_iTransformer": [
            base_metrics["mae"],
            base_metrics["mse"],
            base_metrics["rmse"]
        ],

        "Static_Gate": [
            static_metrics["mae"],
            static_metrics["mse"],
            static_metrics["rmse"]
        ],

        "Dynamic_Gate": [
            dynamic_metrics["mae"],
            dynamic_metrics["mse"],
            dynamic_metrics["rmse"]
        ],

        "Dynamic_vs_Baseline_Improvement_Percent": [
            improvements["mae"],
            improvements["mse"],
            improvements["rmse"]
        ]
    })

    metrics_save_path = os.path.join(
        table_save_dir,
        "baseline_static_dynamic_comparison.csv"
    )

    original_metrics_df.to_csv(
        metrics_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 13.2 保存归一化尺度核查表
    # --------------------------------------------------------
    normalized_metrics_df = pd.DataFrame({
        "Metric": [
            "MAE",
            "MSE",
            "RMSE"
        ],

        "Baseline_iTransformer": [
            evaluation_results[
                "itransformer"
            ]["normalized"]["mae"],

            evaluation_results[
                "itransformer"
            ]["normalized"]["mse"],

            evaluation_results[
                "itransformer"
            ]["normalized"]["rmse"]
        ],

        "Static_Gate": [
            evaluation_results[
                "itransformer_gate"
            ]["normalized"]["mae"],

            evaluation_results[
                "itransformer_gate"
            ]["normalized"]["mse"],

            evaluation_results[
                "itransformer_gate"
            ]["normalized"]["rmse"]
        ],

        "Dynamic_Gate": [
            evaluation_results[
                "itransformer_dynamic"
            ]["normalized"]["mae"],

            evaluation_results[
                "itransformer_dynamic"
            ]["normalized"]["mse"],

            evaluation_results[
                "itransformer_dynamic"
            ]["normalized"]["rmse"]
        ]
    })

    normalized_metrics_path = os.path.join(
        table_save_dir,
        "baseline_static_dynamic_comparison_normalized.csv"
    )

    normalized_metrics_df.to_csv(
        normalized_metrics_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n💾 性能结果已保存")
    print(f"   原始尺度：{metrics_save_path}")
    print(f"   归一化核查：{normalized_metrics_path}")

    # ========================================================
    # 14. 保存Gate
    # ========================================================
    save_static_gate(
        model=models[
            "itransformer_gate"
        ],
        labels=labels,
        gate_save_dir=gate_save_dir,
        table_save_dir=table_save_dir
    )

    save_dynamic_gate(
        model=models[
            "itransformer_dynamic"
        ],
        test_set=test_set,
        labels=labels,
        gate_save_dir=gate_save_dir,
        table_save_dir=table_save_dir
    )

    # ========================================================
    # 15. 保存评估元数据
    # ========================================================
    metadata = {
        "metric_scale_for_main_table": (
            "Original OT scale"
        ),

        "normalized_metrics_saved_for_checking": True,

        "evaluation_method": (
            "Collect all test predictions, inverse-transform "
            "the OT channel, and compute metrics globally."
        ),

        "test_samples": int(
            len(test_set)
        ),

        "seq_len": int(
            base_config.seq_len
        ),

        "pred_len": int(
            base_config.pred_len
        ),

        "feature_order": labels,
        "target": TARGET,
        "target_idx": int(
            target_idx
        ),

        "target_scaler_mean": float(
            target_mean
        ),

        "target_scaler_scale": float(
            target_scale
        ),

        "checkpoint_paths": {
            model_name: os.path.relpath(
                checkpoint_paths[
                    model_name
                ],
                PROJECT_ROOT
            )
            for model_name in MODEL_NAMES
        },

        "main_results": {
            "baseline": base_metrics,
            "static_gate": static_metrics,
            "dynamic_gate": dynamic_metrics,
            "dynamic_vs_baseline_improvement_percent": (
                improvements
            )
        },

        "gate_feature_order_path": os.path.relpath(
            feature_order_path,
            PROJECT_ROOT
        )
    }

    metadata_path = os.path.join(
        table_save_dir,
        "baseline_static_dynamic_evaluation_metadata.json"
    )

    save_json(
        metadata,
        metadata_path
    )

    print(
        f"💾 评估元数据：{metadata_path}"
    )

    print("\n✅ Task3三模型评估完成。")
    print(
        "模型和Checkpoint没有重新训练，"
        "本次只统一了最终评估尺度和统计方式。"
    )


# ============================================================
# 16. 程序入口
# ============================================================
if __name__ == "__main__":
    try:
        run_comparison()

    except Exception:
        import traceback

        print(
            "\n❌ 三模型评估失败："
        )

        traceback.print_exc()

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()