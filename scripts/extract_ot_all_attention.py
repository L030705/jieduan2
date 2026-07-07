# scripts/extract_ot_all_attention.py
# Stage 2C：仅提取新版OT_all全变量模型的Attention
#
# 注意：
# 1. 本脚本不训练模型；
# 2. 加载stage2a_ot_all训练完成的OT_all_best.pth；
# 3. 使用models/itransformer_attention.py返回逐头Attention；
# 4. 行表示Query变量，列表示Key变量。

from __future__ import annotations

import copy
import importlib
import json
import os
import shutil
import sys
import traceback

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
from datasets.dataset_stage2 import Dataset_ETT_hour_Stage2


# ============================================================
# 1. 基础配置
# ============================================================
EXPERIMENT_NAME = "OT_all"
TARGET = "OT"

OT_ALL_EXPERIMENT_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_ot_all",
    "OT_all"
)

CHECKPOINT_PATH = os.path.join(
    OT_ALL_EXPERIMENT_DIR,
    "OT_all_best.pth"
)

TRAIN_CONFIG_PATH = os.path.join(
    OT_ALL_EXPERIMENT_DIR,
    "config.json"
)

TRAIN_METRICS_PATH = os.path.join(
    OT_ALL_EXPERIMENT_DIR,
    "metrics.json"
)

ATTENTION_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "attention_maps"
)

DETAIL_ROOT = os.path.join(
    ATTENTION_DIR,
    "stage2_attention"
)

DETAIL_DIR = os.path.join(
    DETAIL_ROOT,
    EXPERIMENT_NAME
)

SUMMARY_PATH = os.path.join(
    ATTENTION_DIR,
    "OT_all_attention_extraction_summary.csv"
)

# 指标验证允许的最大浮点误差
METRIC_TOLERANCE = 1e-5


# ============================================================
# 2. JSON和文件工具
# ============================================================
def to_json_compatible(value):
    """
    递归转换为JSON可保存类型。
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


def save_json(data, file_path):
    """
    保存字典、列表等JSON数据。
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


def load_json(file_path):
    """
    读取JSON文件。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"找不到JSON文件：{file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def resolve_project_path(path):
    """
    将相对路径转换成项目根目录下的绝对路径。
    """
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            path
        )
    )


def clean_old_ot_all_attention():
    """
    只清理旧OT_all Attention文件。

    不删除单变量、双变量和Dynamic Gate结果。
    """
    os.makedirs(
        ATTENTION_DIR,
        exist_ok=True
    )

    os.makedirs(
        DETAIL_ROOT,
        exist_ok=True
    )

    old_suffixes = [
        "_raw.npy",
        "_mean.npy",
        "_head_mean.npy",
        "_sample_mean.npy",
        "_layer_mean.npy",
        "_all_layers_raw.npy",
        "_ot_query_sample.npy",
        "_sample_indices.npy",
        "_absolute_forecast_indices.npy",
        "_feature_order.json",
        "_ot_query_mean.csv",
        "_metadata.json"
    ]

    for suffix in old_suffixes:
        old_file = os.path.join(
            ATTENTION_DIR,
            f"{EXPERIMENT_NAME}{suffix}"
        )

        if os.path.isfile(old_file):
            os.remove(old_file)

    if os.path.exists(DETAIL_DIR):
        expected_detail_dir = os.path.abspath(
            os.path.join(
                PROJECT_ROOT,
                "analysis_results",
                "attention_maps",
                "stage2_attention",
                "OT_all"
            )
        )

        actual_detail_dir = os.path.abspath(
            DETAIL_DIR
        )

        if actual_detail_dir != expected_detail_dir:
            raise RuntimeError(
                "拒绝删除非预期目录：\n"
                f"实际目录：{actual_detail_dir}\n"
                f"允许目录：{expected_detail_dir}"
            )

        shutil.rmtree(
            actual_detail_dir
        )

    os.makedirs(
        DETAIL_DIR,
        exist_ok=True
    )


# ============================================================
# 3. Checkpoint加载
# ============================================================
def load_checkpoint(
    model,
    checkpoint_path,
    device
):
    """
    严格加载基础iTransformer训练得到的权重。
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到OT_all Checkpoint：{checkpoint_path}"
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

    incompatible_keys = model.load_state_dict(
        state_dict,
        strict=True
    )

    if (
        len(incompatible_keys.missing_keys) > 0
        or len(incompatible_keys.unexpected_keys) > 0
    ):
        raise RuntimeError(
            "Checkpoint与Attention模型不完全兼容：\n"
            f"Missing keys：{incompatible_keys.missing_keys}\n"
            f"Unexpected keys：{incompatible_keys.unexpected_keys}"
        )


# ============================================================
# 4. 从训练记录恢复模型配置
# ============================================================
def build_attention_config(
    saved_training_config,
    device
):
    """
    以基础iTransformer配置为模板，
    再用OT_all训练记录覆盖关键参数。
    """
    config = copy.deepcopy(
        get_exp_config("itransformer")
    )

    integer_parameters = [
        "seq_len",
        "label_len",
        "pred_len",
        "batch_size",
        "d_model",
        "n_heads",
        "e_layers"
    ]

    float_parameters = [
        "dropout"
    ]

    for parameter_name in integer_parameters:
        if parameter_name in saved_training_config:
            setattr(
                config,
                parameter_name,
                int(
                    saved_training_config[
                        parameter_name
                    ]
                )
            )

    for parameter_name in float_parameters:
        if parameter_name in saved_training_config:
            setattr(
                config,
                parameter_name,
                float(
                    saved_training_config[
                        parameter_name
                    ]
                )
            )

    input_dim = int(
        saved_training_config[
            "input_dim"
        ]
    )

    config.enc_in = input_dim
    config.dec_in = input_dim
    config.c_out = input_dim
    config.device = device

    return config


# ============================================================
# 5. 构建测试集
# ============================================================
def build_test_loader(
    config,
    saved_training_config
):
    """
    使用与OT_all训练时相同的数据集配置。
    """
    requested_features = list(
        saved_training_config[
            "requested_feature_set"
        ]
    )

    data_root = resolve_project_path(
        config.root_path
    )

    test_set = Dataset_ETT_hour_Stage2(
        root_path=data_root,
        flag="test",
        size=[
            config.seq_len,
            config.label_len,
            config.pred_len
        ],
        data_path=config.data_path,
        target=TARGET,
        scale=True,
        use_cols=requested_features
    )

    saved_actual_order = list(
        saved_training_config[
            "actual_input_order"
        ]
    )

    current_actual_order = list(
        test_set.feature_names
    )

    if current_actual_order != saved_actual_order:
        raise RuntimeError(
            "当前测试集变量顺序与训练记录不一致：\n"
            f"训练顺序：{saved_actual_order}\n"
            f"当前顺序：{current_actual_order}"
        )

    saved_target_idx = int(
        saved_training_config[
            "target_idx"
        ]
    )

    current_target_idx = int(
        test_set.target_idx
    )

    if current_target_idx != saved_target_idx:
        raise RuntimeError(
            "当前target_idx与训练记录不一致：\n"
            f"训练target_idx：{saved_target_idx}\n"
            f"当前target_idx：{current_target_idx}"
        )

    if current_actual_order[
        current_target_idx
    ] != TARGET:
        raise RuntimeError(
            "target_idx没有指向OT：\n"
            f"变量顺序：{current_actual_order}\n"
            f"target_idx：{current_target_idx}"
        )

    if len(current_actual_order) != int(
        config.enc_in
    ):
        raise RuntimeError(
            "测试集变量数与模型enc_in不一致：\n"
            f"变量数：{len(current_actual_order)}\n"
            f"enc_in：{config.enc_in}"
        )

    num_workers = int(
        getattr(
            config,
            "num_workers",
            0
        )
    )

    test_loader = DataLoader(
        test_set,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0
    )

    return (
        test_set,
        test_loader,
        requested_features,
        current_actual_order,
        current_target_idx
    )


# ============================================================
# 6. 指标计算与验证
# ============================================================
def calculate_original_scale_metrics(
    predictions_normalized,
    targets_normalized,
    test_set
):
    """
    在OT原始物理尺度计算MAE、MSE和RMSE。
    """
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

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "predictions_original": (
            predictions_original
        ),
        "targets_original": (
            targets_original
        )
    }


def verify_metrics(
    extracted_metrics,
    saved_metrics
):
    """
    验证Attention模型预测与训练模型记录完全对齐。
    """
    metric_names = [
        "mae",
        "mse",
        "rmse"
    ]

    differences = {}

    for metric_name in metric_names:
        if metric_name not in saved_metrics:
            raise KeyError(
                f"训练metrics.json缺少字段：{metric_name}"
            )

        differences[metric_name] = abs(
            float(
                extracted_metrics[
                    metric_name
                ]
            )
            -
            float(
                saved_metrics[
                    metric_name
                ]
            )
        )

    maximum_difference = max(
        differences.values()
    )

    verified = bool(
        maximum_difference
        <= METRIC_TOLERANCE
    )

    return {
        "verified": verified,
        "tolerance": float(
            METRIC_TOLERANCE
        ),
        "differences": differences,
        "maximum_absolute_difference": float(
            maximum_difference
        )
    }


# ============================================================
# 7. Attention提取主流程
# ============================================================
def extract_ot_all_attention():
    print(
        "🚁 正在提取新版OT_all全变量Attention……"
    )

    print(
        "注意：本脚本只加载已有Checkpoint，"
        "不会重新训练模型。"
    )

    # --------------------------------------------------------
    # 7.1 检查输入文件
    # --------------------------------------------------------
    required_files = [
        CHECKPOINT_PATH,
        TRAIN_CONFIG_PATH,
        TRAIN_METRICS_PATH
    ]

    missing_files = [
        path
        for path in required_files
        if not os.path.exists(path)
    ]

    if missing_files:
        raise FileNotFoundError(
            "缺少OT_all训练结果文件：\n"
            + "\n".join(missing_files)
        )

    clean_old_ot_all_attention()

    saved_training_config = load_json(
        TRAIN_CONFIG_PATH
    )

    saved_training_metrics = load_json(
        TRAIN_METRICS_PATH
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"运行设备：{device}")
    print(f"Checkpoint：{CHECKPOINT_PATH}")

    # --------------------------------------------------------
    # 7.2 恢复配置与测试数据
    # --------------------------------------------------------
    config = build_attention_config(
        saved_training_config=(
            saved_training_config
        ),
        device=device
    )

    (
        test_set,
        test_loader,
        requested_features,
        actual_input_order,
        target_idx
    ) = build_test_loader(
        config=config,
        saved_training_config=(
            saved_training_config
        )
    )

    print(f"请求变量集合：{requested_features}")
    print(f"真实输入顺序：{actual_input_order}")
    print(f"OT真实索引：{target_idx}")
    print(f"测试样本数：{len(test_set)}")
    print(f"Attention层数：{config.e_layers}")
    print(f"Attention头数：{config.n_heads}")

    # --------------------------------------------------------
    # 7.3 构建Attention模型
    # --------------------------------------------------------
    model_module = importlib.import_module(
        "models.itransformer_attention"
    )

    model_class = getattr(
        model_module,
        "Model"
    )

    model = model_class(
        config
    ).to(device)

    load_checkpoint(
        model=model,
        checkpoint_path=CHECKPOINT_PATH,
        device=device
    )

    model.eval()

    print(
        "✅ OT_all_best.pth已严格加载到"
        "itransformer_attention模型。"
    )

    # --------------------------------------------------------
    # 7.4 测试集推理并提取Attention
    # --------------------------------------------------------
    attention_batches = []
    prediction_batches = []
    target_batches = []
    sample_index_batches = []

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

            outputs, attention_list = model(
                batch_x,
                return_attn=True
            )

            if len(attention_list) != int(
                config.e_layers
            ):
                raise RuntimeError(
                    "返回的Attention层数与e_layers不一致：\n"
                    f"实际层数：{len(attention_list)}\n"
                    f"配置层数：{config.e_layers}"
                )

            # 每层：[B, Heads, Variables, Variables]
            # 堆叠后：[B, Layers, Heads, Variables, Variables]
            batch_attention = torch.stack(
                attention_list,
                dim=1
            )

            if batch_attention.ndim != 5:
                raise RuntimeError(
                    "Attention必须为五维："
                    "[B, Layers, Heads, C, C]，"
                    f"实际形状：{tuple(batch_attention.shape)}"
                )

            if (
                batch_attention.shape[-2]
                != config.enc_in
                or batch_attention.shape[-1]
                != config.enc_in
            ):
                raise RuntimeError(
                    "Attention变量维度与enc_in不一致：\n"
                    f"Attention形状：{tuple(batch_attention.shape)}\n"
                    f"enc_in：{config.enc_in}"
                )

            target_prediction = outputs[
                :,
                -config.pred_len:,
                target_idx:target_idx + 1
            ]

            if target_prediction.shape != batch_y.shape:
                raise RuntimeError(
                    "Attention模型预测与标签形状不一致：\n"
                    f"Prediction：{tuple(target_prediction.shape)}\n"
                    f"Target：{tuple(batch_y.shape)}"
                )

            attention_batches.append(
                batch_attention
                .detach()
                .cpu()
                .numpy()
            )

            prediction_batches.append(
                target_prediction
                .detach()
                .cpu()
                .numpy()
            )

            target_batches.append(
                batch_y
                .detach()
                .cpu()
                .numpy()
            )

            sample_index_batches.append(
                batch_indices
                .detach()
                .cpu()
                .numpy()
            )

    if len(attention_batches) == 0:
        raise RuntimeError(
            "没有从测试集中提取到Attention。"
        )

    attention_all_layers = np.concatenate(
        attention_batches,
        axis=0
    ).astype(np.float32)

    predictions_normalized = np.concatenate(
        prediction_batches,
        axis=0
    )

    targets_normalized = np.concatenate(
        target_batches,
        axis=0
    )

    sample_indices = np.concatenate(
        sample_index_batches,
        axis=0
    ).astype(np.int64)

    expected_sample_indices = np.arange(
        len(test_set),
        dtype=np.int64
    )

    if not np.array_equal(
        sample_indices,
        expected_sample_indices
    ):
        raise RuntimeError(
            "测试样本索引顺序异常，"
            "请确认DataLoader使用shuffle=False。"
        )

    if not np.all(
        np.isfinite(attention_all_layers)
    ):
        raise RuntimeError(
            "Attention矩阵中包含NaN或Inf。"
        )

    # --------------------------------------------------------
    # 7.5 Attention聚合
    # --------------------------------------------------------
    # 全部层：
    # [N, Layers, Heads, 7, 7]

    # 最后一层，保留全部Head：
    # [N, Heads, 7, 7]
    last_layer_raw = (
        attention_all_layers[
            :,
            -1,
            :,
            :,
            :
        ]
    )

    # 最后一层，对Head平均：
    # [N, 7, 7]
    last_layer_sample_mean = np.mean(
        last_layer_raw,
        axis=1
    )

    # 最后一层，对样本平均，保留Head：
    # [Heads, 7, 7]
    last_layer_head_mean = np.mean(
        last_layer_raw,
        axis=0
    )

    # 最后一层，对样本和Head平均：
    # [7, 7]
    last_layer_global_mean = np.mean(
        last_layer_raw,
        axis=(0, 1)
    )

    # 每层分别对样本和Head平均：
    # [Layers, 7, 7]
    layer_global_mean = np.mean(
        attention_all_layers,
        axis=(0, 2)
    )

    # OT作为Query，对所有Key的样本级平均Attention：
    # [N, 7]
    ot_query_sample_mean = (
        last_layer_sample_mean[
            :,
            target_idx,
            :
        ]
    )

    # OT作为Query的全局Attention分配：
    # [7]
    ot_query_global_mean = (
        last_layer_global_mean[
            target_idx,
            :
        ]
    )

    # 所有Query对OT这个Key的平均Attention：
    # [7]
    ot_key_received_global_mean = (
        last_layer_global_mean[
            :,
            target_idx
        ]
    )

    # --------------------------------------------------------
    # 7.6 Attention行和检查
    # --------------------------------------------------------
    row_sums = np.sum(
        last_layer_raw,
        axis=-1
    )

    maximum_row_sum_error = float(
        np.max(
            np.abs(
                row_sums - 1.0
            )
        )
    )

    if maximum_row_sum_error > 1e-4:
        raise RuntimeError(
            "Attention行和明显不等于1：\n"
            f"最大误差：{maximum_row_sum_error}"
        )

    # --------------------------------------------------------
    # 7.7 指标验证
    # --------------------------------------------------------
    extracted_metrics = (
        calculate_original_scale_metrics(
            predictions_normalized=(
                predictions_normalized
            ),
            targets_normalized=(
                targets_normalized
            ),
            test_set=test_set
        )
    )

    metric_verification = verify_metrics(
        extracted_metrics=extracted_metrics,
        saved_metrics=saved_training_metrics
    )

    if not metric_verification[
        "verified"
    ]:
        raise RuntimeError(
            "Attention模型预测指标与OT_all训练结果不一致：\n"
            f"{metric_verification}"
        )

    print("\n✅ Checkpoint预测指标验证通过")

    print(
        f"MAE  ：{extracted_metrics['mae']:.6f}"
    )

    print(
        f"MSE  ：{extracted_metrics['mse']:.6f}"
    )

    print(
        f"RMSE ：{extracted_metrics['rmse']:.6f}"
    )

    print(
        "最大指标差异："
        f"{metric_verification['maximum_absolute_difference']:.3e}"
    )

    # --------------------------------------------------------
    # 7.8 绝对预测起点索引
    # --------------------------------------------------------
    absolute_forecast_indices = (
        test_set
        .get_all_absolute_forecast_start_indices()
    )

    if (
        len(absolute_forecast_indices)
        != len(test_set)
    ):
        raise RuntimeError(
            "绝对预测起点索引数量与测试样本数不一致。"
        )

    # ========================================================
    # 8. 保存顶层兼容文件
    # ========================================================
    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_raw.npy"
        ),
        last_layer_raw
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_mean.npy"
        ),
        last_layer_global_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_head_mean.npy"
        ),
        last_layer_head_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_sample_mean.npy"
        ),
        last_layer_sample_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_layer_mean.npy"
        ),
        layer_global_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_all_layers_raw.npy"
        ),
        attention_all_layers
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_ot_query_sample.npy"
        ),
        ot_query_sample_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_sample_indices.npy"
        ),
        sample_indices
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            "OT_all_absolute_forecast_indices.npy"
        ),
        absolute_forecast_indices
    )

    feature_order_path = os.path.join(
        ATTENTION_DIR,
        "OT_all_feature_order.json"
    )

    save_json(
        actual_input_order,
        feature_order_path
    )

    # ========================================================
    # 9. 保存OT Query统计表
    # ========================================================
    uniform_baseline = (
        1.0 / len(actual_input_order)
    )

    ot_query_summary = pd.DataFrame({
        "Key Variable": (
            actual_input_order
        ),

        "Attention from OT Query": (
            ot_query_global_mean
        ),

        "Uniform Baseline (1/7)": (
            uniform_baseline
        ),

        "Difference from Uniform": (
            ot_query_global_mean
            - uniform_baseline
        ),

        "Attention Received by OT Key": (
            ot_key_received_global_mean
        )
    })

    ot_query_summary["Rank"] = (
        ot_query_summary[
            "Attention from OT Query"
        ]
        .rank(
            method="min",
            ascending=False
        )
        .astype(int)
    )

    ot_query_summary = (
        ot_query_summary
        .sort_values(
            by="Attention from OT Query",
            ascending=False
        )
        .reset_index(drop=True)
    )

    ot_query_csv_path = os.path.join(
        ATTENTION_DIR,
        "OT_all_ot_query_mean.csv"
    )

    ot_query_summary.to_csv(
        ot_query_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 10. 保存详细分实验目录
    # ========================================================
    np.save(
        os.path.join(
            DETAIL_DIR,
            "attention_all_layers.npy"
        ),
        attention_all_layers
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "attention_last_layer_raw_heads.npy"
        ),
        last_layer_raw
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "attention_last_layer_sample_mean.npy"
        ),
        last_layer_sample_mean
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "attention_last_layer_global_mean.npy"
        ),
        last_layer_global_mean
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "ot_query_sample_attention.npy"
        ),
        ot_query_sample_mean
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "sample_indices.npy"
        ),
        sample_indices
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "absolute_forecast_indices.npy"
        ),
        absolute_forecast_indices
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "predictions_normalized.npy"
        ),
        predictions_normalized
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "targets_normalized.npy"
        ),
        targets_normalized
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "predictions_original.npy"
        ),
        extracted_metrics[
            "predictions_original"
        ]
    )

    np.save(
        os.path.join(
            DETAIL_DIR,
            "targets_original.npy"
        ),
        extracted_metrics[
            "targets_original"
        ]
    )

    save_json(
        actual_input_order,
        os.path.join(
            DETAIL_DIR,
            "feature_order.json"
        )
    )

    ot_query_summary.to_csv(
        os.path.join(
            DETAIL_DIR,
            "ot_query_summary.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 11. 保存元数据
    # ========================================================
    metadata = {
        "experiment_name": (
            EXPERIMENT_NAME
        ),

        "checkpoint_path": os.path.relpath(
            CHECKPOINT_PATH,
            PROJECT_ROOT
        ),

        "training_config_path": os.path.relpath(
            TRAIN_CONFIG_PATH,
            PROJECT_ROOT
        ),

        "training_metrics_path": os.path.relpath(
            TRAIN_METRICS_PATH,
            PROJECT_ROOT
        ),

        "requested_features": (
            requested_features
        ),

        "actual_input_order": (
            actual_input_order
        ),

        "target": TARGET,
        "target_idx": target_idx,

        "test_samples": int(
            len(test_set)
        ),

        "seq_len": int(
            config.seq_len
        ),

        "pred_len": int(
            config.pred_len
        ),

        "n_layers": int(
            attention_all_layers.shape[1]
        ),

        "n_heads": int(
            attention_all_layers.shape[2]
        ),

        "n_variables": int(
            attention_all_layers.shape[3]
        ),

        "all_layers_shape": list(
            attention_all_layers.shape
        ),

        "last_layer_raw_shape": list(
            last_layer_raw.shape
        ),

        "last_layer_sample_mean_shape": list(
            last_layer_sample_mean.shape
        ),

        "last_layer_global_mean_shape": list(
            last_layer_global_mean.shape
        ),

        "matrix_semantics": {
            "row": "Query variable",
            "column": "Key variable",
            "value": (
                "Attention assigned by the "
                "Query variable to the Key variable"
            )
        },

        "aggregation_definitions": {
            "OT_all_raw.npy": (
                "Last-layer attention with shape "
                "[Samples, Heads, Variables, Variables]"
            ),

            "OT_all_mean.npy": (
                "Last-layer attention averaged over "
                "Samples and Heads, shape [7, 7]"
            ),

            "OT_all_sample_mean.npy": (
                "Last-layer attention averaged over Heads, "
                "shape [Samples, 7, 7]"
            ),

            "OT_all_head_mean.npy": (
                "Last-layer attention averaged over Samples, "
                "shape [Heads, 7, 7]"
            ),

            "OT_all_layer_mean.npy": (
                "Each layer averaged over Samples and Heads, "
                "shape [Layers, 7, 7]"
            )
        },

        "uniform_attention_baseline": float(
            uniform_baseline
        ),

        "attention_row_sum_max_error": (
            maximum_row_sum_error
        ),

        "extracted_metrics": {
            "mae": extracted_metrics["mae"],
            "mse": extracted_metrics["mse"],
            "rmse": extracted_metrics["rmse"]
        },

        "saved_training_metrics": {
            "mae": saved_training_metrics["mae"],
            "mse": saved_training_metrics["mse"],
            "rmse": saved_training_metrics["rmse"]
        },

        "metric_verification": (
            metric_verification
        ),

        "interpretation_warning": (
            "Attention weight represents internal "
            "information routing. It is not a direct "
            "causal contribution or variable-importance score."
        )
    }

    metadata_path = os.path.join(
        ATTENTION_DIR,
        "OT_all_metadata.json"
    )

    save_json(
        metadata,
        metadata_path
    )

    save_json(
        metadata,
        os.path.join(
            DETAIL_DIR,
            "metadata.json"
        )
    )

    # ========================================================
    # 12. 保存提取汇总
    # ========================================================
    summary_df = pd.DataFrame([
        {
            "experiment_name": (
                EXPERIMENT_NAME
            ),

            "actual_input_order": "+".join(
                actual_input_order
            ),

            "target_idx": target_idx,

            "test_samples": len(test_set),

            "n_layers": (
                attention_all_layers.shape[1]
            ),

            "n_heads": (
                attention_all_layers.shape[2]
            ),

            "n_variables": (
                attention_all_layers.shape[3]
            ),

            "mae": extracted_metrics["mae"],
            "mse": extracted_metrics["mse"],
            "rmse": extracted_metrics["rmse"],

            "metric_verified": (
                metric_verification[
                    "verified"
                ]
            ),

            "attention_row_sum_max_error": (
                maximum_row_sum_error
            ),

            "status": "success"
        }
    ])

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 13. 终端汇总
    # ========================================================
    print("\n" + "=" * 105)
    print("OT_all Attention提取完成")
    print("=" * 105)

    print(
        "全部层Attention形状："
        f"{attention_all_layers.shape}"
    )

    print(
        "最后一层逐头形状："
        f"{last_layer_raw.shape}"
    )

    print(
        "样本级Head平均形状："
        f"{last_layer_sample_mean.shape}"
    )

    print(
        "最终7×7均值矩阵形状："
        f"{last_layer_global_mean.shape}"
    )

    print(
        "最大Attention行和误差："
        f"{maximum_row_sum_error:.3e}"
    )

    print("\nOT Query Attention排序：")

    print(
        ot_query_summary[
            [
                "Rank",
                "Key Variable",
                "Attention from OT Query",
                "Difference from Uniform"
            ]
        ].to_string(
            index=False,
            formatters={
                "Attention from OT Query": (
                    "{:.4f}".format
                ),

                "Difference from Uniform": (
                    "{:+.4f}".format
                )
            }
        )
    )

    print("\n结果文件：")

    print(
        "  7×7均值矩阵："
        f"{os.path.join(ATTENTION_DIR, 'OT_all_mean.npy')}"
    )

    print(
        "  真实变量顺序："
        f"{feature_order_path}"
    )

    print(
        "  OT Query汇总："
        f"{ot_query_csv_path}"
    )

    print(
        "  元数据："
        f"{metadata_path}"
    )

    print(
        "  提取汇总："
        f"{SUMMARY_PATH}"
    )

    print(
        "\n下一步运行plot_OT_all_heatmap.py"
        "绘制7×7热力图。"
    )


# ============================================================
# 14. 程序入口
# ============================================================
if __name__ == "__main__":
    try:
        extract_ot_all_attention()

    except Exception:
        print(
            "\n❌ OT_all Attention提取失败："
        )

        traceback.print_exc()

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()