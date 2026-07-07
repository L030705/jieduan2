# scripts/extract_attention.py
# Stage 2C：从已训练的iTransformer Checkpoint中正确提取逐头Attention

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch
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


# ============================================================
# 1. 路径配置
# ============================================================
TARGET = "OT"

COMPREHENSIVE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_comprehensive"
)

SUMMARY_PATH = os.path.join(
    COMPREHENSIVE_DIR,
    "comprehensive_summary_linear.csv"
)

ATTENTION_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "attention_maps"
)

DETAIL_DIR = os.path.join(
    ATTENTION_DIR,
    "stage2_attention"
)

MANIFEST_PATH = os.path.join(
    DETAIL_DIR,
    "attention_extraction_manifest.csv"
)


# ============================================================
# 2. 运行选项
# ============================================================
# True：提取全部22个成功实验
# False：只提取下面CORE_EXPERIMENTS中的核心实验
EXTRACT_ALL_SUCCESSFUL_EXPERIMENTS = True

CORE_EXPERIMENTS = [
    "OT_only",
    "OT_HUFL",
    "OT_HULL",
    "OT_MUFL",
    "OT_MULL",
    "OT_LUFL",
    "OT_LULL",

    # 交互放大代表
    "OT_LUFL_LULL",
    "OT_HUFL_MULL",

    # 交互缓解代表
    "OT_HUFL_MUFL",
    "OT_HULL_MULL",
    "OT_MULL_LULL"
]


# ============================================================
# 3. 通用工具
# ============================================================
def resolve_project_path(path):
    """
    将配置中的相对路径转换为相对于项目根目录的绝对路径。
    """
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(PROJECT_ROOT, path)
    )


def save_json(data, file_path):
    """
    保存UTF-8 JSON文件。
    """
    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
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


def load_checkpoint(
    model,
    checkpoint_path,
    device
):
    """
    严格加载Checkpoint。

    Attention版本与基础iTransformer参数结构完全一致，
    因此必须strict=True。
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到Checkpoint：{checkpoint_path}"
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


def remove_file_if_exists(file_path):
    """
    删除指定旧文件。
    """
    if os.path.isfile(file_path):
        os.remove(file_path)


def clean_legacy_attention_files(experiment_names):
    """
    定向删除旧Stage 2 Attention结果。

    不会删除Dynamic Gate文件，例如：
    gate_weight_dynamic_full.npy
    gate_feature_order.json
    """
    os.makedirs(
        ATTENTION_DIR,
        exist_ok=True
    )

    suffixes = [
        "_raw.npy",
        "_mean.npy",
        "_head_mean.npy",
        "_sample_mean.npy",
        "_all_layers_raw.npy",
        "_layer_mean.npy",
        "_feature_order.json",
        "_metadata.json",
        "_ot_query_mean.csv",
        "_ot_query_sample.npy",
        "_sample_indices.npy",
        "_absolute_forecast_indices.npy"
    ]

    for experiment_name in experiment_names:
        for suffix in suffixes:
            remove_file_if_exists(
                os.path.join(
                    ATTENTION_DIR,
                    f"{experiment_name}{suffix}"
                )
            )

    # 旧OT_all使用的是旧Stage 1权重。
    # 在新版OT_all尚未训练前，删除其遗留Attention结果。
    for suffix in suffixes:
        remove_file_if_exists(
            os.path.join(
                ATTENTION_DIR,
                f"OT_all{suffix}"
            )
        )


# ============================================================
# 4. 加载实验清单
# ============================================================
def load_experiment_table():
    """
    从刚刚重跑的综合实验中读取成功实验。

    不再手工维护变量列表，真实配置以每个实验目录中的
    config.json为准。
    """
    if not os.path.exists(SUMMARY_PATH):
        raise FileNotFoundError(
            f"找不到综合实验结果：{SUMMARY_PATH}\n"
            "请先运行stage2a_comprehensive_runner.py。"
        )

    summary_df = pd.read_csv(
        SUMMARY_PATH
    )

    required_columns = [
        "experiment_name",
        "status"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in summary_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"综合实验汇总缺少字段：{missing_columns}"
        )

    success_df = summary_df[
        summary_df["status"] == "success"
    ].copy()

    if len(success_df) == 0:
        raise RuntimeError(
            "综合实验汇总中没有成功实验。"
        )

    if not EXTRACT_ALL_SUCCESSFUL_EXPERIMENTS:
        success_df = success_df[
            success_df["experiment_name"].isin(
                CORE_EXPERIMENTS
            )
        ].copy()

    if len(success_df) == 0:
        raise RuntimeError(
            "没有找到需要提取Attention的成功实验。"
        )

    return success_df.reset_index(
        drop=True
    )


def load_experiment_configuration(
    experiment_name
):
    """
    从实验目录读取训练时保存的真实配置。
    """
    experiment_dir = os.path.join(
        COMPREHENSIVE_DIR,
        experiment_name
    )

    config_path = os.path.join(
        experiment_dir,
        "config.json"
    )

    config_record = load_json(
        config_path
    )

    required_keys = [
        "requested_feature_set",
        "actual_input_order",
        "target_idx",
        "input_dim"
    ]

    missing_keys = [
        key
        for key in required_keys
        if key not in config_record
    ]

    if missing_keys:
        raise ValueError(
            f"{experiment_name}的config.json缺少："
            f"{missing_keys}"
        )

    requested_features = list(
        config_record["requested_feature_set"]
    )

    actual_input_order = list(
        config_record["actual_input_order"]
    )

    target_idx = int(
        config_record["target_idx"]
    )

    input_dim = int(
        config_record["input_dim"]
    )

    if len(actual_input_order) != input_dim:
        raise ValueError(
            f"{experiment_name}的输入维度与变量顺序不一致：\n"
            f"input_dim={input_dim}\n"
            f"actual_input_order={actual_input_order}"
        )

    if TARGET not in actual_input_order:
        raise ValueError(
            f"{experiment_name}真实输入顺序中没有OT："
            f"{actual_input_order}"
        )

    if actual_input_order[target_idx] != TARGET:
        raise ValueError(
            f"{experiment_name}的target_idx没有指向OT：\n"
            f"actual_input_order={actual_input_order}\n"
            f"target_idx={target_idx}"
        )

    checkpoint_path = os.path.join(
        experiment_dir,
        f"{experiment_name}_best.pth"
    )

    metrics_path = os.path.join(
        experiment_dir,
        "metrics.json"
    )

    return {
        "experiment_dir": experiment_dir,
        "config_path": config_path,
        "checkpoint_path": checkpoint_path,
        "metrics_path": metrics_path,

        "requested_features": requested_features,
        "actual_input_order": actual_input_order,
        "target_idx": target_idx,
        "input_dim": input_dim
    }


# ============================================================
# 5. 构建测试集
# ============================================================
def build_test_loader(
    config,
    requested_features
):
    """
    使用训练时相同的Stage 2数据集构建测试集。
    """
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
        use_cols=list(requested_features)
    )

    num_workers = int(
        getattr(config, "num_workers", 0)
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

    return test_set, test_loader


# ============================================================
# 6. 指标计算
# ============================================================
def calculate_original_scale_metrics(
    predictions_normalized,
    targets_normalized,
    test_set
):
    """
    在OT原始物理尺度下计算MAE、MSE和RMSE。
    """
    predictions = (
        test_set.inverse_transform_target(
            predictions_normalized
        )
    )

    targets = (
        test_set.inverse_transform_target(
            targets_normalized
        )
    )

    errors = predictions - targets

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
        "rmse": rmse
    }


def verify_saved_metrics(
    extracted_metrics,
    metrics_path,
    tolerance=1e-5
):
    """
    验证Attention模型推理指标与训练实验保存指标一致。

    这一步可以证明：
    1. Checkpoint加载正确；
    2. Attention模型结构与基础模型兼容；
    3. 数据顺序和目标索引正确。
    """
    if not os.path.exists(metrics_path):
        return {
            "verified": False,
            "reason": "metrics.json does not exist",
            "max_absolute_difference": None
        }

    saved_metrics = load_json(
        metrics_path
    )

    differences = {}

    for metric_name in [
        "mae",
        "mse",
        "rmse"
    ]:
        if metric_name not in saved_metrics:
            continue

        differences[metric_name] = abs(
            float(extracted_metrics[metric_name])
            - float(saved_metrics[metric_name])
        )

    if len(differences) == 0:
        return {
            "verified": False,
            "reason": "No comparable metrics",
            "max_absolute_difference": None
        }

    max_difference = max(
        differences.values()
    )

    return {
        "verified": bool(
            max_difference <= tolerance
        ),
        "reason": (
            "Metrics match"
            if max_difference <= tolerance
            else "Metrics differ"
        ),
        "differences": differences,
        "max_absolute_difference": float(
            max_difference
        ),
        "tolerance": float(tolerance)
    }


# ============================================================
# 7. 单实验Attention提取
# ============================================================
def extract_single_experiment(
    experiment_name,
    device
):
    print("\n" + "=" * 90)
    print(f"正在提取Attention：{experiment_name}")
    print("=" * 90)

    experiment_info = (
        load_experiment_configuration(
            experiment_name
        )
    )

    requested_features = (
        experiment_info["requested_features"]
    )

    saved_actual_order = (
        experiment_info["actual_input_order"]
    )

    input_dim = int(
        experiment_info["input_dim"]
    )

    # --------------------------------------------------------
    # 7.1 使用基础iTransformer配置
    # --------------------------------------------------------
    # 必须与训练Checkpoint使用相同骨干配置，
    # 不使用独立的itransformer_attention配置。
    config = copy.deepcopy(
        get_exp_config("itransformer")
    )

    config.device = device
    config.enc_in = input_dim
    config.dec_in = input_dim
    config.c_out = input_dim

    # --------------------------------------------------------
    # 7.2 构建测试集
    # --------------------------------------------------------
    test_set, test_loader = build_test_loader(
        config=config,
        requested_features=requested_features
    )

    actual_input_order = list(
        test_set.feature_names
    )

    target_idx = int(
        test_set.target_idx
    )

    if actual_input_order != saved_actual_order:
        raise RuntimeError(
            f"{experiment_name}当前数据顺序与训练记录不一致：\n"
            f"训练记录：{saved_actual_order}\n"
            f"当前数据：{actual_input_order}"
        )

    if target_idx != int(
        experiment_info["target_idx"]
    ):
        raise RuntimeError(
            f"{experiment_name}当前target_idx与训练记录不一致。"
        )

    print(f"请求变量集合：{requested_features}")
    print(f"真实输入顺序：{actual_input_order}")
    print(f"OT索引：{target_idx}")
    print(f"Checkpoint：{experiment_info['checkpoint_path']}")

    # --------------------------------------------------------
    # 7.3 构建Attention模型并加载权重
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
        checkpoint_path=(
            experiment_info["checkpoint_path"]
        ),
        device=device
    )

    model.eval()

    # --------------------------------------------------------
    # 7.4 提取全部层、全部Head、全部测试样本
    # --------------------------------------------------------
    all_layer_attention = []
    all_predictions = []
    all_targets = []
    all_sample_indices = []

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
                    "Attention层数与e_layers不一致：\n"
                    f"实际层数：{len(attention_list)}\n"
                    f"e_layers：{config.e_layers}"
                )

            # 每层形状：
            # [B, Heads, C, C]
            #
            # 堆叠后：
            # [B, Layers, Heads, C, C]
            batch_all_layers = torch.stack(
                attention_list,
                dim=1
            )

            if batch_all_layers.ndim != 5:
                raise RuntimeError(
                    "全部层Attention必须是五维："
                    "[B, Layers, Heads, C, C]，"
                    f"实际形状："
                    f"{tuple(batch_all_layers.shape)}"
                )

            if (
                batch_all_layers.shape[-1]
                != input_dim
                or batch_all_layers.shape[-2]
                != input_dim
            ):
                raise RuntimeError(
                    "Attention变量维度与输入维度不一致：\n"
                    f"Attention形状："
                    f"{tuple(batch_all_layers.shape)}\n"
                    f"input_dim：{input_dim}"
                )

            all_layer_attention.append(
                batch_all_layers
                .detach()
                .cpu()
                .numpy()
            )

            target_prediction = outputs[
                :,
                -config.pred_len:,
                target_idx:target_idx + 1
            ]

            all_predictions.append(
                target_prediction
                .detach()
                .cpu()
                .numpy()
            )

            all_targets.append(
                batch_y
                .detach()
                .cpu()
                .numpy()
            )

            all_sample_indices.append(
                batch_indices
                .detach()
                .cpu()
                .numpy()
            )

    if len(all_layer_attention) == 0:
        raise RuntimeError(
            f"{experiment_name}未提取到任何Attention。"
        )

    attention_all_layers = np.concatenate(
        all_layer_attention,
        axis=0
    ).astype(np.float32)

    predictions_normalized = np.concatenate(
        all_predictions,
        axis=0
    )

    targets_normalized = np.concatenate(
        all_targets,
        axis=0
    )

    sample_indices = np.concatenate(
        all_sample_indices,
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
            f"{experiment_name}测试样本顺序异常。"
        )

    # ========================================================
    # 7.5 Attention聚合
    # ========================================================
    # attention_all_layers:
    # [N, Layers, Heads, C, C]

    # 最后一层、保留逐头：
    # [N, Heads, C, C]
    last_layer_raw = (
        attention_all_layers[
            :,
            -1,
            :,
            :,
            :
        ]
    )

    # 最后一层，对Heads平均：
    # [N, C, C]
    last_layer_sample_mean = np.mean(
        last_layer_raw,
        axis=1
    )

    # 最后一层，对Samples平均，保留Heads：
    # [Heads, C, C]
    last_layer_head_mean = np.mean(
        last_layer_raw,
        axis=0
    )

    # 最后一层，对Samples和Heads同时平均：
    # [C, C]
    last_layer_global_mean = np.mean(
        last_layer_raw,
        axis=(0, 1)
    )

    # 每一层，对Samples和Heads同时平均：
    # [Layers, C, C]
    layer_global_mean = np.mean(
        attention_all_layers,
        axis=(0, 2)
    )

    # OT作为Query时，对各Key变量的注意力：
    # [N, C]
    ot_query_sample_mean = (
        last_layer_sample_mean[
            :,
            target_idx,
            :
        ]
    )

    # OT作为Query的全局均值：
    # [C]
    ot_query_global_mean = (
        last_layer_global_mean[
            target_idx,
            :
        ]
    )

    # 所有Query对OT这个Key的平均注意力：
    # [C]
    ot_key_received_global_mean = (
        last_layer_global_mean[
            :,
            target_idx
        ]
    )

    # --------------------------------------------------------
    # 7.6 数值安全检查
    # --------------------------------------------------------
    if not np.all(
        np.isfinite(attention_all_layers)
    ):
        raise RuntimeError(
            f"{experiment_name}Attention中包含NaN或Inf。"
        )

    # 每个Query对全部Key的Attention应接近1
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
    # 7.7 验证预测指标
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

    metric_verification = verify_saved_metrics(
        extracted_metrics=extracted_metrics,
        metrics_path=(
            experiment_info["metrics_path"]
        ),
        tolerance=1e-5
    )

    if not metric_verification["verified"]:
        raise RuntimeError(
            f"{experiment_name}Attention模型预测指标"
            "与训练Checkpoint记录不一致：\n"
            f"{metric_verification}"
        )

    print(
        "✅ Checkpoint预测指标验证通过："
        f"MAE={extracted_metrics['mae']:.6f}, "
        f"MSE={extracted_metrics['mse']:.6f}, "
        f"RMSE={extracted_metrics['rmse']:.6f}"
    )

    # ========================================================
    # 7.8 保存详细结果
    # ========================================================
    experiment_attention_dir = os.path.join(
        DETAIL_DIR,
        experiment_name
    )

    os.makedirs(
        experiment_attention_dir,
        exist_ok=True
    )

    # 兼容原脚本文件名：
    # raw现在明确为[N, Heads, C, C]
    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_raw.npy"
        ),
        last_layer_raw
    )

    # mean现在明确为[C, C]
    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_mean.npy"
        ),
        last_layer_global_mean
    )

    # 额外结果
    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_head_mean.npy"
        ),
        last_layer_head_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_sample_mean.npy"
        ),
        last_layer_sample_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_layer_mean.npy"
        ),
        layer_global_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_all_layers_raw.npy"
        ),
        attention_all_layers
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_ot_query_sample.npy"
        ),
        ot_query_sample_mean
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            f"{experiment_name}_sample_indices.npy"
        ),
        sample_indices
    )

    absolute_forecast_indices = (
        test_set
        .get_all_absolute_forecast_start_indices()
    )

    np.save(
        os.path.join(
            ATTENTION_DIR,
            (
                f"{experiment_name}_"
                "absolute_forecast_indices.npy"
            )
        ),
        absolute_forecast_indices
    )

    # 同时在分实验目录保存一份完整结构化结果
    np.save(
        os.path.join(
            experiment_attention_dir,
            "attention_all_layers.npy"
        ),
        attention_all_layers
    )

    np.save(
        os.path.join(
            experiment_attention_dir,
            "attention_last_layer_raw_heads.npy"
        ),
        last_layer_raw
    )

    np.save(
        os.path.join(
            experiment_attention_dir,
            "attention_last_layer_sample_mean.npy"
        ),
        last_layer_sample_mean
    )

    np.save(
        os.path.join(
            experiment_attention_dir,
            "attention_last_layer_global_mean.npy"
        ),
        last_layer_global_mean
    )

    np.save(
        os.path.join(
            experiment_attention_dir,
            "sample_indices.npy"
        ),
        sample_indices
    )

    np.save(
        os.path.join(
            experiment_attention_dir,
            "absolute_forecast_indices.npy"
        ),
        absolute_forecast_indices
    )

    # --------------------------------------------------------
    # 7.9 保存变量顺序
    # --------------------------------------------------------
    feature_order_path = os.path.join(
        ATTENTION_DIR,
        f"{experiment_name}_feature_order.json"
    )

    save_json(
        actual_input_order,
        feature_order_path
    )

    save_json(
        actual_input_order,
        os.path.join(
            experiment_attention_dir,
            "feature_order.json"
        )
    )

    # --------------------------------------------------------
    # 7.10 保存OT Query统计表
    # --------------------------------------------------------
    ot_query_df = pd.DataFrame({
        "Key Variable": actual_input_order,
        "Mean Attention From OT Query": (
            ot_query_global_mean
        ),
        "Mean Attention Received By OT Key": (
            ot_key_received_global_mean
        )
    })

    ot_query_csv_path = os.path.join(
        ATTENTION_DIR,
        f"{experiment_name}_ot_query_mean.csv"
    )

    ot_query_df.to_csv(
        ot_query_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    ot_query_df.to_csv(
        os.path.join(
            experiment_attention_dir,
            "ot_query_summary.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 7.11 保存元数据
    # --------------------------------------------------------
    metadata = {
        "experiment_name": experiment_name,

        "requested_features": (
            requested_features
        ),

        "actual_input_order": (
            actual_input_order
        ),

        "target": TARGET,
        "target_idx": target_idx,

        "checkpoint_path": os.path.relpath(
            experiment_info[
                "checkpoint_path"
            ],
            PROJECT_ROOT
        ),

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
            input_dim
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
                "Attention assigned by Query "
                "to Key"
            )
        },

        "aggregation_definitions": {
            "raw": (
                "Last-layer attention, shape "
                "[Samples, Heads, Variables, Variables]"
            ),
            "sample_mean": (
                "Last-layer attention averaged over Heads, "
                "shape [Samples, Variables, Variables]"
            ),
            "head_mean": (
                "Last-layer attention averaged over Samples, "
                "shape [Heads, Variables, Variables]"
            ),
            "mean": (
                "Last-layer attention averaged over Samples "
                "and Heads, shape [Variables, Variables]"
            ),
            "layer_mean": (
                "Each layer averaged over Samples and Heads, "
                "shape [Layers, Variables, Variables]"
            )
        },

        "attention_row_sum_max_error": (
            maximum_row_sum_error
        ),

        "extracted_metrics": (
            extracted_metrics
        ),

        "metric_verification": (
            metric_verification
        ),

        "interpretation_warning": (
            "Attention weight is not a causal contribution "
            "or direct variable-importance score."
        )
    }

    metadata_path = os.path.join(
        ATTENTION_DIR,
        f"{experiment_name}_metadata.json"
    )

    save_json(
        metadata,
        metadata_path
    )

    save_json(
        metadata,
        os.path.join(
            experiment_attention_dir,
            "metadata.json"
        )
    )

    print(
        f"✅ Attention提取完成：{experiment_name}"
    )

    print(
        "   全部层形状："
        f"{attention_all_layers.shape}"
    )

    print(
        "   最后一层逐头形状："
        f"{last_layer_raw.shape}"
    )

    print(
        "   最终均值矩阵形状："
        f"{last_layer_global_mean.shape}"
    )

    print(
        "   OT Query均值："
        f"{dict(zip(actual_input_order, ot_query_global_mean))}"
    )

    return {
        "experiment_name": experiment_name,

        "requested_features": "+".join(
            requested_features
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

        "n_variables": input_dim,

        "mae": extracted_metrics["mae"],
        "mse": extracted_metrics["mse"],
        "rmse": extracted_metrics["rmse"],

        "metric_verified": (
            metric_verification["verified"]
        ),

        "attention_row_sum_max_error": (
            maximum_row_sum_error
        ),

        "status": "success"
    }


# ============================================================
# 8. 主程序
# ============================================================
def extract_attention():
    print(
        "🚁 正在启动Stage 2C逐头Attention提取系统……"
    )

    os.makedirs(
        ATTENTION_DIR,
        exist_ok=True
    )

    os.makedirs(
        DETAIL_DIR,
        exist_ok=True
    )

    try:
        experiment_df = load_experiment_table()
    except (
        FileNotFoundError,
        ValueError,
        RuntimeError
    ) as error:
        print(f"❌ {error}")
        return

    experiment_names = (
        experiment_df[
            "experiment_name"
        ]
        .astype(str)
        .tolist()
    )

    print(
        f"待提取实验数量：{len(experiment_names)}"
    )

    print(
        f"实验列表：{experiment_names}"
    )

    clean_legacy_attention_files(
        experiment_names
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"运行设备：{device}")

    manifest_rows = []

    for experiment_name in experiment_names:
        try:
            result = extract_single_experiment(
                experiment_name=experiment_name,
                device=device
            )

            manifest_rows.append(
                result
            )

        except Exception:
            print(
                f"❌ Attention提取失败："
                f"{experiment_name}"
            )

            traceback.print_exc()

            manifest_rows.append({
                "experiment_name": (
                    experiment_name
                ),
                "requested_features": "",
                "actual_input_order": "",
                "target_idx": np.nan,
                "test_samples": np.nan,
                "n_layers": np.nan,
                "n_heads": np.nan,
                "n_variables": np.nan,
                "mae": np.nan,
                "mse": np.nan,
                "rmse": np.nan,
                "metric_verified": False,
                "attention_row_sum_max_error": (
                    np.nan
                ),
                "status": "failed"
            })

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    manifest_df = pd.DataFrame(
        manifest_rows
    )

    manifest_df.to_csv(
        MANIFEST_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    failed_count = int(
        (
            manifest_df["status"]
            != "success"
        ).sum()
    )

    print("\n" + "=" * 110)
    print("Stage 2C Attention提取汇总")
    print("=" * 110)

    print(
        manifest_df.to_string(
            index=False
        )
    )

    print(f"\n总实验数：{len(manifest_df)}")
    print(
        f"成功："
        f"{len(manifest_df) - failed_count}"
    )
    print(f"失败：{failed_count}")

    print(
        f"\n提取清单：{MANIFEST_PATH}"
    )

    print(
        f"Attention主目录：{ATTENTION_DIR}"
    )

    print(
        f"详细分实验目录：{DETAIL_DIR}"
    )

    if failed_count > 0:
        print(
            "\n⚠️ 有实验提取失败，"
            "不要在失败问题修复前进行最终Attention比较。"
        )
    else:
        print(
            "\n✅ 全部Checkpoint指标验证通过，"
            "Attention结果已与训练模型严格对齐。"
        )

    print(
        "\n矩阵定义：行=Query变量，列=Key变量。"
    )

    print(
        "分析OT如何吸收协变量信息时，应读取OT所在行，"
        "即mean_matrix[target_idx, :]。"
    )


if __name__ == "__main__":
    extract_attention()