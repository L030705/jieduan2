# scripts/eval_regime_analysis.py

import os
import sys
import json

import numpy as np
import pandas as pd


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from configs.basic_config import get_exp_config
from datasets.etth1_dataset import Dataset_ETT_hour


# ============================================================
# 1. 路径工具
# ============================================================
def resolve_project_path(path):
    """
    将配置中的相对路径转换成相对于项目根目录的绝对路径。
    """
    if os.path.isabs(path):
        return path

    return os.path.abspath(
        os.path.join(PROJECT_ROOT, path)
    )


def safe_regime_name(regime_name):
    """
    将工况名称转换为安全文件名。
    """
    return (
        regime_name
        .replace(" ", "_")
        .replace("/", "_")
    )


# ============================================================
# 2. 读取Gate真实变量顺序
# ============================================================
def load_gate_feature_order(order_path):
    """
    从eval_comparison2.py生成的JSON文件中读取Gate真实列顺序。
    """
    if not os.path.exists(order_path):
        raise FileNotFoundError(
            f"找不到Gate变量顺序文件：{order_path}\n"
            "请先运行新版 eval_comparison2.py。"
        )

    with open(order_path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if not isinstance(labels, list) or len(labels) == 0:
        raise ValueError(
            f"Gate变量顺序文件内容异常：{labels}"
        )

    if len(set(labels)) != len(labels):
        raise ValueError(
            f"Gate变量名称存在重复：{labels}"
        )

    if "OT" not in labels:
        raise ValueError(
            f"Gate变量顺序中找不到目标变量OT：{labels}"
        )

    return labels


# ============================================================
# 3. 主流程
# ============================================================
def run_regime_analysis():
    print(
        "📡 正在启动Stage 4工况级Dynamic Gate核算系统……"
    )

    # ========================================================
    # 3.1 构建输出目录
    # ========================================================
    dirs = {
        "tables": os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "tables"
        ),
        "regime": os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "regime"
        ),
        "statistics": os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "statistics"
        ),
        "figures": os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "figures"
        )
    }

    for directory in dirs.values():
        os.makedirs(directory, exist_ok=True)

    gate_dir = os.path.join(
        PROJECT_ROOT,
        "analysis_results",
        "attention_maps"
    )

    gate_path = os.path.join(
        gate_dir,
        "gate_weight_dynamic_full.npy"
    )

    feature_order_path = os.path.join(
        gate_dir,
        "gate_feature_order.json"
    )

    # ========================================================
    # 3.2 加载Dynamic Gate矩阵和真实标签
    # ========================================================
    if not os.path.exists(gate_path):
        print(
            f"❌ 找不到全量Dynamic Gate矩阵：{gate_path}"
        )
        return

    try:
        labels = load_gate_feature_order(
            feature_order_path
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"❌ {error}")
        return

    dyn_matrix = np.load(gate_path)

    if dyn_matrix.ndim != 2:
        print(
            "❌ Dynamic Gate矩阵必须是二维矩阵"
            f"[N_samples, N_variables]，"
            f"实际形状为：{dyn_matrix.shape}"
        )
        return

    if not np.all(np.isfinite(dyn_matrix)):
        print(
            "❌ Dynamic Gate矩阵包含NaN或Inf，"
            "请先检查Gate生成过程。"
        )
        return

    n_samples, n_vars = dyn_matrix.shape

    if n_vars != len(labels):
        print(
            "❌ Gate矩阵列数与变量标签数量不一致：\n"
            f"   Gate矩阵形状：{dyn_matrix.shape}\n"
            f"   变量标签数量：{len(labels)}\n"
            f"   变量顺序：{labels}"
        )
        return

    print("\n✅ Dynamic Gate数据加载成功")
    print(f"   Gate矩阵形状：{dyn_matrix.shape}")
    print(f"   真实变量顺序：{labels}")

    if labels[-1] == "OT":
        print("   ✅ OT位于最后一个通道。")
    else:
        print(
            f"   ⚠️ OT当前索引为：{labels.index('OT')}"
        )

    # ========================================================
    # 3.3 构建测试集并挂载工况元数据
    # ========================================================
    base_config = get_exp_config(
        "itransformer_dynamic"
    )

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
        target="OT"
    )

    dataset_n_vars = test_set.data_x.shape[-1]

    if dataset_n_vars != n_vars:
        print(
            "❌ Dataset通道数与Gate通道数不一致：\n"
            f"   Dataset通道数：{dataset_n_vars}\n"
            f"   Gate通道数：{n_vars}"
        )
        return

    if len(test_set) != n_samples:
        print(
            "❌ Dataset样本数与Gate样本数不一致：\n"
            f"   Dataset样本数：{len(test_set)}\n"
            f"   Gate样本数：{n_samples}"
        )
        return

    raw_meta = test_set.sample_meta
    seq_len = base_config.seq_len

    meta_start = seq_len
    meta_end = seq_len + n_samples

    if meta_end > len(raw_meta):
        print(
            "❌ 工况元数据长度不足：\n"
            f"   sample_meta长度：{len(raw_meta)}\n"
            f"   需要截取范围：[{meta_start}:{meta_end}]"
        )
        return

    # 与Stage1保持完全相同的对齐逻辑：
    # 每个预测样本使用预测起始点处的工况标签
    meta_df = (
        raw_meta
        .iloc[meta_start:meta_end]
        .reset_index(drop=True)
    )

    if len(meta_df) != n_samples:
        print(
            "❌ Gate样本数与工况元数据样本数不匹配：\n"
            f"   Gate样本数：{n_samples}\n"
            f"   元数据样本数：{len(meta_df)}"
        )
        return

    df_gates = pd.DataFrame(
        dyn_matrix,
        columns=labels
    )

    df_combined = pd.concat(
        [meta_df, df_gates],
        axis=1
    )

    total_samples = len(df_combined)

    print("\n✅ Gate与工况元数据对齐成功")
    print(f"   对齐样本数：{total_samples}")

    # ========================================================
    # 3.4 Stage1工况掩码定义
    # ========================================================
    condition_definitions = {
        "Pure Normal": None,

        "Weekend": {
            "col": "is_weekend",
            "vals": [1, True, "1", "True"]
        },

        "Weekday": {
            "col": "is_weekend",
            "vals": [0, False, "0", "False"]
        },

        "Holiday": {
            "col": "is_holiday",
            "vals": [1, True, "1", "True"]
        },

        "Peak Load": {
            "col": "is_peak",
            "vals": [1, True, "1", "True"]
        },

        "Non-Peak": {
            "col": "is_peak",
            "vals": [0, False, "0", "False"]
        },

        "High Temp": {
            "col": "temperature_level",
            "vals": ["high", "High", 1]
        },

        "Ramp": {
            "col": "is_ramp",
            "vals": [1, True, "1", "True"]
        }
    }

    target_order = [
        "Pure Normal",
        "Weekday",
        "Weekend",
        "Holiday",
        "Peak Load",
        "Non-Peak",
        "High Temp",
        "Ramp"
    ]

    masks = {}
    abnormal_mask = np.zeros(
        total_samples,
        dtype=bool
    )

    for condition_name, rules in condition_definitions.items():
        if condition_name == "Pure Normal":
            continue

        column_name = rules["col"]

        if column_name not in df_combined.columns:
            print(
                f"⚠️ 工况字段不存在：{column_name}，"
                f"跳过{condition_name}。"
            )
            continue

        target_values = [
            str(value).lower()
            for value in rules["vals"]
        ]

        mask = (
            df_combined[column_name]
            .astype(str)
            .str.lower()
            .isin(target_values)
            .to_numpy()
        )

        sample_count = int(mask.sum())

        if sample_count > 0:
            masks[condition_name] = mask

            # 与Stage1保持一致：
            # Weekday和Non-Peak是正常类别，不加入异常集合
            if condition_name not in [
                "Weekday",
                "Non-Peak"
            ]:
                abnormal_mask |= mask
        else:
            print(
                f"ℹ️ 当前测试集没有{condition_name}样本，"
                "该工况不会进入统计。"
            )

    masks["Pure Normal"] = ~abnormal_mask

    # ========================================================
    # 3.5 清理可能残留的旧工况切片
    # ========================================================
    # 例如当前数据没有Peak Load、High Temp，
    # 但目录中可能残留旧文件。必须清理，避免后续脚本误读。
    for condition_name in target_order:
        old_slice_path = os.path.join(
            dirs["regime"],
            f"{safe_regime_name(condition_name)}_gate.npy"
        )

        if os.path.exists(old_slice_path):
            os.remove(old_slice_path)

    # ========================================================
    # 3.6 工况统计与切片保存
    # ========================================================
    results_mean = []
    results_std = []
    results_print = []

    regime_mean_matrix = []
    actual_condition_order = []

    for condition_name in target_order:
        if condition_name not in masks:
            continue

        mask = masks[condition_name]
        count = int(mask.sum())

        if count <= 0:
            continue

        ratio = count / total_samples

        gate_slice_df = df_combined.loc[
            mask,
            labels
        ]

        raw_slice = gate_slice_df.to_numpy()

        safe_name = safe_regime_name(
            condition_name
        )

        slice_path = os.path.join(
            dirs["regime"],
            f"{safe_name}_gate.npy"
        )

        np.save(
            slice_path,
            raw_slice
        )

        # ddof=0，与eval_comparison2.py中Dynamic Gate总体Std保持一致
        mean_values = gate_slice_df.mean()
        std_values = gate_slice_df.std(
            ddof=0
        )

        # 严格锁定变量列顺序
        regime_mean_matrix.append(
            mean_values[labels].to_numpy()
        )

        actual_condition_order.append(
            condition_name
        )

        row_mean = {
            "Condition": condition_name,
            "Count": count,
            "Ratio(%)": ratio * 100
        }

        for variable_name in labels:
            row_mean[variable_name] = float(
                mean_values[variable_name]
            )

        results_mean.append(row_mean)

        row_std = {
            "Condition": condition_name,
            "Count": count,
            "Ratio(%)": ratio * 100
        }

        for variable_name in labels:
            row_std[variable_name] = float(
                std_values[variable_name]
            )

        results_std.append(row_std)

        row_print = {
            "Condition": condition_name,
            "Count": count,
            "Ratio": f"{ratio * 100:.1f}%"
        }

        for variable_name in labels:
            row_print[variable_name] = (
                f"{mean_values[variable_name]:.3f}"
                f"±{std_values[variable_name]:.3f}"
            )

        results_print.append(row_print)

    if len(results_mean) == 0:
        print("❌ 没有生成任何有效工况统计结果。")
        return

    regime_mean_matrix = np.asarray(
        regime_mean_matrix,
        dtype=np.float64
    )

    # ========================================================
    # 3.7 构建表格并锁定列顺序
    # ========================================================
    mean_columns = [
        "Condition",
        "Count",
        "Ratio(%)"
    ] + labels

    std_columns = [
        "Condition",
        "Count",
        "Ratio(%)"
    ] + labels

    print_columns = [
        "Condition",
        "Count",
        "Ratio"
    ] + labels

    df_mean = pd.DataFrame(
        results_mean
    )[mean_columns]

    df_std = pd.DataFrame(
        results_std
    )[std_columns]

    df_print = pd.DataFrame(
        results_print
    )[print_columns]

    saved_num = len(actual_condition_order)

    # ========================================================
    # 3.8 终端输出
    # ========================================================
    print("\n" + "=" * 125)
    print(
        "工况级Dynamic Gate统计表（Mean ± Std）"
    )
    print("=" * 125)

    print(
        df_print.to_string(
            index=False
        )
    )

    print("-" * 125)

    print("\n实际进入分析的工况顺序：")
    print(actual_condition_order)

    print("\n真实变量顺序：")
    print(labels)

    # ========================================================
    # 3.9 结果保存
    # ========================================================
    mean_csv_path = os.path.join(
        dirs["tables"],
        "regime_specific_gate_matrix.csv"
    )

    std_csv_path = os.path.join(
        dirs["statistics"],
        "regime_std.csv"
    )

    matrix_npy_path = os.path.join(
        dirs["tables"],
        "regime_gate_matrix.npy"
    )

    matrix_npz_path = os.path.join(
        dirs["tables"],
        "regime_gate_matrix_with_metadata.npz"
    )

    condition_order_path = os.path.join(
        dirs["tables"],
        "regime_condition_order.json"
    )

    regime_metadata_path = os.path.join(
        dirs["tables"],
        "regime_gate_metadata.json"
    )

    df_mean.to_csv(
        mean_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    df_std.to_csv(
        std_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    np.save(
        matrix_npy_path,
        regime_mean_matrix
    )

    # 同时保存带行列名称的NPZ，防止后续再次发生标签错位
    np.savez(
        matrix_npz_path,
        matrix=regime_mean_matrix,
        conditions=np.asarray(
            actual_condition_order,
            dtype=str
        ),
        variables=np.asarray(
            labels,
            dtype=str
        )
    )

    with open(
        condition_order_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            actual_condition_order,
            file,
            ensure_ascii=False,
            indent=2
        )

    metadata = {
        "gate_matrix_shape": list(
            regime_mean_matrix.shape
        ),
        "sample_count": int(total_samples),
        "conditions": actual_condition_order,
        "variables": labels,
        "standard_deviation_ddof": 0,
        "gate_source": os.path.relpath(
            gate_path,
            PROJECT_ROOT
        ),
        "feature_order_source": os.path.relpath(
            feature_order_path,
            PROJECT_ROOT
        )
    }

    with open(
        regime_metadata_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n💾 工况级分析完成，结果已保存：")
    print(f"  ✅ Mean主表：{mean_csv_path}")
    print(f"  ✅ Std副表：{std_csv_path}")
    print(f"  ✅ Heatmap矩阵：{matrix_npy_path}")
    print(f"  ✅ 带元数据矩阵：{matrix_npz_path}")
    print(f"  ✅ 工况顺序：{condition_order_path}")
    print(f"  ✅ 分析元数据：{regime_metadata_path}")
    print(
        f"  ✅ 工况独立切片：{dirs['regime']} "
        f"（实际生成{saved_num}个）"
    )


if __name__ == "__main__":
    run_regime_analysis()