# scripts/rolling_correlation_168.py
# Stage 2B：168小时自然周尺度、与模型测试样本严格对齐的滚动相关性分析

from __future__ import annotations

import json
import os
import shutil
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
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


# ============================================================
# 1. 分析配置
# ============================================================
TARGET = "OT"

COVARIATES = [
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL"
]

# 自然周：168小时
WINDOW_SIZE = 168

# 只有符号反转前后绝对相关性都不低于该阈值，
# 才计入Strong Sign Flip，减少零点附近抖动造成的虚假反转。
STRONG_FLIP_THRESHOLD = 0.10

BASE_SAVE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "rolling_correlation"
)

SAVE_DIR = os.path.join(
    BASE_SAVE_DIR,
    f"window_{WINDOW_SIZE}"
)

# 旧脚本使用的单独目录，运行新版时安全清理
LEGACY_SAVE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "rolling_correlation_168"
)


# ============================================================
# 2. 路径工具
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


def resolve_data_file(config):
    """
    根据配置定位ETTh1.csv。
    """
    root_path = resolve_project_path(
        config.root_path
    )

    if os.path.isabs(config.data_path):
        data_file = config.data_path
    else:
        data_file = os.path.join(
            root_path,
            config.data_path
        )

    return os.path.abspath(data_file)


def safe_remove_directory(
    directory,
    expected_directory
):
    """
    仅在路径与预期目录完全一致时执行删除，
    防止误删其他实验结果。
    """
    actual_path = os.path.abspath(directory)
    expected_path = os.path.abspath(
        expected_directory
    )

    if actual_path != expected_path:
        raise RuntimeError(
            "拒绝删除非预期目录：\n"
            f"实际路径：{actual_path}\n"
            f"允许路径：{expected_path}"
        )

    if os.path.exists(actual_path):
        shutil.rmtree(actual_path)


def prepare_output_directory():
    """
    清理旧168窗口结果并建立新版结果目录。

    不会删除window_96。
    """
    expected_save_dir = os.path.join(
        PROJECT_ROOT,
        "analysis_results",
        "rolling_correlation",
        "window_168"
    )

    safe_remove_directory(
        SAVE_DIR,
        expected_save_dir
    )

    os.makedirs(
        SAVE_DIR,
        exist_ok=True
    )

    # 删除旧版analysis_results/rolling_correlation_168
    expected_legacy_dir = os.path.join(
        PROJECT_ROOT,
        "analysis_results",
        "rolling_correlation_168"
    )

    safe_remove_directory(
        LEGACY_SAVE_DIR,
        expected_legacy_dir
    )


# ============================================================
# 3. 统计工具
# ============================================================
def clean_finite_values(values):
    """
    转为一维数组并清除NaN和Inf。
    """
    values = np.asarray(
        values,
        dtype=np.float64
    ).reshape(-1)

    return values[
        np.isfinite(values)
    ]


def count_sign_flips(
    values,
    minimum_absolute_value=0.0
):
    """
    统计相邻相关系数的符号反转次数。

    minimum_absolute_value=0：
        统计全部符号反转。

    minimum_absolute_value=0.10：
        只统计反转前后绝对相关性都不低于0.10的反转。
    """
    values = clean_finite_values(
        values
    )

    if len(values) < 2:
        return 0

    previous_values = values[:-1]
    current_values = values[1:]

    strong_enough = (
        (np.abs(previous_values) >= minimum_absolute_value)
        &
        (np.abs(current_values) >= minimum_absolute_value)
    )

    opposite_sign = (
        previous_values * current_values < 0
    )

    return int(
        np.sum(
            strong_enough & opposite_sign
        )
    )


def calculate_correlation_statistics(
    correlation_values,
    variable
):
    """
    计算单个协变量168窗口滚动相关性的描述性指标。
    """
    valid_values = clean_finite_values(
        correlation_values
    )

    if len(valid_values) == 0:
        return {
            "variable": variable,
            "valid_samples": 0,
            "mean_corr": np.nan,
            "std_corr": np.nan,
            "mean_abs_corr": np.nan,
            "min_corr": np.nan,
            "max_corr": np.nan,
            "positive_ratio_percent": np.nan,
            "negative_ratio_percent": np.nan,
            "near_zero_ratio_percent": np.nan,
            "mean_abs_step_change": np.nan,
            "sign_flip_count": 0,
            "strong_sign_flip_count": 0
        }

    positive_ratio = float(
        np.mean(valid_values > 0)
        * 100.0
    )

    negative_ratio = float(
        np.mean(valid_values < 0)
        * 100.0
    )

    near_zero_ratio = float(
        np.mean(
            np.abs(valid_values)
            < STRONG_FLIP_THRESHOLD
        )
        * 100.0
    )

    if len(valid_values) >= 2:
        mean_abs_step_change = float(
            np.mean(
                np.abs(
                    np.diff(valid_values)
                )
            )
        )
    else:
        mean_abs_step_change = 0.0

    return {
        "variable": variable,

        "valid_samples": int(
            len(valid_values)
        ),

        "mean_corr": float(
            np.mean(valid_values)
        ),

        # 与其他Stage 2统计保持一致，使用总体标准差
        "std_corr": float(
            np.std(
                valid_values,
                ddof=0
            )
        ),

        "mean_abs_corr": float(
            np.mean(
                np.abs(valid_values)
            )
        ),

        "min_corr": float(
            np.min(valid_values)
        ),

        "max_corr": float(
            np.max(valid_values)
        ),

        "positive_ratio_percent": (
            positive_ratio
        ),

        "negative_ratio_percent": (
            negative_ratio
        ),

        "near_zero_ratio_percent": (
            near_zero_ratio
        ),

        "mean_abs_step_change": (
            mean_abs_step_change
        ),

        "sign_flip_count": count_sign_flips(
            valid_values,
            minimum_absolute_value=0.0
        ),

        "strong_sign_flip_count": (
            count_sign_flips(
                valid_values,
                minimum_absolute_value=(
                    STRONG_FLIP_THRESHOLD
                )
            )
        )
    }


# ============================================================
# 4. 绘图
# ============================================================
def plot_single_correlation(
    forecast_times,
    correlation_values,
    covariate
):
    """
    绘制168小时自然周尺度的滚动相关曲线。
    """
    fig, ax = plt.subplots(
        figsize=(14, 5)
    )

    ax.plot(
        forecast_times,
        correlation_values,
        linewidth=1.2,
        label=(
            f"Rolling Pearson Correlation "
            f"(Window={WINDOW_SIZE})"
        )
    )

    ax.axhline(
        0.0,
        linestyle="--",
        linewidth=1.3,
        alpha=0.75
    )

    ax.axhline(
        STRONG_FLIP_THRESHOLD,
        linestyle=":",
        linewidth=1.0,
        alpha=0.45
    )

    ax.axhline(
        -STRONG_FLIP_THRESHOLD,
        linestyle=":",
        linewidth=1.0,
        alpha=0.45
    )

    ax.set_ylim(
        -1.05,
        1.05
    )

    ax.set_title(
        (
            "Sample-aligned Weekly Rolling Correlation: "
            f"{TARGET} vs {covariate}"
        ),
        fontsize=15,
        fontweight="bold",
        pad=14
    )

    ax.set_xlabel(
        "Forecast Start Time",
        fontsize=12
    )

    ax.set_ylabel(
        "Pearson Correlation",
        fontsize=12
    )

    ax.grid(
        True,
        linestyle=":",
        alpha=0.55
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m")
    )

    ax.xaxis.set_major_locator(
        mdates.MonthLocator(interval=1)
    )

    ax.legend(
        loc="best",
        frameon=False
    )

    fig.autofmt_xdate(
        rotation=0
    )

    fig.tight_layout()

    png_path = os.path.join(
        SAVE_DIR,
        f"{TARGET}_{covariate}_corr_w{WINDOW_SIZE}.png"
    )

    pdf_path = os.path.join(
        SAVE_DIR,
        f"{TARGET}_{covariate}_corr_w{WINDOW_SIZE}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        format="pdf",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return png_path, pdf_path


# ============================================================
# 5. 主分析流程
# ============================================================
def plot_dynamic_correlation():
    print(
        "📡 正在启动Stage 2B自然周尺度动态相关性分析……"
    )

    config = get_exp_config(
        "itransformer"
    )

    seq_len = int(
        config.seq_len
    )

    pred_len = int(
        config.pred_len
    )

    data_file = resolve_data_file(
        config
    )

    prepare_output_directory()

    if not os.path.exists(data_file):
        print(
            f"❌ 找不到数据文件：{data_file}"
        )
        return

    print(f"📥 数据文件：{data_file}")
    print(f"📁 保存目录：{SAVE_DIR}")
    print(f"模型输入窗口seq_len：{seq_len}")
    print(f"模型预测窗口pred_len：{pred_len}")
    print(
        f"宏观滚动相关窗口：{WINDOW_SIZE}小时"
        "（自然周尺度）"
    )

    if WINDOW_SIZE <= seq_len:
        print(
            "⚠️ 当前168窗口没有大于模型输入窗口，"
            "请检查配置。"
        )
    else:
        print(
            f"ℹ️ 168窗口比模型实际输入窗口多"
            f"{WINDOW_SIZE - seq_len}小时，"
            "用于宏观关系稳定性分析。"
        )

    # ========================================================
    # 5.1 读取并检查原始数据
    # ========================================================
    df_raw = pd.read_csv(
        data_file
    )

    required_columns = [
        "date",
        TARGET
    ] + COVARIATES

    missing_columns = [
        column
        for column in required_columns
        if column not in df_raw.columns
    ]

    if missing_columns:
        print(
            "❌ 数据集中缺少必要字段："
            f"{missing_columns}"
        )
        return

    df_raw["date"] = pd.to_datetime(
        df_raw["date"],
        errors="coerce"
    )

    if df_raw["date"].isna().any():
        print(
            "❌ date列包含无法解析的时间。"
        )
        return

    total_rows = len(df_raw)

    # ========================================================
    # 5.2 与Stage 2完全一致的70/10/20切分
    # ========================================================
    num_train = int(
        total_rows * 0.7
    )

    num_test = int(
        total_rows * 0.2
    )

    num_val = (
        total_rows
        - num_train
        - num_test
    )

    test_start = (
        num_train + num_val
    )

    test_end = total_rows

    test_length = (
        test_end - test_start
    )

    model_test_samples = (
        test_length
        - seq_len
        - pred_len
        + 1
    )

    if model_test_samples <= 0:
        print(
            "❌ 测试集长度不足以构造模型样本：\n"
            f"测试集长度：{test_length}\n"
            f"seq_len：{seq_len}\n"
            f"pred_len：{pred_len}"
        )
        return

    print("\n✅ 测试集切分完成")
    print(
        f"   原始CSV测试区间："
        f"[{test_start}, {test_end})"
    )
    print(
        f"   测试集逐时间点行数："
        f"{test_length}"
    )
    print(
        f"   模型测试样本数："
        f"{model_test_samples}"
    )

    # ========================================================
    # 5.3 构建每个模型测试样本的绝对位置
    # ========================================================
    local_sample_indices = np.arange(
        model_test_samples,
        dtype=np.int64
    )

    # 第i个模型样本输入窗口：
    # [test_start+i, test_start+i+seq_len-1]
    absolute_input_start_indices = (
        test_start
        + local_sample_indices
    )

    absolute_input_end_indices = (
        absolute_input_start_indices
        + seq_len
        - 1
    )

    absolute_forecast_start_indices = (
        absolute_input_end_indices
        + 1
    )

    # 168小时宏观窗口在每个样本输入终点结束
    absolute_macro_window_start_indices = (
        absolute_input_end_indices
        - WINDOW_SIZE
        + 1
    )

    if (
        absolute_macro_window_start_indices.min()
        < 0
    ):
        print(
            "❌ 数据开头历史长度不足以构造168窗口。"
        )
        return

    forecast_start_times = (
        df_raw["date"]
        .iloc[
            absolute_forecast_start_indices
        ]
        .reset_index(drop=True)
    )

    aligned_df = pd.DataFrame({
        "local_sample_index": (
            local_sample_indices
        ),

        "absolute_input_start_index": (
            absolute_input_start_indices
        ),

        "absolute_input_end_index": (
            absolute_input_end_indices
        ),

        "absolute_macro_window_start_index": (
            absolute_macro_window_start_indices
        ),

        "absolute_forecast_start_index": (
            absolute_forecast_start_indices
        ),

        "forecast_start_time": (
            forecast_start_times
        )
    })

    # 记录早期样本的168窗口是否跨过测试集边界
    aligned_df[
        "macro_window_uses_pretest_history"
    ] = (
        absolute_macro_window_start_indices
        < test_start
    )

    pretest_history_samples = int(
        aligned_df[
            "macro_window_uses_pretest_history"
        ].sum()
    )

    print(
        f"   使用测试划分前历史的早期样本数："
        f"{pretest_history_samples}"
    )

    print(
        "   这些样本只使用预测时刻之前的数据，"
        "不存在未来信息泄漏。"
    )

    # ========================================================
    # 5.4 在完整时间轴计算168小时相关性
    # ========================================================
    summary_rows = []

    for covariate in COVARIATES:
        rolling_corr_full = (
            df_raw[TARGET]
            .rolling(
                window=WINDOW_SIZE,
                min_periods=WINDOW_SIZE
            )
            .corr(
                df_raw[covariate]
            )
        )

        # 每个测试样本取输入窗口终点对应的168小时相关性
        aligned_correlation = (
            rolling_corr_full
            .iloc[
                absolute_input_end_indices
            ]
            .reset_index(drop=True)
        )

        if aligned_correlation.isna().any():
            nan_count = int(
                aligned_correlation.isna().sum()
            )

            raise RuntimeError(
                f"{covariate}的168窗口相关性出现"
                f"{nan_count}个NaN，"
                "请检查数据或窗口对齐。"
            )

        correlation_column = (
            f"corr_{TARGET}_{covariate}"
        )

        aligned_df[
            correlation_column
        ] = aligned_correlation.to_numpy()

        statistics = (
            calculate_correlation_statistics(
                correlation_values=(
                    aligned_correlation.to_numpy()
                ),
                variable=covariate
            )
        )

        statistics.update({
            "target": TARGET,
            "window_size": WINDOW_SIZE,
            "seq_len": seq_len,
            "pred_len": pred_len,
            "total_model_samples": (
                model_test_samples
            ),
            "samples_using_pretest_history": (
                pretest_history_samples
            )
        })

        summary_rows.append(
            statistics
        )

        png_path, pdf_path = (
            plot_single_correlation(
                forecast_times=forecast_start_times,
                correlation_values=(
                    aligned_correlation.to_numpy()
                ),
                covariate=covariate
            )
        )

        print(
            f"✅ {TARGET} vs {covariate} | "
            f"Mean={statistics['mean_corr']:+.3f} | "
            f"Std={statistics['std_corr']:.3f} | "
            f"Mean|Corr|="
            f"{statistics['mean_abs_corr']:.3f} | "
            f"Raw flips="
            f"{statistics['sign_flip_count']} | "
            f"Strong flips="
            f"{statistics['strong_sign_flip_count']}"
        )

        print(f"   PNG：{png_path}")
        print(f"   PDF：{pdf_path}")

    # ========================================================
    # 5.5 保存样本级168窗口相关性矩阵
    # ========================================================
    aligned_save_path = os.path.join(
        SAVE_DIR,
        (
            "rolling_correlation_aligned_"
            f"w{WINDOW_SIZE}.csv"
        )
    )

    aligned_df.to_csv(
        aligned_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_columns = [
        "variable",
        "target",
        "window_size",
        "seq_len",
        "pred_len",
        "total_model_samples",
        "valid_samples",
        "samples_using_pretest_history",

        "mean_corr",
        "std_corr",
        "mean_abs_corr",
        "min_corr",
        "max_corr",

        "positive_ratio_percent",
        "negative_ratio_percent",
        "near_zero_ratio_percent",

        "mean_abs_step_change",
        "sign_flip_count",
        "strong_sign_flip_count"
    ]

    summary_df = summary_df[
        summary_columns
    ]

    summary_save_path = os.path.join(
        SAVE_DIR,
        f"corr_summary_w{WINDOW_SIZE}.csv"
    )

    summary_df.to_csv(
        summary_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 5.6 保存分析定义与元数据
    # ========================================================
    metadata = {
        "data_file": data_file,

        "target": TARGET,
        "covariates": COVARIATES,

        "total_csv_rows": total_rows,
        "train_rows": num_train,
        "validation_rows": num_val,
        "test_rows": num_test,

        "test_start_absolute_index": (
            test_start
        ),

        "test_end_absolute_index_exclusive": (
            test_end
        ),

        "seq_len": seq_len,
        "pred_len": pred_len,

        "rolling_window_size": (
            WINDOW_SIZE
        ),

        "rolling_window_role": (
            "Macro-scale natural-week relationship "
            "analysis, not the model input length."
        ),

        "model_test_samples": (
            model_test_samples
        ),

        "samples_using_pretest_history": (
            pretest_history_samples
        ),

        "alignment_definition": (
            "For each model test sample, the 168-hour "
            "Pearson correlation window ends at the final "
            "timestamp of the model's 96-hour input window. "
            "The value is associated with the following "
            "forecast start timestamp."
        ),

        "pretest_history_note": (
            "For the earliest test samples, the 168-hour "
            "window extends into the validation-period "
            "history. Only past observations are used; "
            "there is no future-information leakage."
        ),

        "correlation_method": (
            "Pearson rolling correlation"
        ),

        "strong_flip_threshold_abs_corr": (
            STRONG_FLIP_THRESHOLD
        ),

        "warning": (
            "Adjacent 168-hour windows overlap heavily. "
            "Sequential changes and sign-flip counts are "
            "descriptive rather than independent "
            "statistical observations."
        )
    }

    metadata_save_path = os.path.join(
        SAVE_DIR,
        "rolling_correlation_metadata.json"
    )

    with open(
        metadata_save_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2
        )

    # ========================================================
    # 5.7 终端汇总
    # ========================================================
    print("\n" + "=" * 125)

    print(
        "Stage 2B自然周尺度动态相关性汇总 "
        f"(Window={WINDOW_SIZE})"
    )

    print("=" * 125)

    print_df = summary_df.copy()

    numeric_columns = [
        "mean_corr",
        "std_corr",
        "mean_abs_corr",
        "min_corr",
        "max_corr",
        "positive_ratio_percent",
        "negative_ratio_percent",
        "near_zero_ratio_percent",
        "mean_abs_step_change"
    ]

    for column in numeric_columns:
        print_df[column] = (
            print_df[column]
            .map(
                lambda value: f"{value:.4f}"
            )
        )

    print(
        print_df.to_string(
            index=False
        )
    )

    print("\n💾 168窗口动态相关性分析完成：")

    print(
        f"  样本级相关矩阵："
        f"{aligned_save_path}"
    )

    print(
        f"  统计汇总："
        f"{summary_save_path}"
    )

    print(
        f"  分析元数据："
        f"{metadata_save_path}"
    )

    print(
        "\n注意：168窗口用于自然周尺度的宏观关系分析，"
        "模型本身仍只接收96步历史输入。"
    )

    print(
        "该分析回答的是“关系在较长时间尺度上是否稳定”，"
        "不能被解释为模型真实使用了168步输入。"
    )


if __name__ == "__main__":
    plot_dynamic_correlation()