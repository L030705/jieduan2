# scripts/rolling_correlation.py
# Stage 2B：测试集样本严格对齐的动态滚动相关性分析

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

# 较强符号反转阈值：
# 只有相邻两个相关系数绝对值均不低于0.10，
# 且符号相反，才计入Strong Sign Flip。
STRONG_FLIP_THRESHOLD = 0.10

BASE_SAVE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "rolling_correlation"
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
    根据Config.root_path和Config.data_path定位ETTh1.csv。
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


def prepare_output_directory(window_size):
    """
    创建当前窗口专属目录，并清理旧的同窗口结果。

    同时删除原代码生成在rolling_correlation根目录下的
    无窗口标识旧文件，避免新旧结果混淆。
    """
    os.makedirs(
        BASE_SAVE_DIR,
        exist_ok=True
    )

    save_dir = os.path.join(
        BASE_SAVE_DIR,
        f"window_{window_size}"
    )

    expected_save_dir = os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            "analysis_results",
            "rolling_correlation",
            f"window_{window_size}"
        )
    )

    if os.path.abspath(save_dir) != expected_save_dir:
        raise RuntimeError(
            "拒绝清理非预期目录：\n"
            f"实际目录：{os.path.abspath(save_dir)}\n"
            f"允许目录：{expected_save_dir}"
        )

    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)

    os.makedirs(
        save_dir,
        exist_ok=True
    )

    # 删除旧脚本生成在根目录中的无窗口标识文件
    legacy_files = [
        os.path.join(
            BASE_SAVE_DIR,
            "corr_summary.csv"
        ),
        os.path.join(
            BASE_SAVE_DIR,
            "rolling_correlation_aligned.csv"
        )
    ]

    for covariate in COVARIATES:
        legacy_files.extend([
            os.path.join(
                BASE_SAVE_DIR,
                f"{TARGET}_{covariate}_corr.png"
            ),
            os.path.join(
                BASE_SAVE_DIR,
                f"{TARGET}_{covariate}_corr.pdf"
            )
        ])

    for legacy_file in legacy_files:
        if os.path.isfile(legacy_file):
            os.remove(legacy_file)

    return save_dir


# ============================================================
# 3. 统计工具
# ============================================================
def clean_finite_values(values):
    """
    转成一维数组并删除NaN、Inf。
    """
    values = np.asarray(
        values,
        dtype=np.float64
    ).reshape(-1)

    return values[
        np.isfinite(values)
    ]


def count_sign_flips(values, minimum_absolute_value=0.0):
    """
    统计相邻滚动相关系数的符号反转次数。

    minimum_absolute_value=0：
        统计所有符号反转。

    minimum_absolute_value=0.10：
        只有反转前后绝对相关性都不低于0.10时才计数，
        可降低相关系数在零附近抖动造成的虚假反转。
    """
    values = clean_finite_values(values)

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
    计算一个协变量的动态相关性统计指标。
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
        np.mean(valid_values > 0) * 100.0
    )

    negative_ratio = float(
        np.mean(valid_values < 0) * 100.0
    )

    near_zero_ratio = float(
        np.mean(
            np.abs(valid_values)
            < STRONG_FLIP_THRESHOLD
        ) * 100.0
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

        # 使用总体标准差ddof=0，
        # 与前面Gate统计的口径保持一致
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

        "positive_ratio_percent": positive_ratio,
        "negative_ratio_percent": negative_ratio,
        "near_zero_ratio_percent": near_zero_ratio,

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
    covariate,
    window_size,
    save_dir
):
    """
    绘制一个协变量与OT的样本对齐滚动相关曲线。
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
            f"(Window={window_size})"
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
            f"Sample-aligned Rolling Correlation: "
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
        save_dir,
        f"{TARGET}_{covariate}_corr_w{window_size}.png"
    )

    pdf_path = os.path.join(
        save_dir,
        f"{TARGET}_{covariate}_corr_w{window_size}.pdf"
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
        "📡 正在启动Stage 2B动态滚动相关性分析……"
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

    # 滚动相关窗口应与输入历史窗口seq_len对齐
    window_size = seq_len

    data_file = resolve_data_file(
        config
    )

    save_dir = prepare_output_directory(
        window_size
    )

    if not os.path.exists(data_file):
        print(
            f"❌ 找不到数据文件：{data_file}"
        )
        return

    print(f"📥 数据文件：{data_file}")
    print(f"📁 保存目录：{save_dir}")
    print(f"输入窗口seq_len：{seq_len}")
    print(f"预测窗口pred_len：{pred_len}")
    print(
        f"滚动相关窗口：{window_size}"
        "（与seq_len对齐）"
    )

    # ========================================================
    # 5.1 读取与检查数据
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
    # 5.2 与Stage2数据集保持相同的70/10/20划分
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

    test_df = (
        df_raw
        .iloc[test_start:test_end]
        .reset_index(drop=True)
        .copy()
    )

    model_test_samples = (
        len(test_df)
        - seq_len
        - pred_len
        + 1
    )

    if model_test_samples <= 0:
        print(
            "❌ 测试集长度不足以构造模型滑动窗口：\n"
            f"测试集长度：{len(test_df)}\n"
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
        f"{len(test_df)}"
    )
    print(
        f"   严格对齐模型测试样本数："
        f"{model_test_samples}"
    )

    # ========================================================
    # 5.3 构建与模型样本一一对应的索引
    # ========================================================
    local_sample_indices = np.arange(
        model_test_samples,
        dtype=np.int64
    )

    # 第i个模型样本：
    # 输入窗口：[i, i+seq_len-1]
    # 预测起点：i+seq_len
    input_start_local_indices = (
        local_sample_indices
    )

    input_end_local_indices = (
        local_sample_indices
        + seq_len
        - 1
    )

    forecast_start_local_indices = (
        local_sample_indices
        + seq_len
    )

    absolute_input_start_indices = (
        test_start
        + input_start_local_indices
    )

    absolute_input_end_indices = (
        test_start
        + input_end_local_indices
    )

    absolute_forecast_start_indices = (
        test_start
        + forecast_start_local_indices
    )

    forecast_start_times = (
        test_df["date"]
        .iloc[
            forecast_start_local_indices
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
        "absolute_forecast_start_index": (
            absolute_forecast_start_indices
        ),
        "forecast_start_time": (
            forecast_start_times
        )
    })

    # ========================================================
    # 5.4 逐变量计算滚动相关性
    # ========================================================
    summary_rows = []

    for covariate in COVARIATES:
        # rolling_corr[t]使用：
        # [t-window_size+1, ..., t]
        rolling_corr_full = (
            test_df[TARGET]
            .rolling(
                window=window_size,
                min_periods=window_size
            )
            .corr(
                test_df[covariate]
            )
        )

        # 第i个模型样本的相关性，
        # 对应其完整输入窗口末端i+seq_len-1。
        aligned_correlation = (
            rolling_corr_full
            .iloc[
                input_end_local_indices
            ]
            .reset_index(drop=True)
        )

        correlation_column = (
            f"corr_{TARGET}_{covariate}"
        )

        aligned_df[
            correlation_column
        ] = aligned_correlation.to_numpy()

        statistics = (
            calculate_correlation_statistics(
                aligned_correlation.to_numpy(),
                variable=covariate
            )
        )

        statistics.update({
            "target": TARGET,
            "window_size": window_size,
            "seq_len": seq_len,
            "pred_len": pred_len,
            "total_model_samples": (
                model_test_samples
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
                covariate=covariate,
                window_size=window_size,
                save_dir=save_dir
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
    # 5.5 保存完整样本级相关矩阵
    # ========================================================
    aligned_save_path = os.path.join(
        save_dir,
        f"rolling_correlation_aligned_w{window_size}.csv"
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
        save_dir,
        f"corr_summary_w{window_size}.csv"
    )

    summary_df.to_csv(
        summary_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 5.6 保存分析定义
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
        "rolling_window_size": window_size,

        "model_test_samples": (
            model_test_samples
        ),

        "alignment_definition": (
            "For sample i, rolling correlation is computed "
            "on the input window [i, i+seq_len-1] and "
            "associated with forecast start i+seq_len."
        ),

        "correlation_method": (
            "Pearson rolling correlation"
        ),

        "strong_flip_threshold_abs_corr": (
            STRONG_FLIP_THRESHOLD
        ),

        "warning": (
            "Adjacent rolling windows overlap heavily, "
            "so sign-flip counts and sequential changes "
            "are descriptive rather than independent "
            "statistical observations."
        )
    }

    metadata_save_path = os.path.join(
        save_dir,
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
    print("\n" + "=" * 115)
    print(
        f"Stage 2B动态相关性汇总 "
        f"(Window={window_size})"
    )
    print("=" * 115)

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

    print("\n💾 动态相关性分析完成：")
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
        "\n注意：相关系数计算基于每个模型样本的"
        "96步历史输入窗口，并严格对齐到预测起始时刻。"
    )


if __name__ == "__main__":
    plot_dynamic_correlation()