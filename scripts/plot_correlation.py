# scripts/plot_correlation.py
# Stage 2C：
# 单协变量实验中 OT→Covariate Attention 与 MAE退化的关系分析

from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


# ============================================================
# 1. 路径与配置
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

STAGE2_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "stage2a_comprehensive"
)

SINGLE_EFFECT_PATH = os.path.join(
    STAGE2_DIR,
    "single_variable_effects.csv"
)

ATTENTION_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "attention_maps"
)

FIGURE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "figures"
)

os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 2. 文件工具
# ============================================================
def load_json(file_path):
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


def save_json(data, file_path):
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


# ============================================================
# 3. 读取新版单变量退化结果
# ============================================================
def load_single_variable_degradation():
    """
    从新版Stage 2A综合实验中读取单变量MAE退化结果。

    不再手动填写旧版d_values。
    """
    if not os.path.exists(SINGLE_EFFECT_PATH):
        raise FileNotFoundError(
            f"找不到单变量结果文件：{SINGLE_EFFECT_PATH}\n"
            "请先运行stage2a_comprehensive_runner.py。"
        )

    df = pd.read_csv(
        SINGLE_EFFECT_PATH
    )

    required_columns = [
        "covariate_1",
        "mae",
        "degradation_mae",
        "degradation_mae_percent"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"单变量结果表缺少字段：{missing_columns}"
        )

    df = df[
        df["covariate_1"].isin(COVARIATES)
    ].copy()

    if len(df) != len(COVARIATES):
        found_variables = sorted(
            df["covariate_1"]
            .dropna()
            .astype(str)
            .tolist()
        )

        raise RuntimeError(
            "单变量实验结果不完整：\n"
            f"期望变量：{COVARIATES}\n"
            f"实际变量：{found_variables}"
        )

    degradation_lookup = {}

    for _, row in df.iterrows():
        covariate = str(
            row["covariate_1"]
        )

        degradation_lookup[covariate] = {
            "mae": float(
                row["mae"]
            ),
            "degradation_mae": float(
                row["degradation_mae"]
            ),
            "degradation_mae_percent": float(
                row["degradation_mae_percent"]
            )
        }

    return degradation_lookup


# ============================================================
# 4. 读取OT→协变量Attention
# ============================================================
def load_ot_to_covariate_attention(covariate):
    """
    读取OT作为Query时，对协变量Key分配的平均Attention。

    矩阵定义：
        行 = Query变量
        列 = Key变量
    """
    experiment_name = f"OT_{covariate}"

    matrix_path = os.path.join(
        ATTENTION_DIR,
        f"{experiment_name}_mean.npy"
    )

    order_path = os.path.join(
        ATTENTION_DIR,
        f"{experiment_name}_feature_order.json"
    )

    if not os.path.exists(matrix_path):
        raise FileNotFoundError(
            f"找不到Attention矩阵：{matrix_path}"
        )

    matrix = np.load(
        matrix_path,
        allow_pickle=False
    )

    feature_order = load_json(
        order_path
    )

    feature_order = [
        str(variable)
        for variable in feature_order
    ]

    if matrix.ndim != 2:
        raise ValueError(
            f"{experiment_name}矩阵必须为二维，"
            f"实际形状：{matrix.shape}"
        )

    expected_shape = (
        len(feature_order),
        len(feature_order)
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            f"{experiment_name}矩阵与变量顺序不匹配：\n"
            f"矩阵形状：{matrix.shape}\n"
            f"变量顺序：{feature_order}"
        )

    if TARGET not in feature_order:
        raise ValueError(
            f"{experiment_name}变量顺序中没有OT："
            f"{feature_order}"
        )

    if covariate not in feature_order:
        raise ValueError(
            f"{experiment_name}变量顺序中没有{covariate}："
            f"{feature_order}"
        )

    target_index = feature_order.index(
        TARGET
    )

    covariate_index = feature_order.index(
        covariate
    )

    # 行=Query，列=Key
    ot_to_covariate = float(
        matrix[
            target_index,
            covariate_index
        ]
    )

    ot_to_ot = float(
        matrix[
            target_index,
            target_index
        ]
    )

    row_sum = float(
        matrix[target_index, :].sum()
    )

    if not np.isclose(
        row_sum,
        1.0,
        atol=1e-4
    ):
        raise ValueError(
            f"{experiment_name}的OT Query行和异常："
            f"{row_sum}"
        )

    return {
        "experiment_name": experiment_name,
        "feature_order": feature_order,
        "target_index": target_index,
        "covariate_index": covariate_index,
        "ot_to_covariate_attention": (
            ot_to_covariate
        ),
        "ot_to_ot_attention": ot_to_ot,
        "ot_query_row_sum": row_sum
    }


# ============================================================
# 5. 组装分析数据
# ============================================================
def build_analysis_dataframe():
    degradation_lookup = (
        load_single_variable_degradation()
    )

    rows = []

    for covariate in COVARIATES:
        attention_info = (
            load_ot_to_covariate_attention(
                covariate
            )
        )

        degradation_info = (
            degradation_lookup[covariate]
        )

        rows.append({
            "Covariate": covariate,
            "Experiment": (
                attention_info[
                    "experiment_name"
                ]
            ),
            "Feature Order": "+".join(
                attention_info[
                    "feature_order"
                ]
            ),
            "OT Query -> Covariate Attention": (
                attention_info[
                    "ot_to_covariate_attention"
                ]
            ),
            "OT Query -> OT Attention": (
                attention_info[
                    "ot_to_ot_attention"
                ]
            ),
            "MAE": degradation_info[
                "mae"
            ],
            "MAE Degradation": (
                degradation_info[
                    "degradation_mae"
                ]
            ),
            "MAE Degradation (%)": (
                degradation_info[
                    "degradation_mae_percent"
                ]
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# 6. 绘图
# ============================================================
def plot_attention_vs_degradation():
    print(
        "📊 正在分析OT→协变量Attention与MAE退化的关系……"
    )

    try:
        analysis_df = (
            build_analysis_dataframe()
        )

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError
    ) as error:
        print(f"❌ {error}")
        return

    attention_values = analysis_df[
        "OT Query -> Covariate Attention"
    ].to_numpy(
        dtype=np.float64
    )

    degradation_values = analysis_df[
        "MAE Degradation"
    ].to_numpy(
        dtype=np.float64
    )

    # ========================================================
    # 6.1 相关性统计
    # ========================================================
    pearson_r, pearson_p = pearsonr(
        attention_values,
        degradation_values
    )

    spearman_rho, spearman_p = spearmanr(
        attention_values,
        degradation_values
    )

    # 简单线性趋势，仅作为可视化辅助
    slope, intercept = np.polyfit(
        attention_values,
        degradation_values,
        deg=1
    )

    x_line = np.linspace(
        attention_values.min(),
        attention_values.max(),
        200
    )

    y_line = (
        slope * x_line
        + intercept
    )

    # ========================================================
    # 6.2 散点图
    # ========================================================
    fig, ax = plt.subplots(
        figsize=(9, 6.5)
    )

    ax.scatter(
        attention_values,
        degradation_values,
        s=130,
        alpha=0.85,
        edgecolors="black",
        linewidths=1.0,
        zorder=3
    )

    ax.plot(
        x_line,
        y_line,
        linestyle="--",
        linewidth=1.6,
        alpha=0.75,
        label="Linear trend"
    )

    # MAE无变化参考线
    ax.axhline(
        0.0,
        linestyle=":",
        linewidth=1.3,
        alpha=0.7
    )

    # 为每个点添加变量名称
    annotation_offsets = {
        "HUFL": (7, 7),
        "HULL": (7, 7),
        "MUFL": (7, -16),
        "MULL": (7, 7),
        "LUFL": (7, -16),
        "LULL": (7, -16)
    }

    for _, row in analysis_df.iterrows():
        covariate = row["Covariate"]

        offset = annotation_offsets.get(
            covariate,
            (7, 7)
        )

        ax.annotate(
            covariate,
            (
                row[
                    "OT Query -> Covariate Attention"
                ],
                row["MAE Degradation"]
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=11,
            fontweight="bold"
        )

    title = (
        "OT-to-Covariate Attention vs. MAE Degradation\n"
        f"Pearson r={pearson_r:.3f}, p={pearson_p:.3f}; "
        f"Spearman ρ={spearman_rho:.3f}, p={spearman_p:.3f}"
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=14
    )

    ax.set_xlabel(
        "Mean Attention from OT Query to Covariate Key",
        fontsize=12,
        fontweight="bold"
    )

    ax.set_ylabel(
        "MAE Degradation Relative to OT-only",
        fontsize=12,
        fontweight="bold"
    )

    ax.grid(
        True,
        linestyle=":",
        alpha=0.5
    )

    ax.legend(
        frameon=False,
        loc="best"
    )

    fig.text(
        0.5,
        0.015,
        (
            "Each point represents one independently trained "
            "single-covariate model (n=6)."
        ),
        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    # ========================================================
    # 6.3 保存结果
    # ========================================================
    png_path = os.path.join(
        FIGURE_DIR,
        "attention_vs_mae_degradation.png"
    )

    pdf_path = os.path.join(
        FIGURE_DIR,
        "attention_vs_mae_degradation.pdf"
    )

    csv_path = os.path.join(
        ATTENTION_DIR,
        "attention_vs_mae_degradation_data.csv"
    )

    json_path = os.path.join(
        ATTENTION_DIR,
        "attention_vs_mae_degradation_statistics.json"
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

    analysis_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    statistics = {
        "sample_size": int(
            len(analysis_df)
        ),
        "pearson_r": float(
            pearson_r
        ),
        "pearson_p_value": float(
            pearson_p
        ),
        "spearman_rho": float(
            spearman_rho
        ),
        "spearman_p_value": float(
            spearman_p
        ),
        "linear_slope": float(
            slope
        ),
        "linear_intercept": float(
            intercept
        ),
        "x_definition": (
            "Last-layer attention averaged over "
            "test samples and attention heads, "
            "from OT Query to Covariate Key."
        ),
        "y_definition": (
            "MAE(OT + covariate) - MAE(OT-only), "
            "measured on the original OT scale."
        ),
        "warning": (
            "Only six independently trained covariate models "
            "are available. Correlation estimates have very "
            "low statistical power and are descriptive only."
        )
    }

    save_json(
        statistics,
        json_path
    )

    # ========================================================
    # 6.4 终端输出
    # ========================================================
    print("\n" + "=" * 95)
    print(
        "OT→协变量Attention与MAE退化分析"
    )
    print("=" * 95)

    print(
        analysis_df[
            [
                "Covariate",
                "OT Query -> Covariate Attention",
                "MAE Degradation",
                "MAE Degradation (%)"
            ]
        ].to_string(
            index=False,
            formatters={
                "OT Query -> Covariate Attention": (
                    "{:.4f}".format
                ),
                "MAE Degradation": (
                    "{:+.6f}".format
                ),
                "MAE Degradation (%)": (
                    "{:+.2f}%".format
                )
            }
        )
    )

    print(
        f"\nPearson r = {pearson_r:.4f}, "
        f"p = {pearson_p:.4f}"
    )

    print(
        f"Spearman ρ = {spearman_rho:.4f}, "
        f"p = {spearman_p:.4f}"
    )

    print("\n✅ 分析完成")
    print(f"🖼️ PNG：{png_path}")
    print(f"📄 PDF：{pdf_path}")
    print(f"📊 数据表：{csv_path}")
    print(f"🧾 统计结果：{json_path}")

    print(
        "\n注意：样本数只有6个变量，"
        "该相关性分析只能作为描述性证据，"
        "不能据此建立因果关系。"
    )


if __name__ == "__main__":
    plot_attention_vs_degradation()