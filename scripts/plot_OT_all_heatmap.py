# scripts/plot_OT_all_heatmap.py
# Stage 2C：OT_all全变量模型7×7 Attention热力图
#
# 矩阵含义：
#   行 = Query Variable
#   列 = Key Variable
#
# 重点分析：
#   OT作为Query时，对OT自身和六个协变量的Attention分配。

from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle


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


# ============================================================
# 1. 文件路径
# ============================================================
EXPERIMENT_NAME = "OT_all"
TARGET = "OT"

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

os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)

MATRIX_PATH = os.path.join(
    ATTENTION_DIR,
    "OT_all_mean.npy"
)

FEATURE_ORDER_PATH = os.path.join(
    ATTENTION_DIR,
    "OT_all_feature_order.json"
)

METADATA_PATH = os.path.join(
    ATTENTION_DIR,
    "OT_all_metadata.json"
)

PNG_PATH = os.path.join(
    FIGURE_DIR,
    "OT_all_7x7_attention_heatmap.png"
)

PDF_PATH = os.path.join(
    FIGURE_DIR,
    "OT_all_7x7_attention_heatmap.pdf"
)

OT_QUERY_SUMMARY_PATH = os.path.join(
    ATTENTION_DIR,
    "OT_all_ot_query_ranking.csv"
)

FULL_MATRIX_CSV_PATH = os.path.join(
    ATTENTION_DIR,
    "OT_all_attention_matrix.csv"
)


# ============================================================
# 2. 基础配置
# ============================================================
EXPECTED_VARIABLES = {
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL",
    "OT"
}

ROW_SUM_TOLERANCE = 1e-4


# ============================================================
# 3. JSON工具
# ============================================================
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


# ============================================================
# 4. 加载并校验Attention
# ============================================================
def load_and_validate_attention():
    """
    加载7×7平均Attention矩阵及真实变量顺序。

    Returns
    -------
    matrix:
        [7, 7]平均Attention矩阵。

    feature_order:
        与矩阵行列完全一致的真实变量顺序。

    target_idx:
        OT在矩阵中的真实位置。

    max_row_sum_error:
        Attention行和距离1的最大误差。
    """
    if not os.path.exists(MATRIX_PATH):
        raise FileNotFoundError(
            "找不到OT_all Attention矩阵：\n"
            f"{MATRIX_PATH}\n\n"
            "请先运行extract_ot_all_attention.py。"
        )

    matrix = np.load(
        MATRIX_PATH,
        allow_pickle=False
    )

    feature_order = load_json(
        FEATURE_ORDER_PATH
    )

    if not isinstance(feature_order, list):
        raise ValueError(
            "OT_all_feature_order.json必须保存为变量列表，"
            f"实际内容：{feature_order}"
        )

    feature_order = [
        str(variable)
        for variable in feature_order
    ]

    if len(feature_order) != 7:
        raise ValueError(
            "OT_all必须包含7个变量：\n"
            f"实际变量顺序：{feature_order}"
        )

    if len(set(feature_order)) != 7:
        raise ValueError(
            "变量顺序中存在重复变量：\n"
            f"{feature_order}"
        )

    if set(feature_order) != EXPECTED_VARIABLES:
        missing_variables = (
            EXPECTED_VARIABLES
            - set(feature_order)
        )

        unexpected_variables = (
            set(feature_order)
            - EXPECTED_VARIABLES
        )

        raise ValueError(
            "OT_all变量集合异常：\n"
            f"实际顺序：{feature_order}\n"
            f"缺少变量：{sorted(missing_variables)}\n"
            f"额外变量：{sorted(unexpected_variables)}"
        )

    if matrix.ndim != 2:
        raise ValueError(
            "OT_all_mean.npy必须为二维矩阵，"
            f"实际形状：{matrix.shape}"
        )

    expected_shape = (
        len(feature_order),
        len(feature_order)
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            "Attention矩阵形状与变量数量不一致：\n"
            f"矩阵形状：{matrix.shape}\n"
            f"变量顺序：{feature_order}"
        )

    if not np.all(
        np.isfinite(matrix)
    ):
        raise ValueError(
            "Attention矩阵中包含NaN或Inf。"
        )

    if np.any(matrix < -1e-7):
        raise ValueError(
            "Attention矩阵中出现明显负值。"
        )

    if np.any(matrix > 1.0 + 1e-7):
        raise ValueError(
            "Attention矩阵中出现大于1的值。"
        )

    row_sums = np.sum(
        matrix,
        axis=1
    )

    max_row_sum_error = float(
        np.max(
            np.abs(
                row_sums - 1.0
            )
        )
    )

    if max_row_sum_error > ROW_SUM_TOLERANCE:
        raise ValueError(
            "Attention矩阵行和异常：\n"
            f"各行之和：{row_sums}\n"
            f"最大误差：{max_row_sum_error:.6e}"
        )

    target_idx = feature_order.index(
        TARGET
    )

    # 如果存在元数据，再进行一次交叉验证
    if os.path.exists(METADATA_PATH):
        metadata = load_json(
            METADATA_PATH
        )

        metadata_order = metadata.get(
            "actual_input_order"
        )

        if (
            metadata_order is not None
            and list(metadata_order) != feature_order
        ):
            raise ValueError(
                "变量顺序文件与Attention元数据不一致：\n"
                f"feature_order：{feature_order}\n"
                f"metadata：{metadata_order}"
            )

        metadata_target_idx = metadata.get(
            "target_idx"
        )

        if (
            metadata_target_idx is not None
            and int(metadata_target_idx) != target_idx
        ):
            raise ValueError(
                "OT索引与Attention元数据不一致：\n"
                f"当前索引：{target_idx}\n"
                f"元数据索引：{metadata_target_idx}"
            )

    return (
        matrix.astype(np.float64),
        feature_order,
        target_idx,
        row_sums,
        max_row_sum_error
    )


# ============================================================
# 5. 确定热力图色阶
# ============================================================
def calculate_vmax(matrix):
    """
    根据当前7变量Attention矩阵的最大值确定色阶上限。

    不固定为0~1，否则7变量模型中的权重颜色会过于接近。
    色阶向上取整到0.05，并至少保留到0.25。
    """
    matrix_max = float(
        np.max(matrix)
    )

    rounded_max = float(
        np.ceil(
            matrix_max / 0.05
        ) * 0.05
    )

    return min(
        1.0,
        max(
            0.25,
            rounded_max
        )
    )


# ============================================================
# 6. 数字颜色调整
# ============================================================
def adjust_annotation_colors(
    axis,
    matrix,
    vmax
):
    """
    根据单元格颜色深浅调整数字颜色。
    """
    flattened_values = matrix.flatten()

    for text_object, value in zip(
        axis.texts,
        flattened_values
    ):
        normalized_value = (
            value / vmax
            if vmax > 0
            else 0.0
        )

        if normalized_value >= 0.55:
            text_object.set_color(
                "white"
            )
        else:
            text_object.set_color(
                "black"
            )

        text_object.set_fontweight(
            "bold"
        )


# ============================================================
# 7. 主绘图流程
# ============================================================
def plot_ot_all_heatmap():
    print(
        "🎨 正在绘制OT_all全变量7×7 Attention热力图……"
    )

    try:
        (
            matrix,
            feature_order,
            target_idx,
            row_sums,
            max_row_sum_error
        ) = load_and_validate_attention()

    except (
        FileNotFoundError,
        ValueError
    ) as error:
        print(f"❌ {error}")
        return

    number_of_variables = len(
        feature_order
    )

    uniform_baseline = (
        1.0 / number_of_variables
    )

    vmax = calculate_vmax(
        matrix
    )

    print("\n✅ Attention数据校验通过")
    print(f"矩阵形状：{matrix.shape}")
    print(f"真实变量顺序：{feature_order}")
    print(f"OT真实索引：{target_idx}")
    print(f"各行Attention之和：{row_sums}")
    print(
        "最大行和误差："
        f"{max_row_sum_error:.3e}"
    )
    print(
        "7变量均匀分配基准："
        f"{uniform_baseline:.6f}"
    )
    print(
        f"热力图色阶范围：0 ~ {vmax:.2f}"
    )

    # ========================================================
    # 7.1 保存完整Attention矩阵CSV
    # ========================================================
    matrix_df = pd.DataFrame(
        matrix,
        index=feature_order,
        columns=feature_order
    )

    matrix_df.index.name = (
        "Query Variable"
    )

    matrix_df.to_csv(
        FULL_MATRIX_CSV_PATH,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 7.2 绘图风格
    # ========================================================
    sns.set_theme(
        style="white",
        context="paper",
        font_scale=1.25
    )

    plt.rcParams[
        "font.family"
    ] = "sans-serif"

    plt.rcParams[
        "axes.titleweight"
    ] = "bold"

    plt.rcParams[
        "axes.labelweight"
    ] = "bold"

    fig, axis = plt.subplots(
        figsize=(10.5, 8.6)
    )

    cmap = sns.color_palette(
        "YlGnBu",
        as_cmap=True
    )

    heatmap = sns.heatmap(
        matrix,
        ax=axis,

        cmap=cmap,
        annot=True,
        fmt=".3f",

        xticklabels=feature_order,
        yticklabels=feature_order,

        vmin=0.0,
        vmax=vmax,

        square=True,

        linewidths=1.3,
        linecolor="white",

        annot_kws={
            "fontsize": 11,
            "fontweight": "bold"
        },

        cbar_kws={
            "label": (
                "Mean Attention Weight"
            ),
            "shrink": 0.84,
            "pad": 0.025
        }
    )

    adjust_annotation_colors(
        axis=axis,
        matrix=matrix,
        vmax=vmax
    )

    # ========================================================
    # 7.3 突出OT Query所在行
    # ========================================================
    axis.add_patch(
        Rectangle(
            xy=(0, target_idx),
            width=number_of_variables,
            height=1,
            fill=False,
            edgecolor="black",
            linewidth=2.8
        )
    )

    axis.set_title(
        (
            "Last-layer Mean Attention "
            "in the Full Multivariate Model"
        ),
        fontsize=17,
        fontweight="bold",
        pad=17
    )

    axis.set_xlabel(
        "Key Variable",
        fontsize=14,
        fontweight="bold",
        labelpad=10
    )

    axis.set_ylabel(
        "Query Variable",
        fontsize=14,
        fontweight="bold",
        labelpad=10
    )

    axis.set_xticklabels(
        feature_order,
        rotation=0,
        fontsize=11,
        fontweight="bold"
    )

    axis.set_yticklabels(
        feature_order,
        rotation=0,
        fontsize=11,
        fontweight="bold"
    )

    colorbar = heatmap.collections[
        0
    ].colorbar

    colorbar.set_label(
        "Mean Attention Weight",
        fontsize=12,
        fontweight="bold",
        labelpad=10
    )

    colorbar.ax.tick_params(
        labelsize=10
    )

    fig.text(
        0.5,
        0.025,
        (
            "Rows denote Query variables and columns denote "
            "Key variables. The black box highlights the OT "
            f"Query row. Uniform reference = 1/7 = "
            f"{uniform_baseline:.3f}."
        ),
        ha="center",
        va="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[
            0,
            0.055,
            1,
            1
        ]
    )

    # ========================================================
    # 7.4 保存图片
    # ========================================================
    fig.savefig(
        PNG_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        PDF_PATH,
        format="pdf",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ========================================================
    # 7.5 OT Query行统计
    # ========================================================
    # 行=Query，列=Key
    ot_query_attention = matrix[
        target_idx,
        :
    ]

    ot_query_summary = pd.DataFrame({
        "Key Variable": (
            feature_order
        ),

        "Attention from OT Query": (
            ot_query_attention
        ),

        "Uniform Baseline (1/7)": (
            uniform_baseline
        ),

        "Difference from Uniform": (
            ot_query_attention
            - uniform_baseline
        ),

        "Above Uniform": (
            ot_query_attention
            > uniform_baseline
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

    ot_query_summary = ot_query_summary[
        [
            "Rank",
            "Key Variable",
            "Attention from OT Query",
            "Uniform Baseline (1/7)",
            "Difference from Uniform",
            "Above Uniform"
        ]
    ]

    ot_query_summary.to_csv(
        OT_QUERY_SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 7.6 终端输出
    # ========================================================
    print("\n" + "=" * 90)
    print("OT Query Attention Distribution")
    print("=" * 90)

    print(
        ot_query_summary.to_string(
            index=False,
            formatters={
                "Attention from OT Query": (
                    "{:.4f}".format
                ),

                "Uniform Baseline (1/7)": (
                    "{:.4f}".format
                ),

                "Difference from Uniform": (
                    "{:+.4f}".format
                )
            }
        )
    )

    print("\n✅ OT_all 7×7热力图绘制完成")

    print(
        f"🖼️ PNG：{PNG_PATH}"
    )

    print(
        f"📄 PDF：{PDF_PATH}"
    )

    print(
        f"📊 完整矩阵CSV：{FULL_MATRIX_CSV_PATH}"
    )

    print(
        f"📊 OT Query排名表：{OT_QUERY_SUMMARY_PATH}"
    )

    print(
        "\n注意：7变量模型的均匀Attention基准为1/7，"
        "而单协变量模型的均匀基准为1/2。"
    )

    print(
        "因此不能直接根据绝对数值或颜色深浅，"
        "比较2×2和7×7热力图。"
    )

    print(
        "Attention表示模型内部的信息路由比例，"
        "不能直接解释为变量贡献、因果效应或负迁移强度。"
    )


# ============================================================
# 8. 程序入口
# ============================================================
if __name__ == "__main__":
    plot_ot_all_heatmap()