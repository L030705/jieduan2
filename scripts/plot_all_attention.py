# scripts/plot_all_attention.py
# Stage 2C：六个单协变量实验的Attention热力图
#
# 矩阵定义：
# 行 = Query variable
# 列 = Key variable
#
# 重点解释：
# OT所在行表示OT Query如何向各Key变量分配Attention。

import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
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

ATTENTION_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "attention_maps"
)


# ============================================================
# 1. 实验配置
# ============================================================
COVARIATES = [
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL"
]

TARGET = "OT"

# 六个实验都是2个变量Token。
# 每一行Attention总和为1，均匀分配基准为0.5。
UNIFORM_BASELINE = 0.5

# 固定绝对色阶，保证六张图可以直接比较。
VMIN = 0.0
VMAX = 1.0


# ============================================================
# 2. 全局画图风格
# ============================================================
sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.25
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"


# ============================================================
# 3. 文件读取工具
# ============================================================
def load_json(file_path):
    """
    读取JSON文件。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"找不到变量顺序文件：{file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def load_attention_result(experiment_name):
    """
    加载单个实验的二维平均Attention矩阵及真实变量顺序。

    返回
    ----
    attention_matrix:
        [Variables, Variables]

    feature_order:
        与矩阵行列完全一致的真实变量顺序。
    """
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

    attention_matrix = np.load(
        matrix_path,
        allow_pickle=False
    )

    feature_order = load_json(
        order_path
    )

    if not isinstance(feature_order, list):
        raise ValueError(
            f"{experiment_name}变量顺序不是列表："
            f"{feature_order}"
        )

    feature_order = [
        str(variable)
        for variable in feature_order
    ]

    if attention_matrix.ndim != 2:
        raise ValueError(
            f"{experiment_name}的mean矩阵必须是二维，"
            f"实际形状：{attention_matrix.shape}"
        )

    expected_shape = (
        len(feature_order),
        len(feature_order)
    )

    if attention_matrix.shape != expected_shape:
        raise ValueError(
            f"{experiment_name}矩阵形状与变量顺序不一致：\n"
            f"矩阵形状：{attention_matrix.shape}\n"
            f"变量顺序：{feature_order}"
        )

    if len(feature_order) != 2:
        raise ValueError(
            f"{experiment_name}不是单协变量实验：\n"
            f"真实变量顺序：{feature_order}"
        )

    if TARGET not in feature_order:
        raise ValueError(
            f"{experiment_name}真实变量顺序中没有OT："
            f"{feature_order}"
        )

    if not np.all(
        np.isfinite(attention_matrix)
    ):
        raise ValueError(
            f"{experiment_name}矩阵包含NaN或Inf。"
        )

    # 每个Query对所有Key的Attention之和应为1。
    row_sums = np.sum(
        attention_matrix,
        axis=1
    )

    maximum_row_sum_error = float(
        np.max(
            np.abs(row_sums - 1.0)
        )
    )

    if maximum_row_sum_error > 1e-4:
        raise ValueError(
            f"{experiment_name}Attention行和异常：\n"
            f"行和：{row_sums}\n"
            f"最大误差：{maximum_row_sum_error}"
        )

    return (
        attention_matrix.astype(np.float64),
        feature_order,
        maximum_row_sum_error
    )


# ============================================================
# 4. 标注颜色调整
# ============================================================
def adjust_annotation_colors(
    axis,
    attention_matrix
):
    """
    根据单元格深浅调整数值文字颜色，提高可读性。
    """
    flattened_values = attention_matrix.flatten()

    for text_object, value in zip(
        axis.texts,
        flattened_values
    ):
        # 深色区域使用白字，浅色区域使用黑字。
        if value >= 0.55:
            text_object.set_color("white")
        else:
            text_object.set_color("black")

        text_object.set_fontweight("bold")


# ============================================================
# 5. 主绘图函数
# ============================================================
def plot_6_panel_heatmap():
    print(
        "🎨 正在绘制六个单协变量实验的"
        "最后一层平均Attention热力图……"
    )

    os.makedirs(
        ATTENTION_DIR,
        exist_ok=True
    )

    loaded_results = []
    summary_rows = []

    # ========================================================
    # 5.1 先完整加载和校验全部实验
    # ========================================================
    for covariate in COVARIATES:
        experiment_name = (
            f"OT_{covariate}"
        )

        try:
            (
                attention_matrix,
                feature_order,
                row_sum_error
            ) = load_attention_result(
                experiment_name
            )

        except (
            FileNotFoundError,
            ValueError
        ) as error:
            print(f"❌ {error}")
            return

        expected_order = [
            covariate,
            TARGET
        ]

        if feature_order != expected_order:
            raise RuntimeError(
                f"{experiment_name}真实输入顺序异常：\n"
                f"期望：{expected_order}\n"
                f"实际：{feature_order}"
            )

        target_index = feature_order.index(
            TARGET
        )

        covariate_index = feature_order.index(
            covariate
        )

        # 行=Query，列=Key
        cov_query_to_cov = float(
            attention_matrix[
                covariate_index,
                covariate_index
            ]
        )

        cov_query_to_ot = float(
            attention_matrix[
                covariate_index,
                target_index
            ]
        )

        ot_query_to_cov = float(
            attention_matrix[
                target_index,
                covariate_index
            ]
        )

        ot_query_to_ot = float(
            attention_matrix[
                target_index,
                target_index
            ]
        )

        loaded_results.append({
            "experiment_name": experiment_name,
            "covariate": covariate,
            "attention_matrix": attention_matrix,
            "feature_order": feature_order,
            "target_index": target_index
        })

        summary_rows.append({
            "Experiment": experiment_name,
            "Covariate": covariate,
            "Feature Order": "+".join(
                feature_order
            ),

            "Cov Query -> Cov Key": (
                cov_query_to_cov
            ),

            "Cov Query -> OT Key": (
                cov_query_to_ot
            ),

            "OT Query -> Cov Key": (
                ot_query_to_cov
            ),

            "OT Query -> OT Key": (
                ot_query_to_ot
            ),

            # 两Token情况下，均匀分配基准为0.5。
            "OT->Cov Minus Uniform(0.5)": (
                ot_query_to_cov
                - UNIFORM_BASELINE
            ),

            "OT->OT Minus Uniform(0.5)": (
                ot_query_to_ot
                - UNIFORM_BASELINE
            ),

            "Maximum Row Sum Error": (
                row_sum_error
            )
        })

        print(
            f"✅ {experiment_name} | "
            f"真实顺序={feature_order} | "
            f"OT→{covariate}="
            f"{ot_query_to_cov:.4f} | "
            f"OT→OT="
            f"{ot_query_to_ot:.4f}"
        )

    # ========================================================
    # 5.2 创建2×3热力图
    # ========================================================
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 10)
    )

    axes = axes.flatten()

    cmap = sns.color_palette(
        "mako_r",
        as_cmap=True
    )

    for panel_index, result in enumerate(
        loaded_results
    ):
        axis = axes[panel_index]

        attention_matrix = result[
            "attention_matrix"
        ]

        feature_order = result[
            "feature_order"
        ]

        target_index = result[
            "target_index"
        ]

        covariate = result[
            "covariate"
        ]

        sns.heatmap(
            attention_matrix,
            ax=axis,
            cmap=cmap,
            annot=True,
            fmt=".4f",

            annot_kws={
                "fontsize": 14,
                "fontweight": "bold"
            },

            xticklabels=feature_order,
            yticklabels=feature_order,

            vmin=VMIN,
            vmax=VMAX,

            cbar=False,
            square=True,

            linewidths=2.0,
            linecolor="white"
        )

        adjust_annotation_colors(
            axis,
            attention_matrix
        )

        axis.set_title(
            f"OT + {covariate}",
            fontsize=15,
            fontweight="bold",
            pad=12
        )

        axis.set_xticklabels(
            feature_order,
            rotation=0,
            fontsize=12,
            fontweight="bold"
        )

        axis.set_yticklabels(
            feature_order,
            rotation=0,
            fontsize=12,
            fontweight="bold"
        )

        # 用矩形框突出OT Query所在行。
        axis.add_patch(
            Rectangle(
                (0, target_index),
                width=len(feature_order),
                height=1,
                fill=False,
                edgecolor="black",
                linewidth=2.2
            )
        )

        if panel_index >= 3:
            axis.set_xlabel(
                "Key Variable",
                fontsize=13,
                fontweight="bold",
                labelpad=8
            )
        else:
            axis.set_xlabel("")

        if panel_index % 3 == 0:
            axis.set_ylabel(
                "Query Variable",
                fontsize=13,
                fontweight="bold",
                labelpad=8
            )
        else:
            axis.set_ylabel("")

    # ========================================================
    # 5.3 添加统一Colorbar
    # ========================================================
    normalization = Normalize(
        vmin=VMIN,
        vmax=VMAX
    )

    scalar_mappable = ScalarMappable(
        norm=normalization,
        cmap=cmap
    )

    scalar_mappable.set_array([])

    colorbar = fig.colorbar(
        scalar_mappable,
        ax=axes.tolist(),
        fraction=0.025,
        pad=0.025,
        shrink=0.88
    )

    colorbar.set_label(
        "Mean Attention Weight",
        fontsize=13,
        fontweight="bold",
        labelpad=10
    )

    colorbar.ax.tick_params(
        labelsize=11
    )

    # ========================================================
    # 5.4 总标题和说明
    # ========================================================
    fig.suptitle(
        (
            "Last-layer Mean Attention "
            "for Single-covariate Experiments"
        ),
        fontsize=19,
        fontweight="bold",
        y=0.98
    )

    fig.text(
        0.5,
        0.025,
        (
            "Rows denote Query variables and columns denote "
            "Key variables. Black boxes highlight the OT Query row."
        ),
        ha="center",
        va="center",
        fontsize=11
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.90,
        top=0.90,
        bottom=0.09,
        hspace=0.32,
        wspace=0.22
    )

    # ========================================================
    # 5.5 保存热力图
    # ========================================================
    png_path = os.path.join(
        ATTENTION_DIR,
        "Attention_6_Panel_Comparison.png"
    )

    pdf_path = os.path.join(
        ATTENTION_DIR,
        "Attention_6_Panel_Comparison.pdf"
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

    # ========================================================
    # 5.6 保存OT Query汇总表
    # ========================================================
    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = os.path.join(
        ATTENTION_DIR,
        "single_covariate_attention_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 单独保存按照OT→协变量Attention排序的表。
    ranking_df = summary_df.sort_values(
        by="OT Query -> Cov Key",
        ascending=False
    )

    ranking_path = os.path.join(
        ATTENTION_DIR,
        "single_covariate_ot_query_ranking.csv"
    )

    ranking_df.to_csv(
        ranking_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 5.7 终端输出
    # ========================================================
    print("\n" + "=" * 100)
    print("单协变量Attention汇总")
    print("=" * 100)

    print_columns = [
        "Covariate",
        "OT Query -> Cov Key",
        "OT Query -> OT Key",
        "OT->Cov Minus Uniform(0.5)"
    ]

    print(
        ranking_df[
            print_columns
        ].to_string(
            index=False,
            formatters={
                "OT Query -> Cov Key": (
                    "{:.4f}".format
                ),
                "OT Query -> OT Key": (
                    "{:.4f}".format
                ),
                "OT->Cov Minus Uniform(0.5)": (
                    "{:+.4f}".format
                )
            }
        )
    )

    print("\n✅ 六面板Attention热力图生成完成")
    print(f"🖼️ PNG：{png_path}")
    print(f"📄 PDF：{pdf_path}")
    print(f"📊 完整汇总表：{summary_path}")
    print(f"📊 OT Query排序表：{ranking_path}")

    print(
        "\n注意：Attention权重表示模型内部的信息路由，"
        "不是因果贡献或变量重要性的直接证明。"
    )


if __name__ == "__main__":
    plot_6_panel_heatmap()