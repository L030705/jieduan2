# scripts/plot_gate_analysis.py

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

GATE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "attention_maps"
)

FIGURE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "figures"
)


# ============================================================
# 2. 全局学术画图风格
# ============================================================
sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.5
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 1.5


def load_gate_data_and_labels():
    """
    读取Dynamic Gate完整矩阵，以及eval_comparison2.py保存的真实变量顺序。
    """
    gate_path = os.path.join(
        GATE_DIR,
        "gate_weight_dynamic_full.npy"
    )

    order_path = os.path.join(
        GATE_DIR,
        "gate_feature_order.json"
    )

    if not os.path.exists(gate_path):
        raise FileNotFoundError(
            f"找不到Dynamic Gate矩阵：{gate_path}"
        )

    if not os.path.exists(order_path):
        raise FileNotFoundError(
            f"找不到Gate变量顺序文件：{order_path}\n"
            "请先运行新版eval_comparison2.py。"
        )

    dyn_matrix = np.load(gate_path)

    with open(order_path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if dyn_matrix.ndim != 2:
        raise ValueError(
            "Dynamic Gate矩阵必须是二维矩阵"
            f"[N_samples, N_variables]，实际形状为：{dyn_matrix.shape}"
        )

    if dyn_matrix.shape[1] != len(labels):
        raise ValueError(
            "Gate矩阵列数与变量标签数不一致：\n"
            f"Gate矩阵形状：{dyn_matrix.shape}\n"
            f"变量标签：{labels}"
        )

    if not np.all(np.isfinite(dyn_matrix)):
        raise ValueError(
            "Dynamic Gate矩阵中存在NaN或Inf，请先检查数据。"
        )

    print("✅ Dynamic Gate矩阵加载成功")
    print(f"   Shape：{dyn_matrix.shape}")
    print(f"   真实变量顺序：{labels}")

    return dyn_matrix, labels


def plot_dynamic_boxplot():
    print("🎨 正在绘制Dynamic Gate样本级分布箱线图……")

    # ========================================================
    # 3. 加载数据
    # ========================================================
    try:
        dyn_matrix, labels = load_gate_data_and_labels()
    except (FileNotFoundError, ValueError) as error:
        print(f"❌ {error}")
        return

    # ========================================================
    # 4. 基础统计
    # ========================================================
    mean_dyn = np.mean(
        dyn_matrix,
        axis=0
    )

    std_dyn = np.std(
        dyn_matrix,
        axis=0,
        ddof=0
    )

    global_mean = float(
        np.mean(dyn_matrix)
    )

    data_min = float(
        np.min(dyn_matrix)
    )

    data_max = float(
        np.max(dyn_matrix)
    )

    # Gate位于0～1之间，自动留出顶部标注空间
    y_min = max(
        0.0,
        data_min - 0.04
    )

    y_max = min(
        1.0,
        data_max + 0.08
    )

    annotation_y = y_max - 0.025

    # ========================================================
    # 5. 绘制箱线图
    # ========================================================
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    academic_color = "#aec7e8"

    sns.boxplot(
        data=dyn_matrix,
        ax=ax,
        color=academic_color,
        width=0.5,
        linewidth=2,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 6
        },
        showfliers=False,
        medianprops={
            "color": "#404040",
            "linewidth": 2
        },
        whiskerprops={
            "linewidth": 1.5
        },
        capprops={
            "linewidth": 1.5
        }
    )

    # ========================================================
    # 6. 全局均值参考线
    # ========================================================
    ax.axhline(
        global_mean,
        color="black",
        linestyle="--",
        linewidth=1.8,
        alpha=0.6,
        zorder=0
    )

    # 给参考线增加文字说明，避免论文读者不知道虚线含义
    ax.text(
        len(labels) - 0.55,
        global_mean + 0.006,
        f"Overall mean = {global_mean:.3f}",
        ha="right",
        va="bottom",
        fontsize=10,
        color="#333333"
    )

    # ========================================================
    # 7. 标准差标注
    # ========================================================
    for index, std_value in enumerate(std_dyn):
        ax.text(
            index,
            annotation_y,
            rf"$\sigma$={std_value:.3f}",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#333333"
        )

    # ========================================================
    # 8. 图表格式
    # ========================================================
    ax.set_ylim(
        y_min,
        y_max
    )

    ax.set_xticks(
        np.arange(len(labels))
    )

    ax.set_xticklabels(
        labels,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Dynamic Gate Weight",
        fontweight="bold",
        fontsize=14
    )

    ax.set_xlabel(
        "Variables",
        fontweight="bold",
        fontsize=14
    )

    ax.set_title(
        "Sample-wise Distribution of Dynamic Gate Weights",
        fontweight="bold",
        fontsize=16,
        pad=15
    )

    ax.tick_params(
        labelsize=13
    )

    sns.despine(
        trim=False,
        offset=5
    )

    # ========================================================
    # 9. 保存图表
    # ========================================================
    os.makedirs(
        FIGURE_DIR,
        exist_ok=True
    )

    pdf_path = os.path.join(
        FIGURE_DIR,
        "dynamic_gate_boxplot_final.pdf"
    )

    png_path = os.path.join(
        FIGURE_DIR,
        "dynamic_gate_boxplot_final.png"
    )

    plt.tight_layout()

    fig.savefig(
        pdf_path,
        format="pdf",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\n✅ Dynamic Gate箱线图生成完成")
    print(f"📄 PDF：{pdf_path}")
    print(f"🖼️ PNG：{png_path}")

    print("\n变量统计：")
    for variable, mean_value, std_value in zip(
        labels,
        mean_dyn,
        std_dyn
    ):
        print(
            f"  {variable:<5} "
            f"Mean={mean_value:.4f}, "
            f"Std={std_value:.4f}"
        )

    try:
        plt.show()
    except Exception:
        pass
    finally:
        plt.close(fig)


if __name__ == "__main__":
    plot_dynamic_boxplot()