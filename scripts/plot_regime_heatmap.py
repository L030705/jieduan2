# scripts/plot_regime_heatmap.py

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

TABLE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "tables"
)

FIGURE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "figures"
)

NPZ_PATH = os.path.join(
    TABLE_DIR,
    "regime_gate_matrix_with_metadata.npz"
)


# ============================================================
# 1. 全局画图风格
# ============================================================
sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.4
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"


# 是否在主图中保留Non-Peak
# 当前Non-Peak覆盖100%测试集，等同于总体分布。
# True：完整展示全部有效工况
# False：论文主图中去掉这个冗余行
INCLUDE_NON_PEAK = True


def load_regime_matrix():
    """
    从eval_regime_analysis.py生成的NPZ文件中，
    同时读取矩阵、工况顺序和真实变量顺序。
    """
    if not os.path.exists(NPZ_PATH):
        raise FileNotFoundError(
            f"找不到带元数据的工况矩阵：{NPZ_PATH}\n"
            "请先运行新版 eval_regime_analysis.py。"
        )

    data = np.load(
        NPZ_PATH,
        allow_pickle=False
    )

    required_keys = {
        "matrix",
        "conditions",
        "variables"
    }

    missing_keys = required_keys - set(data.files)

    if missing_keys:
        raise KeyError(
            f"NPZ文件缺少字段：{sorted(missing_keys)}"
        )

    gate_matrix = np.asarray(
        data["matrix"],
        dtype=np.float64
    )

    conditions = [
        str(value)
        for value in data["conditions"].tolist()
    ]

    variables = [
        str(value)
        for value in data["variables"].tolist()
    ]

    if gate_matrix.ndim != 2:
        raise ValueError(
            "工况Gate矩阵必须是二维矩阵，"
            f"实际形状为：{gate_matrix.shape}"
        )

    expected_shape = (
        len(conditions),
        len(variables)
    )

    if gate_matrix.shape != expected_shape:
        raise ValueError(
            "矩阵形状与行列名称不匹配：\n"
            f"矩阵形状：{gate_matrix.shape}\n"
            f"工况数：{len(conditions)}\n"
            f"变量数：{len(variables)}"
        )

    if not np.all(np.isfinite(gate_matrix)):
        raise ValueError(
            "工况Gate矩阵中包含NaN或Inf。"
        )

    if "OT" not in variables:
        raise ValueError(
            f"真实变量顺序中找不到OT：{variables}"
        )

    return gate_matrix, conditions, variables


def optionally_remove_non_peak(
    gate_matrix,
    conditions
):
    """
    Non-Peak覆盖100%测试样本时，它本质上相当于全测试集均值。
    可以在论文主图中删除，但完整统计表仍保留。
    """
    if INCLUDE_NON_PEAK:
        return gate_matrix, conditions

    if "Non-Peak" not in conditions:
        return gate_matrix, conditions

    keep_indices = [
        index
        for index, condition in enumerate(conditions)
        if condition != "Non-Peak"
    ]

    filtered_matrix = gate_matrix[
        keep_indices,
        :
    ]

    filtered_conditions = [
        conditions[index]
        for index in keep_indices
    ]

    return filtered_matrix, filtered_conditions


def plot_condition_heatmap():
    print(
        "🎨 正在绘制工况—变量Dynamic Gate均值热力图……"
    )

    # ========================================================
    # 2. 加载矩阵及真实行列顺序
    # ========================================================
    try:
        gate_matrix, conditions, variables = (
            load_regime_matrix()
        )
    except (
        FileNotFoundError,
        KeyError,
        ValueError
    ) as error:
        print(f"❌ {error}")
        return

    gate_matrix, conditions = (
        optionally_remove_non_peak(
            gate_matrix,
            conditions
        )
    )

    print("\n✅ 工况矩阵加载成功")
    print(f"   矩阵形状：{gate_matrix.shape}")
    print(f"   工况顺序：{conditions}")
    print(f"   变量顺序：{variables}")

    # ========================================================
    # 3. 绘制热力图
    # ========================================================
    figure_width = max(
        9.5,
        len(variables) * 1.25
    )

    figure_height = max(
        5.5,
        len(conditions) * 0.9 + 1.8
    )

    fig, ax = plt.subplots(
        figsize=(
            figure_width,
            figure_height
        )
    )

    cmap = sns.color_palette(
        "YlGnBu",
        as_cmap=True
    )

    # 固定绝对色阶，便于不同图之间直接比较。
    # 当前数据范围约0.27～0.50，使用0.20～0.60不会截断。
    vmin = 0.20
    vmax = 0.60

    heatmap = sns.heatmap(
        gate_matrix,
        cmap=cmap,
        annot=True,
        fmt=".3f",
        annot_kws={
            "fontsize": 11
        },
        linewidths=1.5,
        linecolor="white",
        vmin=vmin,
        vmax=vmax,
        xticklabels=variables,
        yticklabels=conditions,
        cbar_kws={
            "label": "Mean Dynamic Gate Coefficient",
            "shrink": 0.85,
            "pad": 0.04
        },
        ax=ax
    )

    # ========================================================
    # 4. 图表格式
    # ========================================================
    ax.set_xticklabels(
        variables,
        rotation=0,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_yticklabels(
        conditions,
        rotation=0,
        fontsize=12
    )

    ax.set_xlabel(
        "Variables",
        fontsize=14,
        labelpad=10
    )

    ax.set_ylabel(
        "Operating Conditions",
        fontsize=14,
        labelpad=10
    )

    # 不使用Variable Importance：
    # Gate系数不等同于严格的变量重要性或因果贡献。
    ax.set_title(
        "Mean Dynamic Gate Allocation across Operating Conditions",
        fontsize=16,
        pad=18
    )

    # 设置Colorbar字体
    colorbar = heatmap.collections[0].colorbar

    colorbar.ax.tick_params(
        labelsize=11
    )

    colorbar.set_label(
        "Mean Dynamic Gate Coefficient",
        fontsize=12,
        fontweight="bold",
        labelpad=10
    )

    # ========================================================
    # 5. 保存
    # ========================================================
    os.makedirs(
        FIGURE_DIR,
        exist_ok=True
    )

    pdf_path = os.path.join(
        FIGURE_DIR,
        "regime_heatmap_final.pdf"
    )

    png_path = os.path.join(
        FIGURE_DIR,
        "regime_heatmap_final.png"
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

    print("\n✅ 工况热力图生成完成")
    print(f"📄 PDF：{pdf_path}")
    print(f"🖼️ PNG：{png_path}")

    try:
        plt.show()
    except Exception:
        pass
    finally:
        plt.close(fig)


if __name__ == "__main__":
    plot_condition_heatmap()