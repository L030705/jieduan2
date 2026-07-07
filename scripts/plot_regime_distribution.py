# scripts/plot_regime_distribution.py

import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 0. 项目路径
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

REGIME_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "regime"
)

TABLE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "tables"
)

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

FEATURE_ORDER_PATH = os.path.join(
    GATE_DIR,
    "gate_feature_order.json"
)

CONDITION_ORDER_PATH = os.path.join(
    TABLE_DIR,
    "regime_condition_order.json"
)

FULL_GATE_PATH = os.path.join(
    GATE_DIR,
    "gate_weight_dynamic_full.npy"
)


# ============================================================
# 1. 绘图选项
# ============================================================

# True：保留Non-Peak完整结果
# False：论文主图中删除Non-Peak
# 当前Non-Peak覆盖100%测试样本，因此主图可设为False
INCLUDE_NON_PEAK = True

# 是否绘制全测试集Gate平均值参考线
SHOW_GLOBAL_MEAN = True


# ============================================================
# 2. 全局画图风格
# ============================================================
sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.3
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 1.2


# ============================================================
# 3. 工具函数
# ============================================================
def safe_regime_name(regime_name):
    """将工况名称转换为切片文件名。"""
    return (
        regime_name
        .replace(" ", "_")
        .replace("/", "_")
    )


def load_json_list(file_path, description):
    """读取JSON列表，并进行基础校验。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"找不到{description}：{file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        values = json.load(file)

    if not isinstance(values, list) or len(values) == 0:
        raise ValueError(
            f"{description}内容异常：{values}"
        )

    return values


def load_distribution_data():
    """
    加载真实变量顺序、真实工况顺序及各工况Gate切片，
    并转换为适合Seaborn绘图的Long Format。
    """
    if not os.path.exists(REGIME_DIR):
        raise FileNotFoundError(
            f"找不到工况切片目录：{REGIME_DIR}"
        )

    labels = load_json_list(
        FEATURE_ORDER_PATH,
        "Gate变量顺序文件"
    )

    conditions = load_json_list(
        CONDITION_ORDER_PATH,
        "工况顺序文件"
    )

    # Non-Peak覆盖整个测试集，论文主图中可选择删除
    if not INCLUDE_NON_PEAK:
        conditions = [
            condition
            for condition in conditions
            if condition != "Non-Peak"
        ]

    long_data_parts = []
    valid_conditions = []
    sample_counts = {}

    for condition in conditions:
        file_path = os.path.join(
            REGIME_DIR,
            f"{safe_regime_name(condition)}_gate.npy"
        )

        if not os.path.exists(file_path):
            print(
                f"⚠️ 缺失工况切片：{condition}，将跳过。"
            )
            continue

        matrix = np.load(file_path)

        if matrix.ndim != 2:
            print(
                f"⚠️ {condition}切片不是二维矩阵："
                f"{matrix.shape}，将跳过。"
            )
            continue

        if matrix.shape[1] != len(labels):
            print(
                f"⚠️ {condition}变量维度不一致：\n"
                f"   矩阵形状：{matrix.shape}\n"
                f"   标签数量：{len(labels)}\n"
                f"   标签顺序：{labels}"
            )
            continue

        if not np.all(np.isfinite(matrix)):
            print(
                f"⚠️ {condition}切片包含NaN或Inf，将跳过。"
            )
            continue

        sample_counts[condition] = matrix.shape[0]
        valid_conditions.append(condition)

        condition_df = pd.DataFrame(
            matrix,
            columns=labels
        )

        condition_df["Operating Condition"] = condition

        condition_long = condition_df.melt(
            id_vars="Operating Condition",
            value_vars=labels,
            var_name="Variable",
            value_name="Dynamic Gate Coefficient"
        )

        long_data_parts.append(condition_long)

    if not long_data_parts:
        raise RuntimeError(
            "没有成功加载任何有效工况切片。"
        )

    df_long = pd.concat(
        long_data_parts,
        ignore_index=True
    )

    return (
        df_long,
        labels,
        valid_conditions,
        sample_counts
    )


def load_global_gate_mean():
    """
    从完整测试集Gate矩阵计算全局平均值。

    不能直接对各工况切片合并后求均值，因为工况之间存在重叠，
    会导致部分样本被重复计算。
    """
    if not os.path.exists(FULL_GATE_PATH):
        return None

    full_matrix = np.load(FULL_GATE_PATH)

    if (
        full_matrix.ndim != 2
        or not np.all(np.isfinite(full_matrix))
    ):
        return None

    return float(np.mean(full_matrix))


# ============================================================
# 4. 主绘图函数
# ============================================================
def plot_regime_distributions():
    print(
        "🎨 正在绘制工况级Dynamic Gate分布箱线图……"
    )

    try:
        (
            df_long,
            labels,
            conditions,
            sample_counts
        ) = load_distribution_data()

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError
    ) as error:
        print(f"❌ {error}")
        return

    print("\n✅ 工况切片加载完成")
    print(f"   真实变量顺序：{labels}")
    print(f"   实际工况顺序：{conditions}")

    for condition in conditions:
        print(
            f"   {condition:<12}: "
            f"n={sample_counts[condition]}"
        )

    # ========================================================
    # 4.1 自动计算统一Y轴范围
    # ========================================================
    data_min = float(
        df_long["Dynamic Gate Coefficient"].min()
    )

    data_max = float(
        df_long["Dynamic Gate Coefficient"].max()
    )

    y_padding = max(
        0.03,
        (data_max - data_min) * 0.08
    )

    y_min = max(
        0.0,
        data_min - y_padding
    )

    y_max = min(
        1.0,
        data_max + y_padding
    )

    global_mean = load_global_gate_mean()

    # ========================================================
    # 4.2 分面箱线图
    # ========================================================
    academic_blue = "#9ecae1"

    g = sns.catplot(
        data=df_long,
        col="Operating Condition",
        col_order=conditions,
        col_wrap=4,

        x="Variable",
        order=labels,

        y="Dynamic Gate Coefficient",

        kind="box",
        color=academic_blue,

        sharex=True,
        sharey=True,

        height=4.0,
        aspect=1.18,

        width=0.60,
        linewidth=1.5,

        showfliers=False,
        showmeans=True,

        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 5
        },

        medianprops={
            "color": "#404040",
            "linewidth": 2
        },

        whiskerprops={
            "linewidth": 1.3
        },

        capprops={
            "linewidth": 1.3
        }
    )

    # ========================================================
    # 4.3 子图格式
    # ========================================================
    g.set(
        ylim=(y_min, y_max)
    )

    for axis_index, ax in enumerate(g.axes.flat):
        if axis_index >= len(conditions):
            ax.set_visible(False)
            continue

        condition = conditions[axis_index]
        count = sample_counts[condition]

        # 标题同时显示样本数
        ax.set_title(
            f"{condition} (n={count})",
            fontsize=14,
            fontweight="bold",
            pad=10
        )

        ax.set_xlabel("")

        ax.tick_params(
            axis="x",
            labelsize=10,
            rotation=0
        )

        ax.tick_params(
            axis="y",
            labelsize=10
        )

        # 使用真实全测试集平均值，而不是硬编码0.42
        if SHOW_GLOBAL_MEAN and global_mean is not None:
            ax.axhline(
                global_mean,
                color="#555555",
                linestyle="--",
                linewidth=1.2,
                alpha=0.55,
                zorder=0
            )

    g.set_ylabels(
        "Dynamic Gate Coefficient",
        weight="bold",
        fontsize=13
    )

    g.fig.suptitle(
        "Variable-level Dynamic Gate Distributions "
        "across Operating Conditions",
        fontsize=18,
        fontweight="bold",
        y=0.995
    )

    # 添加统一参考线说明
    if SHOW_GLOBAL_MEAN and global_mean is not None:
        g.fig.text(
            0.5,
            0.015,
            (
                f"Dashed line: overall test-set mean "
                f"gate coefficient = {global_mean:.3f}"
            ),
            ha="center",
            va="bottom",
            fontsize=10,
            color="#444444"
        )

    # ========================================================
    # 4.4 页面间距
    # ========================================================
    g.fig.subplots_adjust(
        top=0.89,
        bottom=0.10 if SHOW_GLOBAL_MEAN else 0.07,
        hspace=0.34,
        wspace=0.12
    )

    # ========================================================
    # 4.5 保存
    # ========================================================
    os.makedirs(
        FIGURE_DIR,
        exist_ok=True
    )

    pdf_path = os.path.join(
        FIGURE_DIR,
        "regime_distribution_box.pdf"
    )

    png_path = os.path.join(
        FIGURE_DIR,
        "regime_distribution_box.png"
    )

    g.savefig(
        pdf_path,
        format="pdf",
        dpi=300,
        bbox_inches="tight"
    )

    g.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\n✅ 工况分布箱线图生成完成")
    print(f"📄 PDF：{pdf_path}")
    print(f"🖼️ PNG：{png_path}")

    try:
        plt.show()
    except Exception:
        pass
    finally:
        plt.close(g.fig)


if __name__ == "__main__":
    plot_regime_distributions()