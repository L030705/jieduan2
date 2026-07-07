# scripts/regime_significance_test.py

import os
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import fdrcorrection


# ============================================================
# 1. 项目路径与配置
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

REGIME_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "regime"
)

GATE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "attention_maps"
)

SAVE_DIR = os.path.join(
    PROJECT_ROOT,
    "analysis_results",
    "statistics"
)

FEATURE_ORDER_PATH = os.path.join(
    GATE_DIR,
    "gate_feature_order.json"
)

os.makedirs(SAVE_DIR, exist_ok=True)


# 与Stage1和当前工况分析保持一致
COMPARISONS = [
    ("Weekday", "Weekend"),
    ("Pure Normal", "Holiday"),
    ("Pure Normal", "Ramp")
]

ALPHA = 0.05

# 显著且|RBC|达到该值，才视为具有一定实际效应
MEANINGFUL_EFFECT_THRESHOLD = 0.10

# 与eval_regime_analysis.py保持一致
STD_DDOF = 0


# ============================================================
# 2. 工具函数
# ============================================================
def safe_regime_name(regime_name):
    """将工况名称转换为安全文件名。"""
    return (
        regime_name
        .replace(" ", "_")
        .replace("/", "_")
    )


def get_regime_path(regime_name):
    """获取某工况Gate切片的完整路径。"""
    return os.path.join(
        REGIME_DIR,
        f"{safe_regime_name(regime_name)}_gate.npy"
    )


def load_feature_order():
    """
    从eval_comparison2.py生成的JSON文件中，
    读取Gate矩阵的真实变量顺序。
    """
    if not os.path.exists(FEATURE_ORDER_PATH):
        raise FileNotFoundError(
            f"找不到Gate变量顺序文件：{FEATURE_ORDER_PATH}\n"
            "请先运行新版eval_comparison2.py。"
        )

    with open(
        FEATURE_ORDER_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        labels = json.load(file)

    if not isinstance(labels, list) or len(labels) == 0:
        raise ValueError(
            f"Gate变量顺序内容异常：{labels}"
        )

    if len(set(labels)) != len(labels):
        raise ValueError(
            f"Gate变量名称存在重复：{labels}"
        )

    if "OT" not in labels:
        raise ValueError(
            f"真实变量顺序中找不到OT：{labels}"
        )

    return labels


def clean_finite_values(data):
    """
    删除NaN和正负无穷值，返回一维浮点数组。
    """
    data = np.asarray(
        data,
        dtype=np.float64
    ).reshape(-1)

    return data[
        np.isfinite(data)
    ]


def interpret_effect_size(effect_size):
    """
    Rank-biserial correlation效应量等级。

    该等级仅用于辅助解释：
    |RBC| < 0.10：可忽略
    0.10 <= |RBC| < 0.30：小效应
    0.30 <= |RBC| < 0.50：中等效应
    |RBC| >= 0.50：大效应
    """
    abs_effect = abs(effect_size)

    if abs_effect < 0.10:
        return "Negligible"
    elif abs_effect < 0.30:
        return "Small"
    elif abs_effect < 0.50:
        return "Moderate"
    else:
        return "Large"


def significance_stars(adjusted_p):
    """根据BH校正后的p值生成显著性星号。"""
    if adjusted_p < 0.001:
        return "***"
    elif adjusted_p < 0.01:
        return "**"
    elif adjusted_p < 0.05:
        return "*"

    return ""


def get_rbc_direction(effect_size, tolerance=1e-12):
    """
    根据RBC的正负确定方向。

    RBC > 0：Condition A整体倾向于高于B
    RBC < 0：Condition A整体倾向于低于B
    """
    if abs(effect_size) <= tolerance:
        return "A ≈ B"
    elif effect_size > 0:
        return "A > B"
    else:
        return "A < B"


def validate_gate_matrix(
    matrix,
    condition_name,
    labels
):
    """
    校验工况Gate切片是否为合法的[N, C]矩阵。
    """
    if matrix.ndim != 2:
        raise ValueError(
            f"{condition_name}的Gate切片不是二维矩阵："
            f"{matrix.shape}"
        )

    if matrix.shape[1] != len(labels):
        raise ValueError(
            f"{condition_name}的Gate变量维度异常：\n"
            f"矩阵形状：{matrix.shape}\n"
            f"期望变量数量：{len(labels)}\n"
            f"真实变量顺序：{labels}"
        )

    if matrix.shape[0] == 0:
        raise ValueError(
            f"{condition_name}的Gate切片没有样本。"
        )


# ============================================================
# 3. 主检验流程
# ============================================================
def run_significance_test():
    print(
        "🔬 正在启动工况差异显著性检验："
        "Mann–Whitney U + BH-FDR Correction"
    )

    if not os.path.exists(REGIME_DIR):
        print(
            f"❌ 找不到工况切片目录：{REGIME_DIR}"
        )
        print(
            "请先运行新版eval_regime_analysis.py。"
        )
        return

    try:
        labels = load_feature_order()
    except (FileNotFoundError, ValueError) as error:
        print(f"❌ {error}")
        return

    print("\n✅ 已读取Gate真实变量顺序：")
    print(labels)

    results = []
    p_values_pool = []

    # ========================================================
    # 3.1 遍历工况对照
    # ========================================================
    for condition_a, condition_b in COMPARISONS:
        path_a = get_regime_path(condition_a)
        path_b = get_regime_path(condition_b)

        if not os.path.exists(path_a):
            print(
                f"⚠️ 缺失工况切片：{path_a}"
            )
            continue

        if not os.path.exists(path_b):
            print(
                f"⚠️ 缺失工况切片：{path_b}"
            )
            continue

        matrix_a = np.load(
            path_a,
            allow_pickle=False
        )

        matrix_b = np.load(
            path_b,
            allow_pickle=False
        )

        try:
            validate_gate_matrix(
                matrix_a,
                condition_a,
                labels
            )

            validate_gate_matrix(
                matrix_b,
                condition_b,
                labels
            )

        except ValueError as error:
            print(f"⚠️ {error}")
            print("该组比较将被跳过。")
            continue

        print(
            f"\n正在比较：{condition_a} vs {condition_b}"
        )
        print(
            f"原始样本数："
            f"{matrix_a.shape[0]} vs {matrix_b.shape[0]}"
        )

        # ====================================================
        # 3.2 对每个变量分别检验
        # ====================================================
        for variable_index, variable_name in enumerate(labels):
            data_a = clean_finite_values(
                matrix_a[:, variable_index]
            )

            data_b = clean_finite_values(
                matrix_b[:, variable_index]
            )

            n_a = len(data_a)
            n_b = len(data_b)

            if n_a == 0 or n_b == 0:
                print(
                    f"  ⚠️ {variable_name}没有足够的有效数据，"
                    "跳过该变量。"
                )
                continue

            mean_a = float(
                np.mean(data_a)
            )

            mean_b = float(
                np.mean(data_b)
            )

            median_a = float(
                np.median(data_a)
            )

            median_b = float(
                np.median(data_b)
            )

            std_a = float(
                np.std(
                    data_a,
                    ddof=STD_DDOF
                )
            )

            std_b = float(
                np.std(
                    data_b,
                    ddof=STD_DDOF
                )
            )

            # Mann–Whitney U双侧检验
            try:
                u_statistic, raw_p_value = mannwhitneyu(
                    data_a,
                    data_b,
                    alternative="two-sided",
                    method="auto"
                )
            except ValueError as error:
                print(
                    f"  ⚠️ {variable_name}检验失败：{error}"
                )
                continue

            # Rank-biserial correlation
            #
            # 正值：Condition A整体倾向于高于B
            # 负值：Condition A整体倾向于低于B
            effect_size = (
                2.0 * float(u_statistic)
                / (n_a * n_b)
            ) - 1.0

            result = {
                "Comparison": (
                    f"{condition_a} vs {condition_b}"
                ),
                "Condition A": condition_a,
                "Condition B": condition_b,
                "Variable": variable_name,

                "N A": n_a,
                "N B": n_b,

                "Mean A": mean_a,
                "Mean B": mean_b,
                "Mean Difference (A-B)": (
                    mean_a - mean_b
                ),

                "Median A": median_a,
                "Median B": median_b,
                "Median Difference (A-B)": (
                    median_a - median_b
                ),

                "Std A": std_a,
                "Std B": std_b,

                "U Statistic": float(u_statistic),
                "Raw p-value": float(raw_p_value),

                "Effect size (RBC)": float(effect_size),
                "Effect magnitude": interpret_effect_size(
                    effect_size
                ),
                "Direction": get_rbc_direction(
                    effect_size
                )
            }

            results.append(result)
            p_values_pool.append(
                float(raw_p_value)
            )

    if not results:
        print(
            "\n❌ 没有完成任何有效检验。"
        )
        return

    # ========================================================
    # 4. BH-FDR多重检验校正
    # ========================================================
    rejected, adjusted_p_values = fdrcorrection(
        p_values_pool,
        alpha=ALPHA,
        method="indep"
    )

    for index, result in enumerate(results):
        adjusted_p = float(
            adjusted_p_values[index]
        )

        reject_h0 = bool(
            rejected[index]
        )

        meaningful_effect = (
            reject_h0
            and abs(
                result["Effect size (RBC)"]
            ) >= MEANINGFUL_EFFECT_THRESHOLD
        )

        result["Adjusted p-value"] = adjusted_p
        result["Reject H0"] = reject_h0
        result["Significance"] = significance_stars(
            adjusted_p
        )
        result["Meaningful effect"] = bool(
            meaningful_effect
        )

    # ========================================================
    # 5. 整理结果表
    # ========================================================
    df_results = pd.DataFrame(results)

    column_order = [
        "Comparison",
        "Condition A",
        "Condition B",
        "Variable",

        "N A",
        "N B",

        "Mean A",
        "Mean B",
        "Mean Difference (A-B)",

        "Median A",
        "Median B",
        "Median Difference (A-B)",

        "Std A",
        "Std B",

        "U Statistic",
        "Raw p-value",
        "Adjusted p-value",

        "Reject H0",
        "Significance",

        "Effect size (RBC)",
        "Effect magnitude",
        "Direction",
        "Meaningful effect"
    ]

    df_results = df_results[
        column_order
    ]

    # ========================================================
    # 6. 终端打印完整结果
    # ========================================================
    print("\n" + "=" * 170)

    print(
        "工况Gate分布显著性检验结果 "
        "(Mann–Whitney U + BH-FDR)"
    )

    print("=" * 170)

    print_df = df_results.copy()

    numeric_columns = [
        "Mean A",
        "Mean B",
        "Mean Difference (A-B)",
        "Median A",
        "Median B",
        "Median Difference (A-B)",
        "Std A",
        "Std B",
        "Effect size (RBC)"
    ]

    for column in numeric_columns:
        print_df[column] = print_df[column].map(
            lambda value: f"{value:.4f}"
        )

    print_df["U Statistic"] = (
        print_df["U Statistic"]
        .map(
            lambda value: f"{value:.2f}"
        )
    )

    print_df["Raw p-value"] = (
        print_df["Raw p-value"]
        .map(
            lambda value: f"{value:.3e}"
        )
    )

    print_df["Adjusted p-value"] = (
        print_df["Adjusted p-value"]
        .map(
            lambda value: f"{value:.3e}"
        )
    )

    print(
        print_df.to_string(
            index=False
        )
    )

    print("-" * 170)

    print(
        "显著性标记基于BH校正后的p值："
        "*** p<0.001，** p<0.01，* p<0.05。"
    )

    print(
        "RBC > 0表示Condition A整体倾向于高于B；"
        "RBC < 0表示Condition A整体倾向于低于B。"
    )

    print(
        f"Meaningful effect要求：Adjusted p < {ALPHA} "
        f"且 |RBC| ≥ {MEANINGFUL_EFFECT_THRESHOLD:.2f}。"
    )

    # ========================================================
    # 7. 保存结果
    # ========================================================
    full_save_path = os.path.join(
        SAVE_DIR,
        "regime_significance_test.csv"
    )

    significant_save_path = os.path.join(
        SAVE_DIR,
        "regime_significant_results_only.csv"
    )

    meaningful_save_path = os.path.join(
        SAVE_DIR,
        "regime_meaningful_results.csv"
    )

    summary_save_path = os.path.join(
        SAVE_DIR,
        "regime_significance_summary.csv"
    )

    metadata_save_path = os.path.join(
        SAVE_DIR,
        "regime_significance_metadata.json"
    )

    # 完整结果
    df_results.to_csv(
        full_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 仅统计显著结果
    significant_df = df_results[
        df_results["Adjusted p-value"] < ALPHA
    ].copy()

    significant_df.to_csv(
        significant_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 显著且具有实际效应的核心结果
    meaningful_df = df_results[
        df_results["Meaningful effect"]
    ].copy()

    meaningful_df = meaningful_df.sort_values(
        by="Effect size (RBC)",
        key=lambda series: series.abs(),
        ascending=False
    )

    meaningful_df.to_csv(
        meaningful_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 8. 按比较组汇总
    # ========================================================
    summary_rows = []

    for comparison_name, comparison_df in df_results.groupby(
        "Comparison",
        sort=False
    ):
        summary_rows.append({
            "Comparison": comparison_name,
            "Total tests": len(comparison_df),
            "Significant tests": int(
                (
                    comparison_df[
                        "Adjusted p-value"
                    ] < ALPHA
                ).sum()
            ),
            "Meaningful tests": int(
                comparison_df[
                    "Meaningful effect"
                ].sum()
            ),
            "Max |RBC|": float(
                comparison_df[
                    "Effect size (RBC)"
                ].abs().max()
            )
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        summary_save_path,
        index=False,
        encoding="utf-8-sig"
    )

    metadata = {
        "variables": labels,
        "comparisons": [
            {
                "condition_a": condition_a,
                "condition_b": condition_b
            }
            for condition_a, condition_b in COMPARISONS
        ],
        "test": "two-sided Mann-Whitney U",
        "multiple_testing_correction": (
            "Benjamini-Hochberg FDR"
        ),
        "alpha": ALPHA,
        "meaningful_effect_threshold_abs_rbc": (
            MEANINGFUL_EFFECT_THRESHOLD
        ),
        "standard_deviation_ddof": STD_DDOF,
        "feature_order_source": os.path.relpath(
            FEATURE_ORDER_PATH,
            PROJECT_ROOT
        ),
        "independence_warning": (
            "ETTh1 samples are generated with highly "
            "overlapping sliding windows, so the ordinary "
            "Mann-Whitney independence assumption is not "
            "fully satisfied."
        )
    }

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
    # 9. 最终汇总输出
    # ========================================================
    total_tests = len(df_results)

    significant_tests = int(
        (
            df_results["Adjusted p-value"]
            < ALPHA
        ).sum()
    )

    meaningful_tests = int(
        df_results[
            "Meaningful effect"
        ].sum()
    )

    print("\n💾 统计结果已保存：")
    print(f"  ✅ 完整结果：{full_save_path}")
    print(
        f"  ✅ 仅统计显著结果："
        f"{significant_save_path}"
    )
    print(
        f"  ✅ 显著且具有实际效应："
        f"{meaningful_save_path}"
    )
    print(
        f"  ✅ 分组汇总：{summary_save_path}"
    )
    print(
        f"  ✅ 统计元数据：{metadata_save_path}"
    )

    print("\n========== 检验汇总 ==========")
    print(f"总检验数量：{total_tests}")
    print(
        f"BH校正后显著数量："
        f"{significant_tests}"
    )
    print(
        f"显著且|RBC|≥"
        f"{MEANINGFUL_EFFECT_THRESHOLD:.2f}的数量："
        f"{meaningful_tests}"
    )

    print("\n各工况对照汇总：")
    print(
        summary_df.to_string(
            index=False,
            formatters={
                "Max |RBC|": "{:.3f}".format
            }
        )
    )

    if meaningful_tests > 0:
        print(
            "\n========== 核心有效结果 =========="
        )

        core_columns = [
            "Comparison",
            "Variable",
            "Mean A",
            "Mean B",
            "Median A",
            "Median B",
            "Adjusted p-value",
            "Effect size (RBC)",
            "Effect magnitude",
            "Direction"
        ]

        core_print_df = meaningful_df[
            core_columns
        ].copy()

        for column in [
            "Mean A",
            "Mean B",
            "Median A",
            "Median B",
            "Effect size (RBC)"
        ]:
            core_print_df[column] = (
                core_print_df[column]
                .map(
                    lambda value: f"{value:.4f}"
                )
            )

        core_print_df["Adjusted p-value"] = (
            core_print_df["Adjusted p-value"]
            .map(
                lambda value: f"{value:.3e}"
            )
        )

        print(
            core_print_df.to_string(
                index=False
            )
        )

    if (
        significant_tests > 0
        and meaningful_tests == 0
    ):
        print(
            "\n⚠️ 检测到统计显著结果，"
            "但效应量均小于0.10，"
            "说明实际工况影响可能较弱。"
        )

    print(
        "\n注意：ETTh1样本来自高度重叠的滑动窗口，"
        "普通Mann–Whitney U检验的独立性假设并不完全满足。"
    )

    print(
        "最终解释必须联合考虑Adjusted p、RBC效应量、"
        "均值/中位数差异，不能只依据p值下结论。"
    )


if __name__ == "__main__":
    run_significance_test()