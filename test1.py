import pandas as pd

path = "analysis_results/statistics/regime_significance_test.csv"
df = pd.read_csv(path)

df["Abs RBC"] = df["Effect size (RBC)"].abs()

core_results = df[
    (df["Adjusted p-value"] < 0.05) &
    (df["Abs RBC"] >= 0.10)
].sort_values("Abs RBC", ascending=False)

print(
    core_results[
        [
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
    ].to_string(index=False)
)