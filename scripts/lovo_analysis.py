import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================================
# 7维标准变量名 (ETTh1)
# =========================================================
VAR_NAMES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET_IDX = 6 # OT是预测目标

def evaluate_lovo(model, dataloader, device, mask_idx=None):
    """
    带掩码的推理评估：如果传入了 mask_idx，则将该变量的信息全部抹除(置0)
    """
    model.eval()
    total_mae = []
    
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            
            # 核心：Leave-One-Variable-Out (抹除特定变量的信息)
            if mask_idx is not None:
                batch_x_masked = batch_x.clone()
                # 数据已标准化，置0等价于均值插补，消除该变量的波动信息
                batch_x_masked[:, :, mask_idx] = 0.0 
                outputs = model(batch_x_masked)
            else:
                outputs = model(batch_x)
                
            # 显式切片：防止模型输出拼接了 label_len，严格对齐 batch_y 的长度
            pred = outputs[:, -batch_y.shape[1]:, TARGET_IDX] 
            true = batch_y[:, :, TARGET_IDX]
            
            mae = torch.mean(torch.abs(pred - true)).item()
            total_mae.append(mae)
            
    return np.mean(total_mae)

def run_lovo_analysis(model, test_loader, device, model_name="Model"):
    print(f"\n{'='*60}")
    print(f"🕵️ 启动 LOVO 协变量病理分析: {model_name}")
    print(f"{'='*60}")

    # 1. 计算 Baseline MAE (所有变量完整输入)
    baseline_mae = evaluate_lovo(model, test_loader, device, mask_idx=None)
    print(f"Baseline MAE (Full 7D Input): {baseline_mae:.6f}\n")

    results = []
    
    # 2. 逐个剥离协变量 (严格跳过目标变量 OT)
    for i in range(len(VAR_NAMES)):
        # 学术聚焦：只分析协变量引发的关联负迁移，不破坏目标变量的自回归依赖
        if i == TARGET_IDX:
            continue
            
        var_name = VAR_NAMES[i]
        
        # 抹除协变量 i，观察误差变化
        masked_mae = evaluate_lovo(model, test_loader, device, mask_idx=i)
        
        # 计算退化分数 (Masked Error - Baseline Error)
        impact = masked_mae - baseline_mae 
        
        # 统一的判定与标签逻辑
        if impact > 0.005:
            status = "✅ Helpful (提取有益)"
            label = "Helpful"
        elif impact < -0.005:
            status = "🚨 Harmful (引发负迁移)"
            label = "Harmful"
        else:
            status = "⚠️ Neutral (无关紧要)"
            label = "Neutral"

        print(f"剥离 [{var_name:<4}]: MAE = {masked_mae:.6f} | Δ Impact = {impact:>+9.6f} | {status}")
        
        results.append({
            "Variable": var_name,
            "Masked_MAE": masked_mae,
            "Impact (Δ)": impact,
            "Type": label
        })

    # 3. 数据落盘与可视化
    df = pd.DataFrame(results)
    
    os.makedirs("./analysis_results", exist_ok=True)
    csv_path = f"./analysis_results/{model_name.lower()}_lovo_analysis.csv"
    df.to_csv(csv_path, index=False)
    
    plot_lovo_bar(df, baseline_mae, model_name)
    return df

def plot_lovo_bar(df, baseline_mae, model_name):
    # 按照 Impact 排序，直观展示红黑榜
    df_sorted = df.sort_values(by="Impact (Δ)", ascending=True)
    
    plt.figure(figsize=(10, 6))
    # 红色代表有害 (拔掉反而好)，绿色代表有益
    colors = ['#e74c3c' if val < -0.005 else ('#2ecc71' if val > 0.005 else '#95a5a6') for val in df_sorted["Impact (Δ)"]]
    
    bars = plt.barh(df_sorted["Variable"], df_sorted["Impact (Δ)"], color=colors, edgecolor='black')
    
    plt.axvline(0, color='black', linewidth=1.5, linestyle='--')
    plt.axvline(-0.005, color='gray', linewidth=1, linestyle=':', alpha=0.5)
    plt.axvline(0.005, color='gray', linewidth=1, linestyle=':', alpha=0.5)
    
    plt.title(f"Covariate Impact Analysis (LOVO) - {model_name}\nBaseline MAE: {baseline_mae:.4f}", fontsize=14)
    plt.xlabel("Impact on Target MAE (Δ = Masked MAE - Baseline MAE)\n< 0: Harmful (Removing helps) | > 0: Helpful (Removing hurts)", fontsize=12)
    plt.ylabel("Ablated Covariate", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    
    # 标注数值
    for bar in bars:
        width = bar.get_width()
        label_x_pos = width - 0.001 if width < 0 else width + 0.001
        ha = 'right' if width < 0 else 'left'
        plt.text(label_x_pos, bar.get_y() + bar.get_height()/2, f'{width:+.5f}', 
                 va='center', ha=ha, fontsize=10, fontweight='bold')

    plt.tight_layout()
    img_path = f"./analysis_results/{model_name.lower()}_lovo_impact.png"
    plt.savefig(img_path, dpi=300)
    print(f"\n📊 LOVO 柱状图已保存至: {img_path}")
    plt.close()