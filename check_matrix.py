import os
import numpy as np

# 定位证据文件夹
data_dir = os.path.join('analysis_results', 'attention_maps')
hull_path = os.path.join(data_dir, 'OT_HULL_mean.npy')
mull_path = os.path.join(data_dir, 'OT_MULL_mean.npy')

# 加载矩阵
attn_hull = np.load(hull_path)
attn_mull = np.load(mull_path)

def print_interrogation_report(target_name, var2_name, matrix):
    print(f"\n{'='*15} 📂 审讯档案: {target_name} {'='*15}")
    print(f"📐 矩阵形状 (Shape) : {matrix.shape}")
    # 验证 Softmax 的合法性 (必须接近 [1., 1.])
    print(f"⚖️ 验证行和 (Row Sum): {matrix.sum(axis=1).round(4)}") 
    print(f"--- 🔍 核心注意力流向解析 ---")
    print(f"OT   -> OT   (坚守本心) : {matrix[0,0]:.4f}")
    print(f"OT   -> {var2_name:<4} (注意力流失) : {matrix[0,1]:.4f}")
    print(f"{var2_name:<4} -> OT   (反向影响) : {matrix[1,0]:.4f}")
    print(f"{var2_name:<4} -> {var2_name:<4} (自我专注) : {matrix[1,1]:.4f}")
    print("="*50)

# 执行审讯打印
print_interrogation_report("OT + HULL (良性解药)", "HULL", attn_hull)
print_interrogation_report("OT + MULL (头号毒王)", "MULL", attn_mull)