# scripts/condition_analysis.py
import os
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897" 
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
import sys
import torch
import numpy as np
import pandas as pd
import importlib
import wandb
import matplotlib.pyplot as plt
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from configs.basic_config import get_exp_config
from datasets.etth1_dataset import Dataset_ETT_hour
from torch.utils.data import DataLoader

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

def get_model(config):
    model_file_name = config.model_name.lower()
    model_module = importlib.import_module(f"models.{model_file_name}")
    Model = getattr(model_module, "Model")
    return Model(config)

def get_predictions(model_name):
    Config = get_exp_config(model_name)
    test_set = Dataset_ETT_hour(
        root_path=Config.root_path, flag='test', 
        size=[Config.seq_len, Config.label_len, Config.pred_len], 
        data_path=Config.data_path
    )
    test_loader = DataLoader(test_set, batch_size=Config.batch_size, shuffle=False, drop_last=False)
    
    model = get_model(Config).to(Config.device)
    ckpt_path = f'./checkpoints/{Config.model_name}_best.pth'
    if not os.path.exists(ckpt_path):
        ckpt_path = f'./checkpoints/Train_{Config.model_name}_checkpoint.pth'
        
    ckpt = torch.load(ckpt_path, map_location=Config.device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.float().to(Config.device)
            batch_y = batch_y.float().to(Config.device)
            outputs = model(batch_x)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            preds.append(outputs[:, -Config.pred_len:, :].detach().cpu().numpy())
            trues.append(batch_y[:, -Config.pred_len:, :].detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    samples, pred_len, features = preds.shape
    preds_inv = test_set.inverse_transform(preds.reshape(-1, features)).reshape(samples, pred_len, features)
    trues_inv = test_set.inverse_transform(trues.reshape(-1, features)).reshape(samples, pred_len, features)
    
    # ==================== 【极速修复：只提 OT 的纯净靶标】 ====================
    preds_inv = preds_inv[:, :, -1:]
    trues_inv = trues_inv[:, :, -1:]
    # ========================================================================
    
    return preds_inv, trues_inv, test_set

def run_condition_analysis(target_graph_model):
    print(f"\n{'='*65}")
    print(f"📊 启动工况级病理分析: {target_graph_model.upper()} vs SELF_ONLY")
    print(f"{'='*65}")

    self_preds, trues, test_set = get_predictions('self_only')
    graph_preds, _, _ = get_predictions(target_graph_model)

    Config = get_exp_config('self_only')
    raw_meta = test_set.sample_meta
    meta_df = raw_meta.iloc[Config.seq_len : Config.seq_len + len(self_preds)].reset_index(drop=True)
    assert len(self_preds) == len(meta_df), "对齐失败！"

    total_samples = len(meta_df)
    self_error = np.mean(np.abs(self_preds - trues), axis=(1, 2))
    graph_error = np.mean(np.abs(graph_preds - trues), axis=(1, 2))
    D_scores = graph_error - self_error

    # 1. 字典定义首位改为 Pure Normal
    condition_definitions = {
        'Pure Normal': None,  # <--- 绝对纯净基线 (不包含任何异常)
        'Weekend': {'col': 'is_weekend', 'vals': [1, True, '1', 'True']},
        'Weekday': {'col': 'is_weekend', 'vals': [0, False, '0', 'False']},
        'Holiday': {'col': 'is_holiday', 'vals': [1, True, '1', 'True']},
        'Peak Load': {'col': 'is_peak', 'vals': [1, True, '1', 'True']},
        'Non-Peak': {'col': 'is_peak', 'vals': [0, False, '0', 'False']},
        'High Temp': {'col': 'temperature_level', 'vals': ['high', 'High', 1]},
        'Ramp': {'col': 'is_ramp', 'vals': [1, True, '1', 'True']}
    }

    masks = {}
    abnormal_mask = np.zeros(total_samples, dtype=bool)

    for cond_name, rules in condition_definitions.items():
        if cond_name == 'Pure Normal': continue  # <--- 遍历时跳过它
        
        col = rules['col']
        if col in meta_df.columns:
            str_target_vals = [str(v).lower() for v in rules['vals']]
            m = meta_df[col].astype(str).str.lower().isin(str_target_vals).values
            
            if m.sum() > 0:
                masks[cond_name] = m
                # Weekday 和 Non-Peak 不算作污染 Pure Normal 的异常
                if cond_name not in ['Weekday', 'Non-Peak']:
                    abnormal_mask = abnormal_mask | m
            else:
                print(f"  [跳过] 工况 '{cond_name}' 样本数为 0。")

    masks['Pure Normal'] = ~abnormal_mask  # <--- 掩码赋值
    if masks['Pure Normal'].sum() == 0:
        print("  [警告] 没有找到纯净的 'Pure Normal' 工况样本。") # <--- 警告信息同步

    results = []
    print(f"\n📈 工况退化报告 (Degradation Score: D = Graph - Self)")
    print(f"{'Condition':<15} | {'Count':<6} | {'Ratio':<7} | {'Avg D-Score':<10} | {'Status'}")
    print("-" * 65)

    # 2. 打印循环列表更新
    for cond_name in ['Pure Normal', 'Weekend', 'Weekday', 'Holiday', 'High Temp', 'Peak Load', 'Non-Peak', 'Ramp']:
        if cond_name in masks:
            m = masks[cond_name]
            count = m.sum()
            if count > 0:
                ratio = (count / total_samples) * 100
                avg_d = D_scores[m].mean()
                status = "🚨 恶化 (Harmful)" if avg_d > 0 else "✅ 改善 (Helpful)"
                print(f"{cond_name:<15} | {count:<6} | {ratio:>6.2f}% | {avg_d:>10.4f} | {status}")
                results.append({
                    'Condition': cond_name, 
                    'Count': count, 
                    'Ratio(%)': float(f"{ratio:.2f}"), 
                    'Avg_D': avg_d
                })

    df_res = pd.DataFrame(results)

    plt.figure(figsize=(10, 6))
    colors = ['crimson' if val > 0 else 'mediumseagreen' for val in df_res['Avg_D']]
    bars = plt.bar(df_res['Condition'], df_res['Avg_D'], color=colors, edgecolor='black', alpha=0.8)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (0.005 if yval > 0 else -0.015), 
                 f'{yval:.3f}', ha='center', va='bottom' if yval > 0 else 'top', fontsize=11, fontweight='bold')

    plt.axhline(0, color='black', linewidth=1.5, linestyle='--')
    plt.title(f'Condition-wise Degradation: {target_graph_model.upper()} vs Self-only', fontsize=14)
    plt.ylabel('Average Degradation Score ($D = MAE_{Graph} - MAE_{Self}$)', fontsize=12)
    plt.xlabel('Operating Conditions', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    save_dir = f'./analysis_results'
    os.makedirs(save_dir, exist_ok=True)
    plot_path = os.path.join(save_dir, f'{target_graph_model}_condition_bar.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    df_res.to_csv(os.path.join(save_dir, f'{target_graph_model}_condition_table.csv'), index=False)
    
    return df_res, plot_path

if __name__ == "__main__":
    Config = get_exp_config('self_only')
    wandb.init(
        project=Config.wandb_project,
        name="Phase1_Condition_Degradation", 
        job_type="condition_analysis",
        notes="评估图网络在不同物理工况下的系统性退化趋势"
    )

    models_to_test = ['itransformer', 'agcrn']
    
    for m in models_to_test:
        df_res, plot_path = run_condition_analysis(m)
        
        wandb.log({f"{m.upper()}_Condition_Bar_Chart": wandb.Image(plot_path)})
        
        for _, row in df_res.iterrows():
            wandb.log({
                f"{m.upper()}_D_Score/{row['Condition']}": row['Avg_D'],
                f"{m.upper()}_Ratio/{row['Condition']}_%": row['Ratio(%)']
            })

    wandb.finish()
    print(f"\n🎉 完美收官！工况级条形图及统计结果已全部生成并同步至 WandB 展厅！")