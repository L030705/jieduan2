# scripts/evaluate.py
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from configs.basic_config import get_exp_config
from datasets.etth1_dataset import Dataset_ETT_hour
from torch.utils.data import DataLoader
from scripts.lovo_analysis import run_lovo_analysis

def get_model(config):
    model_file_name = config.model_name.lower()
    model_module = importlib.import_module(f"models.{model_file_name}")
    Model = getattr(model_module, "Model")
    return Model(config)

def get_predictions_and_errors(model_name):
    Config = get_exp_config(model_name)
    test_set = Dataset_ETT_hour(
        root_path=Config.root_path, flag='test', 
        size=[Config.seq_len, Config.label_len, Config.pred_len], 
        data_path=Config.data_path,
        features=Config.features,  # <--- 新增这行
        target='OT'                # <--- 新增这行
    )
    test_loader = DataLoader(test_set, batch_size=Config.batch_size, shuffle=False, drop_last=False)
    
    model = get_model(Config).to(Config.device)
    ckpt_path = f'./checkpoints/{Config.model_name}_best.pth'
    if not os.path.exists(ckpt_path):
        ckpt_path = f'./checkpoints/Train_{Config.model_name}_checkpoint.pth'
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"找不到权重文件: {Config.model_name}")
        
    model.load_state_dict(torch.load(ckpt_path, map_location=Config.device))
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.float().to(Config.device)
            batch_y = batch_y.float().to(Config.device)
            outputs = model(batch_x)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            outputs = outputs[:, -Config.pred_len:, :]
            batch_y = batch_y[:, -Config.pred_len:, :]
            
            preds.append(outputs.detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    # 终极修复：滑动窗口对齐
    raw_meta = test_set.sample_meta
    aligned_meta = raw_meta.iloc[Config.seq_len : Config.seq_len + len(preds)].reset_index(drop=True)
    assert len(preds) == len(aligned_meta), f"致命错误：样本数与 Meta 标签数不匹配！"
    meta_df = aligned_meta

    samples, pred_len, features = preds.shape
    preds_inv = test_set.inverse_transform(preds.reshape(-1, features)).reshape(samples, pred_len, features)
    trues_inv = test_set.inverse_transform(trues.reshape(-1, features)).reshape(samples, pred_len, features)

    # ==================== 【终极修复：绝对公平的靶标对齐】 ====================
    # 无论是 7D 还是 1D，目标变量 OT 永远在特征的最后一列 (index = -1)
    # 我们只把 OT 切出来算误差，屏蔽掉其他协变量的误差干扰！
    preds_inv_target = preds_inv[:, :, -1:] # 保持 3D 形状 [samples, pred_len, 1]
    trues_inv_target = trues_inv[:, :, -1:]

    # 现在只在 OT 维度上算误差
    sample_mae = np.mean(np.abs(preds_inv_target - trues_inv_target), axis=(1, 2))
    horizon_mae = np.mean(np.abs(preds_inv_target - trues_inv_target), axis=(0, 2))
    # ==========================================================================

    return sample_mae, horizon_mae, meta_df

def run_degradation_analysis():
    print(f"\n{'='*60}")
    print("🚀 启动阶段 1: 负迁移病理学解剖 (同步至 WandB)")
    print(f"{'='*60}")

    # ==================== 【WandB 初始化】 ====================
    # 随便借用一个配置来获取项目名
    Config = get_exp_config('self_only')
    wandb.init(
        project=Config.wandb_project,
        name="Phase1_Degradation_Summary", 
        job_type="comprehensive_evaluation",
        notes="评估基线模型在不同工况下的负迁移率(NTR)与致灾程度(Avg Harm)"
    )
    wandb_logs = {} # 用于收集所有指标的大字典
    # ==========================================================

    models = ['self_only', 'itransformer', 'agcrn', 'itransformer_1d']
    results_dict = {}
    horizon_dict = {}
    meta_df_base = None
    
    for m in models:
        print(f"正在推理抽取误差特征: {m}...")
        s_mae, h_mae, meta_df = get_predictions_and_errors(m)
        results_dict[m] = s_mae
        horizon_dict[m] = h_mae
        if meta_df_base is None:
            meta_df_base = meta_df.copy()
            
    df = meta_df_base.copy()
    for m in models:
        df[f'{m}_mae'] = results_dict[m]

    base_col = 'self_only_mae'
    
    print(f"\n{'='*20} 🎯 终极审判: NTR & Avg Harm {'='*20}")
    for m in ['itransformer', 'agcrn']:
        target_col = f'{m}_mae'
        df[f'{m}_D_score'] = df[target_col] - df[base_col]
        ntr = (df[f'{m}_D_score'] > 0).mean() * 100
        
        harmful = df[df[f'{m}_D_score'] > 0]
        avg_harm = harmful[f'{m}_D_score'].mean() if len(harmful) > 0 else 0
        
        print(f"▶ {m.upper()} 对比 Self-only:")
        print(f"  - 平均退化分 (D Score): {df[f'{m}_D_score'].mean():.4f}")
        print(f"  - NTR={ntr:.2f}% | Avg Harm={avg_harm:.4f}")

        # 写入 WandB 字典
        wandb_logs[f"1_Degradation_Score/{m}_D_score"] = df[f'{m}_D_score'].mean()
        wandb_logs[f"2_Negative_Transfer_Rate/{m}_NTR(%)"] = ntr
        wandb_logs[f"3_Average_Harm/{m}_Avg_Harm"] = avg_harm

    print(f"\n{'='*20} 🔬 工况切片 (Condition-wise MAE) {'='*20}")
    header = f"{'工况':<15} | {'Self-only':<10} | {'iTransformer':<12} | {'AGCRN':<10}"
    print(header)
    print("-" * len(header))
    
    conditions = [
        ('周末 (Weekend)', 'is_weekend', [1, True, '1', 'True'], 'Weekend'),
        ('平日 (Weekday)', 'is_weekend', [0, False, '0', 'False'], 'Weekday'),
        ('节假日 (Holiday)', 'is_holiday', [1, True, '1', 'True'], 'Holiday'),  # <--- [修复1] 补上漏掉的节假日
        ('负荷峰值 (Peak)', 'is_peak', [1, True, '1', 'True'], 'Peak'),
        ('平稳期 (Non-Peak)', 'is_peak', [0, False, '0', 'False'], 'Non_Peak'),
        ('爬坡期 (Ramp)', 'is_ramp', [1, True, '1', 'True'], 'Ramp'),
        ('高温异常 (High Temp)', 'temperature_level', ['high', 'High', 1], 'High_Temp'),
        ('正常温度 (Normal Temp)', 'temperature_level', ['normal', 'Normal', 0], 'Normal_Temp') # <--- [修复2] 补上常温，对齐图3的 Normal
    ]
    
    for cond_name, col_name, valid_vals, short_name in conditions:
        if col_name in df.columns:
            mask = df[col_name].isin(valid_vals) 
            if mask.sum() > 0:
                s_mae = df[mask]['self_only_mae'].mean()
                i_mae = df[mask]['itransformer_mae'].mean()
                a_mae = df[mask]['agcrn_mae'].mean()
                print(f"{cond_name:<15} | {s_mae:<10.4f} | {i_mae:<12.4f} | {a_mae:<10.4f}")
                
                # 写入 WandB 字典
                wandb_logs[f"4_Condition_MAE/{short_name}_self_only"] = s_mae
                wandb_logs[f"4_Condition_MAE/{short_name}_itransformer"] = i_mae
                wandb_logs[f"4_Condition_MAE/{short_name}_agcrn"] = a_mae
            else:
                print(f"{cond_name:<15} | [跳过: 测试集中无此工况样本]")
        else:
            print(f"{cond_name:<15} | [警告: 标签列 {col_name} 不存在]")

    print(f"\n{'='*20} ⏳ 步长退化 (Horizon-wise MAE) {'='*20}")
    
    plt.figure(figsize=(10, 6))
    colors = {'self_only': 'teal', 'itransformer': 'coral', 'agcrn': 'crimson'}
    line_styles = {'self_only': '-', 'itransformer': '--', 'agcrn': '-.'}
    
    for m in models:
        h_err = horizon_dict[m]
        plt.plot(range(1, len(h_err) + 1), h_err, 
                 label=m.upper(), 
                 color=colors.get(m, 'black'), 
                 linestyle=line_styles.get(m, '-'), 
                 linewidth=2)
                 
        steps = [1, 24, 48, 96]
        max_step = len(h_err)
        print(f"▶ {m.upper()}:")
        for step in steps:
            if step <= max_step:
                val = h_err[step-1]
                print(f"  MAE@{step}: {val:.4f}", end="  ")
                # 写入 WandB 字典
                wandb_logs[f"5_Horizon_MAE/MAE_at_{step}_{m}"] = val
        print("")

    plt.title('Horizon-wise MAE Degradation (Graph vs Self-only)', fontsize=14)
    plt.xlabel('Prediction Horizon (Steps)', fontsize=12)
    plt.ylabel('Mean Absolute Error (MAE)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plot_path = './horizon_degradation.png'
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    # 将生成的关键图像也塞入 WandB
    wandb_logs["Plots/Horizon_Degradation_Curve"] = wandb.Image(plot_path)
    
    print(f"\n📊 图像已生成: 步长误差对比曲线已保存至 {plot_path}")

    # ==================== 【WandB 一键推送】 ====================
    wandb.log(wandb_logs)
    wandb.finish()
    print(f"✅ 所有评估指标与图表已成功推送至 WandB！项目主页见上方链接。")
    # ==========================================================

if __name__ == "__main__":
    # 1. 先跑原本的工况退化分析 (Step 3 - Step 6)
    run_degradation_analysis()
    
    # ==========================================
    # 2. 新增：Step 7 LOVO 变量级病理分析
    # ==========================================
    print("\n\n" + "="*60)
    print("💉 进入 Step 7: 启动 LOVO 变量级解剖")
    print("="*60)
    
    # 针对两大图/注意力网络进行扒皮
    for m_name in ['itransformer', 'agcrn']:
        Config = get_exp_config(m_name)
        
        # 组装 DataLoader
        test_set = Dataset_ETT_hour(
            root_path=Config.root_path, flag='test', 
            size=[Config.seq_len, Config.label_len, Config.pred_len], 
            data_path=Config.data_path,
            features=Config.features,  # <--- 新增这行
            target='OT'                # <--- 新增这行
        )
        test_loader = DataLoader(test_set, batch_size=Config.batch_size, shuffle=False, drop_last=False)
        
        # 加载对应的模型权重
        model = get_model(Config).to(Config.device)
        ckpt_path = f'./checkpoints/{Config.model_name}_best.pth'
        if not os.path.exists(ckpt_path):
            ckpt_path = f'./checkpoints/Train_{Config.model_name}_checkpoint.pth'
        model.load_state_dict(torch.load(ckpt_path, map_location=Config.device))
        
        # 呼叫医生，执行解剖！
        run_lovo_analysis(model, test_loader, Config.device, model_name=m_name.upper())