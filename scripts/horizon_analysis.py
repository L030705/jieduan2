# scripts/horizon_analysis.py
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

# [修改 1] 依赖注入 test_set，确保所有模型评估的底层数据切片和 Scaler 绝对一致
def get_predictions_horizon(model_name, test_set):
    Config = get_exp_config(model_name)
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
    # [修改 2 确认] 共享 test_set 实例，调用其已在 train fit 好的 inverse_transform
    preds_inv = test_set.inverse_transform(preds.reshape(-1, features)).reshape(samples, pred_len, features)
    trues_inv = test_set.inverse_transform(trues.reshape(-1, features)).reshape(samples, pred_len, features)
    
    # ==================== 【极速修复：只提 OT 的纯净靶标】 ====================
    preds_inv = preds_inv[:, :, -1:]
    trues_inv = trues_inv[:, :, -1:]
    # ========================================================================
    
    horizon_mae = np.mean(np.abs(preds_inv - trues_inv), axis=(0, 2))
    return horizon_mae, pred_len

def run_horizon_analysis(target_graph_model):
    print(f"\n{'='*65}")
    print(f"⏳ 启动时间衰减分析 (Horizon-wise): {target_graph_model.upper()} vs SELF_ONLY")
    print(f"{'='*65}")

    # [修改 1] 在外部统一初始化 Dataset，全局唯一
    Config = get_exp_config('self_only')
    test_set = Dataset_ETT_hour(
        root_path=Config.root_path, flag='test', 
        size=[Config.seq_len, Config.label_len, Config.pred_len], 
        data_path=Config.data_path
    )

    self_h_mae, pred_len = get_predictions_horizon('self_only', test_set)
    graph_h_mae, _ = get_predictions_horizon(target_graph_model, test_set)

    D_horizon = graph_h_mae - self_h_mae
    steps = np.arange(1, pred_len + 1)

    # [修改 3] 补充平均 Degradation
    avg_delta = np.mean(D_horizon)
    print(f"\nAverage degradation over all horizons: {avg_delta:+.4f}")

    milestones = [1, 24, 48, 96]
    print(f"\n📏 里程碑退化节点 (Milestone Degradation Table)")
    print(f"{'Horizon':<10} | {'Δ (Graph - Self)':<15} | {'Status'}")
    print("-" * 45)
    
    milestone_logs = {
        f"{target_graph_model.upper()}_Delta/Average_All_Horizons": float(avg_delta)
    }
    
    for ms in milestones:
        if ms <= pred_len:
            idx = ms - 1
            delta = D_horizon[idx]
            # [修改 7] 中性化 Status 表达
            status = "🚨 Harmful" if delta > 0 else "✅ Helpful"
            print(f"{ms:<10} | {delta:>+10.4f}      | {status}")
            milestone_logs[f"{target_graph_model.upper()}_Delta/Horizon_{ms}"] = float(delta)

    # 画图
    plt.figure(figsize=(10, 6))
    plt.plot(steps, D_horizon, color='black', linewidth=2, label='Degradation Curve ($\Delta$)')
    
    plt.fill_between(steps, D_horizon, 0, where=(D_horizon > 0), interpolate=True, color='crimson', alpha=0.3, label='Harmful Regime ($\Delta > 0$)')
    plt.fill_between(steps, D_horizon, 0, where=(D_horizon <= 0), interpolate=True, color='mediumseagreen', alpha=0.3, label='Helpful Regime ($\Delta \leq 0$)')
    plt.axhline(0, color='black', linewidth=1.5, linestyle='--')
    
    # [修改 5] 动态计算 Y 轴 offset 防止 Text 重叠
    offset = max(abs(D_horizon)) * 0.05 if max(abs(D_horizon)) > 0 else 0.02

    for ms in milestones:
        if ms <= pred_len:
            idx = ms - 1
            plt.scatter(ms, D_horizon[idx], color='blue', zorder=5)
            # 加上动态 offset
            va_align = 'bottom' if D_horizon[idx] >= 0 else 'top'
            sign = 1 if D_horizon[idx] >= 0 else -1
            plt.text(ms, D_horizon[idx] + (offset * sign), f"H={ms}\n{D_horizon[idx]:+.3f}", 
                     ha='center', va=va_align, fontsize=9, fontweight='bold')

    plt.title(f'Horizon-wise Degradation: {target_graph_model.upper()} vs Self-only\n(Relation Validity Decays Over Time)', fontsize=14)
    plt.xlabel('Prediction Horizon (Steps into the future)', fontsize=12)
    plt.ylabel('Degradation Score ($\Delta = MAE_{Graph} - MAE_{Self}$)', fontsize=12)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    save_dir = f'./analysis_results'
    os.makedirs(save_dir, exist_ok=True)
    plot_path = os.path.join(save_dir, f'{target_graph_model}_horizon_curve.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    plt.close()

    # [修改 4] 保存详尽的 CSV 数据用于后续 Origin/Matplotlib 重新绘图
    df_export = pd.DataFrame({
        'Horizon_Step': steps,
        'Self_Only_MAE': self_h_mae,
        f'{target_graph_model.upper()}_MAE': graph_h_mae,
        'Degradation_Score_Delta': D_horizon
    })
    csv_path = os.path.join(save_dir, f'{target_graph_model}_horizon_data.csv')
    df_export.to_csv(csv_path, index=False)
    print(f"✅ CSV 数据已落盘至: {csv_path}")
    
    return plot_path, milestone_logs

if __name__ == "__main__":
    Config = get_exp_config('self_only')
    wandb.init(
        project=Config.wandb_project,
        name="Phase1_Horizon_Decay", 
        job_type="horizon_analysis",
        notes="评估关联有效性随预测步长的衰减现象 (Error Accumulation)"
    )

    models_to_test = ['itransformer', 'agcrn']
    
    for m in models_to_test:
        plot_path, milestone_logs = run_horizon_analysis(m)
        wandb.log(milestone_logs)
        wandb.log({f"{m.upper()}_Horizon_Decay_Curve": wandb.Image(plot_path)})

    wandb.finish()
    print(f"\n🎉 Scientific Finding 解锁！时间衰减曲线及全景 CSV 已就绪！")