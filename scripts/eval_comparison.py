# scripts/eval_comparison.py Baseline vs Static Gate
import os
import sys
import torch
import torch.nn as nn
import numpy as np
import importlib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from configs.basic_config import get_exp_config
from datasets.etth1_dataset import Dataset_ETT_hour
from torch.utils.data import DataLoader

def load_model_and_weights(model_name, device):
    """动态加载模型架构与预训练权重"""
    Config = get_exp_config(model_name)
    model_module = importlib.import_module(f"models.{model_name.lower()}")
    Model = getattr(model_module, "Model")
    model = Model(Config).to(device)
    
    weight_path = f"checkpoints/{Config.model_name}_best.pth"
    if not os.path.exists(weight_path):
        print(f"❌ 警告: 找不到 {model_name} 的权重文件: {weight_path}")
        return None, Config
        
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()
    return model, Config

def evaluate_model(model, data_loader, criterion_mse, criterion_mae, device, pred_len):
    """计算模型在测试集上的精确战损指标"""
    total_mse = []
    total_mae = []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            
            outputs = model(batch_x)
            
            # ✅ 终极防弹切片：严格截取最后 pred_len 长度，且只取最后一列 (-1: 即 OT)
            # 杜绝 batch_y 包含 label_len 导致的维度不对齐崩溃！
            pred = outputs[:, -pred_len:, -1:]
            true = batch_y[:, -pred_len:, -1:]
            
            mse_loss = criterion_mse(pred, true)
            mae_loss = criterion_mae(pred, true)
            
            total_mse.append(mse_loss.item())
            total_mae.append(mae_loss.item())
            
    avg_mse = np.mean(total_mse)
    avg_mae = np.mean(total_mae)
    avg_rmse = np.sqrt(avg_mse)
    return avg_mae, avg_mse, avg_rmse

def run_comparison():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"📡 正在接入战场测算系统 (Device: {device})...")

    # 1. 准备公平的测试场地 (统一用 7 变量全工况配置)
    base_config = get_exp_config('itransformer_gate')
    test_set = Dataset_ETT_hour(
        root_path=base_config.root_path, 
        flag='test', 
        size=[base_config.seq_len, base_config.label_len, base_config.pred_len], 
        data_path=base_config.data_path,
        features=base_config.features,  # 'M' (7变量)
        target='OT'
    )
    # 同一个 DataLoader，送给两个模型测试，保证绝对公平
    test_loader = DataLoader(test_set, batch_size=base_config.batch_size, shuffle=False, drop_last=False)
    
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()
    pred_len = base_config.pred_len

    # 2. 提审一号选手: 原生 iTransformer (Baseline)
    print("\n⏳ 正在评估 Baseline: iTransformer...")
    model_base, _ = load_model_and_weights('itransformer', device)
    if model_base:
        base_mae, base_mse, base_rmse = evaluate_model(model_base, test_loader, criterion_mse, criterion_mae, device, pred_len)
    else:
        base_mae = base_mse = base_rmse = float('inf')

    # 3. 提审二号选手: 极简门控 iTransformer_Gate (Ours)
    print("⏳ 正在评估 Ours: iTransformer_Gate...")
    model_gate, _ = load_model_and_weights('itransformer_gate', device)
    if model_gate:
        gate_mae, gate_mse, gate_rmse = evaluate_model(model_gate, test_loader, criterion_mse, criterion_mae, device, pred_len)
    else:
        gate_mae = gate_mse = gate_rmse = float('inf')

    # ==================== 📊 终极大字报输出 ====================
    print("\n" + "🔥" * 25)
    print("      STAGE 3 终极火力对比战报")
    print("🔥" * 25)
    
    print(f"{'Metric':<10} | {'Baseline (iTrans)':<20} | {'Ours (Gate)':<15} | {'Improvement'}")
    print("-" * 65)
    
    # 计算提升幅度 (越小越好，如果是正数说明我们赢了)
    mae_imp = (base_mae - gate_mae) / base_mae * 100 if base_mae != float('inf') else 0
    mse_imp = (base_mse - gate_mse) / base_mse * 100 if base_mse != float('inf') else 0
    rmse_imp = (base_rmse - gate_rmse) / base_rmse * 100 if base_rmse != float('inf') else 0

    print(f"{'MAE':<10} | {base_mae:<20.4f} | {gate_mae:<15.4f} | {mae_imp:+.2f}%")
    print(f"{'MSE':<10} | {base_mse:<20.4f} | {gate_mse:<15.4f} | {mse_imp:+.2f}%")
    print(f"{'RMSE':<10} | {base_rmse:<20.4f} | {gate_rmse:<15.4f} | {rmse_imp:+.2f}%")
    print("-" * 65)

    # 4. 提取毒性判决书
    if model_gate and hasattr(model_gate, 'get_gate_weights'):
        print("\n" + "="*15 + " ⚖️ Gate 毒性判决书与放行权重 " + "="*15)
        gate_weights = model_gate.get_gate_weights().numpy()
        labels = ['OT', 'HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL']
        
        for name, weight in zip(labels, gate_weights):
            marker = "☠️ [剧毒拦截]" if weight < 0.4 else "✅ [安全放行]" if weight > 0.6 else "⚠️ [中度压制]"
            print(f"🔒 变量 {name:<4} | 权重: {weight:.4f} ({weight*100:>5.1f}%) | {marker}")
            
        # 落盘留档
        save_path = 'analysis_results/attention_maps/gate_weight.npy'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, gate_weights)
        print(f"\n💾 Gate 权重张量已物理落盘至: {save_path}")

if __name__ == "__main__":
    run_comparison()