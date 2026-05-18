# scripts/evaluate.py
import os
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897" 
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import wandb
import importlib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from configs.basic_config import get_exp_config
from datasets.etth1_dataset import Dataset_ETT_hour
from torch.utils.data import DataLoader

def get_model(config):
    model_file_name = config.model_name.lower()
    model_module = importlib.import_module(f"models.{model_file_name}")
    Model = getattr(model_module, "Model")
    return Model(config)

def evaluate(model_name):
    Config = get_exp_config(model_name)
    
    # 1. 初始化 WandB (Evaluation 模式)
    wandb.init(
        project=Config.wandb_project,
        name=f"Full_Eval_{Config.model_name}", 
        job_type="comprehensive_evaluation",
        config={"model": Config.model_name}
    )

    print(f"🔍 开始对 {Config.model_name} 进行全维度深度评估...")

    # 2. 数据与模型加载
    test_set = Dataset_ETT_hour(root_path=Config.root_path, flag='test', size=[Config.seq_len, Config.label_len, Config.pred_len], data_path=Config.data_path)
    test_loader = DataLoader(test_set, batch_size=Config.batch_size, shuffle=False, drop_last=False)

    model = get_model(Config).to(Config.device)
    if Config.model_name != 'Persistence':
        ckpt_path = f'checkpoints/{Config.model_name}_best.pth'
        model.load_state_dict(torch.load(ckpt_path))
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for i, (batch_x, batch_y) in enumerate(test_loader):
            batch_x = batch_x.float().to(Config.device)
            batch_y = batch_y.float().to(Config.device)
            outputs = model(batch_x)
            preds.append(outputs.detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    # 3. 反归一化 (核心：后续所有 Metrics 都在真实物理量纲下计算)
    samples, pred_len, features = preds.shape
    preds_inv = test_set.inverse_transform(preds.reshape(-1, features)).reshape(samples, pred_len, features)
    trues_inv = test_set.inverse_transform(trues.reshape(-1, features)).reshape(samples, pred_len, features)

    # ================= 维度 1: Overall Metrics =================
    overall_mae = np.mean(np.abs(preds_inv - trues_inv))
    overall_rmse = np.sqrt(np.mean((preds_inv - trues_inv) ** 2))
    print(f"📊 [1] 整体误差 -> MAE: {overall_mae:.4f} | RMSE: {overall_rmse:.4f}")

    # ================= 维度 2: Horizon-wise Metrics =================
    horizon_mae = np.mean(np.abs(preds_inv - trues_inv), axis=(0, 2))
    
    plt.figure(figsize=(10, 4))
    plt.plot(range(1, pred_len + 1), horizon_mae, color='orange', marker='.')
    plt.title(f'Horizon-wise MAE ({Config.model_name})')
    plt.xlabel('Prediction Step')
    plt.ylabel('MAE')
    horizon_img = wandb.Image(plt)
    plt.close()

    # ================= 维度 3: Variable-wise Metrics =================
    # 在样本维度和步长维度求均值，保留特征维度
    var_mae = np.mean(np.abs(preds_inv - trues_inv), axis=(0, 1))
    
    plt.figure(figsize=(12, 4))
    plt.bar(range(features), var_mae, color='teal', alpha=0.7)
    plt.title(f'Variable-wise MAE ({Config.model_name})')
    plt.xlabel('Variable Index (0 to 13)')
    plt.ylabel('MAE')
    plt.xticks(range(features))
    var_img = wandb.Image(plt)
    plt.close()
    print(f"📊 [3] 变量级误差计算完毕，已生成柱状图。")

    # ================= 维度 4: Peak-period Metrics =================
    # 定义峰值工况：真实值处于所有测试数据前 10% 的时间点
    threshold = np.percentile(trues_inv, 90)
    peak_mask = trues_inv > threshold
    
    peak_mae = np.mean(np.abs(preds_inv[peak_mask] - trues_inv[peak_mask]))
    peak_rmse = np.sqrt(np.mean((preds_inv[peak_mask] - trues_inv[peak_mask]) ** 2))
    print(f"📊 [4] 峰值工况误差 (Top 10% Load) -> MAE: {peak_mae:.4f} | RMSE: {peak_rmse:.4f}")

    # ================= 维度 5: Prediction Visualization =================
    plt.figure(figsize=(12, 4))
    # 抽取第 0 个样本的最后一个变量 (通常是总负荷 OT) 进行展示
    plt.plot(trues_inv[0, :, -1], label='Ground Truth', color='blue')
    plt.plot(preds_inv[0, :, -1], label=f'{Config.model_name} Pred', color='red', linestyle='--')
    plt.title(f'Prediction vs Truth - Sample 0, Target Variable')
    plt.legend()
    pred_img = wandb.Image(plt)
    plt.close()

    # 4. 将所有维度的评估结果推送到 WandB
    wandb.log({
        "eval_overall/mae": overall_mae,
        "eval_overall/rmse": overall_rmse,
        "eval_peak/mae": peak_mae,
        "eval_peak/rmse": peak_rmse,
        "plots/horizon_mae": horizon_img,
        "plots/variable_mae": var_img,
        "plots/prediction": pred_img
    })
    
    wandb.finish()
    print(f"✅ {Config.model_name} 全维度评估完成，所有图表与指标已同步至 WandB！\n")

if __name__ == "__main__":
    # 你可以在这里一键跑完所有模型的评估！
    models_to_evaluate = ['mtgnn']
    
    for m in models_to_evaluate:
        evaluate(m)