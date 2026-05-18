# scripts/test.py
import os
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897" 
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import wandb
import importlib  # 引入动态加载库

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from configs.basic_config import get_exp_config

# 测试时也要保持一致
Config = get_exp_config('patchtst')
from datasets.etth1_dataset import Dataset_ETT_hour
from torch.utils.data import DataLoader
from utils.metrics import metric

def get_model(config):
    """
    模型工厂函数：根据 config.model_name 动态加载模型。
    这要求你的 models 文件夹下的文件名是全小写，且类名都是 Model。
    例如：'Persistence' -> models.persistence.Model
          'DLinear'     -> models.dlinear.Model
    """
    model_file_name = config.model_name.lower()
    model_module = importlib.import_module(f"models.{model_file_name}")
    Model = getattr(model_module, "Model")
    return Model(config)

def test_pipeline():
    # 这里的 run name 和 model 参数都会自动跟着 Config 变
    wandb.init(
        project=Config.wandb_project,
        name=f"Eval_{Config.model_name}", 
        job_type="evaluation",
        config={
            "model": Config.model_name,
            "seq_len": Config.seq_len,
            "pred_len": Config.pred_len
        }
    )

    print(f"🚀 开始 Evaluate Pipeline 验证 (当前模型: {Config.model_name})...")

    # 数据加载 (不变)
    test_set = Dataset_ETT_hour(
        root_path=Config.root_path,
        flag='test',
        size=[Config.seq_len, Config.label_len, Config.pred_len],
        data_path=Config.data_path
    )
    test_loader = DataLoader(test_set, batch_size=Config.batch_size, shuffle=False, drop_last=False)

    # 动态初始化模型！以后再也不用来这里改代码了
    model = get_model(Config).to(Config.device)
    
    # 判断是否需要加载预训练权重
    if Config.model_name != 'Persistence':
        ckpt_path = f'checkpoints/{Config.model_name}_best.pth'
        print(f"📥 正在加载预训练权重: {ckpt_path}")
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

    # 反归一化
    samples, pred_len, features = preds.shape
    preds_inv = test_set.inverse_transform(preds.reshape(-1, features)).reshape(samples, pred_len, features)
    trues_inv = test_set.inverse_transform(trues.reshape(-1, features)).reshape(samples, pred_len, features)

    # 计算指标
    mae, rmse = metric(preds_inv, trues_inv)
    horizon_mae = np.mean(np.abs(preds_inv - trues_inv), axis=(0, 2))

    # 准备图表上传
    plt.figure(figsize=(10, 4))
    plt.plot(trues_inv[0, :, -1], label='Ground Truth', color='blue')
    plt.plot(preds_inv[0, :, -1], label=f'{Config.model_name} Prediction', color='red', linestyle='--')
    plt.title(f'{Config.model_name} Prediction vs Ground Truth')
    plt.legend()
    prediction_img = wandb.Image(plt) 
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(range(1, pred_len + 1), horizon_mae, color='orange', marker='o', markersize=3)
    plt.title(f'MAE across Prediction Horizon ({Config.model_name})')
    plt.xlabel('Horizon Step')
    plt.ylabel('MAE')
    horizon_img = wandb.Image(plt)
    plt.close()

    wandb.log({
        "test/mae": mae,
        "test/rmse": rmse,
        "viz/prediction_plot": prediction_img,
        "viz/horizon_mae_plot": horizon_img
    })

    print(f"✅ {Config.model_name} 评估完成！MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    print("📈 结果已同步至 wandb 页面。")
    
    wandb.finish()

if __name__ == "__main__":
    test_pipeline()