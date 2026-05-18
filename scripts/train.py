# scripts/train.py
import os
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897" 
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
import sys
import numpy as np
import time
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import wandb
import importlib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from configs.basic_config import get_exp_config
# 在这里一键指定你要跑什么模型！
# 它会自动去拿 DLinearConfig 里面的所有参数
Config = get_exp_config('mtgnn')
from datasets.etth1_dataset import Dataset_ETT_hour
from utils.early_stopping import EarlyStopping

def get_model(config):
    model_file_name = config.model_name.lower()
    model_module = importlib.import_module(f"models.{model_file_name}")
    Model = getattr(model_module, "Model")
    return Model(config)

def train():


    wandb.init(
        project=Config.wandb_project,
        name=f"Train_{Config.model_name}",
        config={
            "model": Config.model_name,
            "learning_rate": Config.learning_rate,
            "epochs": Config.train_epochs,
            "batch_size": Config.batch_size,
            "seq_len": Config.seq_len,
            "pred_len": Config.pred_len,
            "patience": Config.patience
        }
    )

    print(f"🚀 开始训练流水线 (模型: {Config.model_name})...")

    # 数据加载
    train_set = Dataset_ETT_hour(root_path=Config.root_path, flag='train', size=[Config.seq_len, Config.label_len, Config.pred_len], data_path=Config.data_path)
    val_set = Dataset_ETT_hour(root_path=Config.root_path, flag='val', size=[Config.seq_len, Config.label_len, Config.pred_len], data_path=Config.data_path)
    
    train_loader = DataLoader(train_set, batch_size=Config.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=Config.batch_size, shuffle=False, drop_last=True)

    # 动态加载模型
    model = get_model(Config).to(Config.device)
    optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate)
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=Config.patience, verbose=True)

    # 主训练循环
    for epoch in range(Config.train_epochs):
        train_loss = []
        model.train()
        epoch_time = time.time()

        for i, (batch_x, batch_y) in enumerate(train_loader):
            optimizer.zero_grad()
            batch_x = batch_x.float().to(Config.device)
            batch_y = batch_y.float().to(Config.device)

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            train_loss.append(loss.item())
            
            loss.backward()
            optimizer.step()

        print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time:.2f}s")

        # 验证循环
        model.eval()
        val_loss = []
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(val_loader):
                batch_x = batch_x.float().to(Config.device)
                batch_y = batch_y.float().to(Config.device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss.append(loss.item())

        avg_train_loss = np.average(train_loss)
        avg_val_loss = np.average(val_loss)

        print(f"Epoch: {epoch + 1} | Train Loss: {avg_train_loss:.4f} Vali Loss: {avg_val_loss:.4f}")

        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss
        })

        # Early Stopping 判断逻辑
        early_stopping(avg_val_loss, model, Config.model_name)
        if early_stopping.early_stop:
            print("🛑 触发 Early Stopping，训练提前结束！")
            break

    wandb.finish()
    print("✅ 训练流水线执行完毕！最佳模型权重已保存至 checkpoints/ 目录下。")

if __name__ == "__main__":
    train()