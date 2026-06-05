# scripts/find_failure_cases.py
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

# [修改 1] 统一 seed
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
        
    # [修改 2] torch.load 最稳写法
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

def mine_failure_cases(target_graph_model, top_k, wandb_table):
    print(f"\n{'='*60}")
    print(f"🕵️ 开始挖掘 [{target_graph_model.upper()}] 的 Top-{top_k} 严重翻车现场...")
    print(f"{'='*60}")

    self_preds, trues, test_set = get_predictions('self_only')
    graph_preds, _, _ = get_predictions(target_graph_model)

    Config = get_exp_config('self_only')
    
    # [修改 3] meta_df 强断言对齐
    raw_meta = test_set.sample_meta
    meta_df = raw_meta.iloc[Config.seq_len : Config.seq_len + len(self_preds)].reset_index(drop=True)
    assert len(self_preds) == len(meta_df), f"致命错误：预测集样本数 ({len(self_preds)}) 与 Meta 标签数 ({len(meta_df)}) 不匹配！"

    self_error = np.mean(np.abs(self_preds - trues), axis=(1, 2))
    graph_error = np.mean(np.abs(graph_preds - trues), axis=(1, 2))

    D_scores = graph_error - self_error
    
    # [修改 7] 小分析：全局 NTR 统计
    ntr = (D_scores > 0).mean()
    print(f"▶ {target_graph_model.upper()} NTR={ntr:.2%}")
    
    top_k_indices = np.argsort(D_scores)[-top_k:][::-1]

    save_dir = f'./failure_cases/{target_graph_model}'
    os.makedirs(save_dir, exist_ok=True)

    # [修改 6] 准备保存 CSV 的容器
    records = []

    for rank, idx in enumerate(top_k_indices):
        d_val = D_scores[idx]
        self_e = self_error[idx]
        graph_e = graph_error[idx]
        cond = meta_df.iloc[idx]
        
        timestamp = str(cond.get('date', f"Sample_{idx}"))
        is_weekend = str(cond.get('is_weekend', 'N/A'))
        is_peak = str(cond.get('is_peak', 'N/A'))
        
        print(f"  Top {rank+1}: 样本 [{idx}] | D: {d_val:.4f} | 时间: {timestamp}")

        # [修改 4] 明确 target_var_idx (利用 getattr 保底，防止 Config 未定义时崩溃)
        target_var_idx = getattr(Config, 'target_idx', -1)
        
        true_curve = trues[idx, :, target_var_idx]
        self_curve = self_preds[idx, :, target_var_idx]
        graph_curve = graph_preds[idx, :, target_var_idx]

        plt.figure(figsize=(10, 5))
        plt.plot(true_curve, label='Ground Truth', color='black', linewidth=2)
        plt.plot(self_curve, label='Self-only (Base)', color='teal', linestyle='--', linewidth=2)
        plt.plot(graph_curve, label=f'{target_graph_model.upper()} (Failed)', color='crimson', linestyle='-.', linewidth=2)

        # [修改 5] 图里加两个误差
        title_text = (
            f"{target_graph_model.upper()} Failure #{rank+1}\n"
            f"D={d_val:.4f} | Self={self_e:.4f} | Graph={graph_e:.4f}\n"
            f"{timestamp} | Weekend={is_weekend} | Peak={is_peak}"
        )
        plt.title(title_text, fontsize=12)
        plt.xlabel('Prediction Horizon (Steps)')
        plt.ylabel('Physical Value')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)

        plot_path = os.path.join(save_dir, f'Rank{rank+1}_idx{idx}.png')
        plt.savefig(plot_path, bbox_inches='tight', dpi=200)
        plt.close()

        # 追加 CSV 记录
        records.append({
            "rank": rank + 1,
            "idx": idx,
            "D_score": float(d_val),
            "self_error": float(self_e),
            "graph_error": float(graph_e),
            "timestamp": timestamp,
            "weekend": is_weekend,
            "peak": is_peak,
        })

        wandb_image = wandb.Image(plot_path)
        wandb_table.add_data(
            target_graph_model.upper(), 
            rank + 1, 
            idx, 
            round(float(d_val), 4), 
            timestamp, 
            is_weekend, 
            is_peak, 
            wandb_image
        )

    # [修改 6] 额外落盘 CSV
    pd.DataFrame(records).to_csv(
        os.path.join(save_dir, "topk_failure_cases.csv"),
        index=False
    )
    print(f"✅ [{target_graph_model.upper()}] 落盘路径: {save_dir}/topk_failure_cases.csv")

if __name__ == "__main__":
    # ==================== 【WandB 初始化】 ====================
    Config = get_exp_config('self_only')
    wandb.init(
        project=Config.wandb_project,
        name="Phase1_Failure_Cases_Mining", 
        job_type="hard_negative_mining",
        notes="揪出图网络表现远差于 Self-only 的极端惨烈切片"
    )
    
    failure_table = wandb.Table(columns=[
        "Model", "Rank", "Sample Index", "Degradation Score (D)", 
        "Timestamp", "Weekend", "Peak", "Prediction Plot"
    ])
    # ==========================================================

    mine_failure_cases('itransformer', top_k=5, wandb_table=failure_table)
    mine_failure_cases('agcrn', top_k=5, wandb_table=failure_table)
    
    # ==================== 【WandB 一键推送】 ====================
    wandb.log({"Top Failure Cases Gallery": failure_table})
    wandb.finish()
    print(f"\n🎉 大功告成！所有翻车曲线、CSV 和指标已经同步至 WandB 与本地！")