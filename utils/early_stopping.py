# utils/early_stopping.py
import numpy as np
import torch
import os

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoints'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        os.makedirs(self.path, exist_ok=True) # 自动创建检查点文件夹

    def __call__(self, val_loss, model, model_name):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, model_name)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, model_name)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, model_name):
        # 验证集 loss 创新低时，保存模型
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), os.path.join(self.path, f'{model_name}_best.pth'))
        self.val_loss_min = val_loss