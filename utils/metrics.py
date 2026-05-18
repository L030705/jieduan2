# utils/metrics.py
import numpy as np

def MAE(pred, true):
    return np.mean(np.abs(pred - true))

def RMSE(pred, true):
    return np.sqrt(np.mean((pred - true) ** 2))

def metric(pred, true):
    mae = MAE(pred, true)
    rmse = RMSE(pred, true)
    return mae, rmse