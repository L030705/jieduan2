import pandas as pd
import numpy as np
import holidays # 需要 pip install holidays

def add_condition_meta(df: pd.DataFrame, train_ratio=0.7, temp_col='OT', load_col='OT'):
    """
    为数据集添加工况 Metadata 标签。
    注意：为防止数据穿越，所有统计阈值严格使用 train_set 计算！
    
    参数:
    - df: 原始数据的 pandas DataFrame
    - train_ratio: 训练集比例 (用于圈定计算分位数的数据范围)
    - temp_col: 代表温度的列名 (ETTh1 中通常是 OT)
    - load_col: 代表负荷的列名 (如果做纯负荷预测，可是 HUFL 等，或与 OT 是同一列)
    """
    df = df.copy()
    
    # 确保时间列格式正确 (假设列名为 'date')
    if not pd.api.types.is_datetime64_any_dtype(df['date']):
        df['date'] = pd.to_datetime(df['date'])
    
    # 圈定 Train Set 的结束索引
    train_end_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:train_end_idx]
    
    # ==========================================
    # Condition 1 & 2: 时间属性 (Weekend & Holiday)
    # ==========================================
    # 1. is_weekend (周六=5, 周日=6)
    df['is_weekend'] = df['date'].dt.dayofweek.isin([5, 6]).astype(int)
    
    # 2. is_holiday (使用 Python 的 holidays 库，指定中国节假日)
    cn_holidays = holidays.country_holidays('CN')
    df['is_holiday'] = df['date'].apply(lambda x: 1 if x in cn_holidays else 0)
    
    # ==========================================
    # Condition 3: 温度属性 (High/Normal/Low Temperature)
    # ==========================================
    # 严格在 train_df 上计算分位数
    temp_90 = train_df[temp_col].quantile(0.90)
    temp_10 = train_df[temp_col].quantile(0.10)
    
    def classify_temp(x):
        if x > temp_90: return 'high'
        elif x < temp_10: return 'low'
        else: return 'normal'
        
    df['temperature_level'] = df[temp_col].apply(classify_temp)
    
    # ==========================================
    # Condition 4: 负荷属性 (Peak Load)
    # ==========================================
    load_90 = train_df[load_col].quantile(0.90)
    df['is_peak'] = (df[load_col] > load_90).astype(int)
    
    # ==========================================
    # Condition 5: 突变属性 (Ramp)
    # ==========================================
    # 计算一阶差分的绝对值 r_t = |x_t - x_{t-1}|
    diff_abs = df[load_col].diff().abs().fillna(0)
    
    # 在 train_df 上计算差分的 90% 分位数作为 ramp threshold
    train_diff_abs = diff_abs.iloc[:train_end_idx]
    ramp_threshold = train_diff_abs.quantile(0.90)
    
    df['is_ramp'] = (diff_abs > ramp_threshold).astype(int)
    
    return df

# 测试代码
if __name__ == "__main__":
    # 假设你读取了 ETTh1 数据
      df_raw = pd.read_csv('data/ETTh1.csv')
      df_annotated = add_condition_meta(df_raw, train_ratio=0.7)
      print(df_annotated[['date', 'is_weekend', 'is_holiday', 'temperature_level', 'is_peak', 'is_ramp']].head(10))
      pass