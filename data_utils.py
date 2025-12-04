import numpy as np
from config.config import FEATURE_NUM

def expand_adj_matrix(adj_matrix, target_len):
    """
    扩展邻接矩阵：将(FEATURE_NUM, FEATURE_NUM)扩展为(target_len, 1, FEATURE_NUM, FEATURE_NUM)
    适配训练/测试集样本数
    """
    expanded_adj = np.repeat(
        adj_matrix[np.newaxis, np.newaxis, :, :],
        repeats=target_len,
        axis=0
    )
    return expanded_adj

def create_sequence(data_scaled, history_step, predict_step, target_index):
    """
    构建输入输出序列
    data_scaled: 归一化后的数据 (样本数, FEATURE_NUM)
    history_step: 历史步长
    predict_step: 预测步长
    target_index: 目标特征索引（功率）
    返回：X (样本数, history_step, FEATURE_NUM), y (样本数, predict_step)
    """
    X, y = [], []
    for i in range(history_step, len(data_scaled) - predict_step + 1):
        # 输入：历史history_step个采样点的所有特征
        X.append(data_scaled[i - history_step:i, :])
        # 输出：未来predict_step个采样点的目标特征（功率）
        y.append(data_scaled[i:i + predict_step, target_index])
    return np.array(X), np.array(y)