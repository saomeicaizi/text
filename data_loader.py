import os
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler
from config.config import (
    DATA_RAW_PATH, DATA_PROCESSED_PATH, FEATURE_ORDER, FEATURE_NUM,
    TARGET_FEATURE_INDEX, HISTORY_STEP, PREDICT_STEPS, TRAIN_TEST_SPLIT
)
from utils.data_utils import create_sequence

def calculate_adj_matrix(data_scaled):
    """计算特征邻接矩阵（皮尔逊相关系数绝对值，替代论文最大互信息）"""
    adj_matrix = np.zeros((FEATURE_NUM, FEATURE_NUM))
    for i in range(FEATURE_NUM):
        for j in range(FEATURE_NUM):
            corr = np.corrcoef(data_scaled[:, i], data_scaled[:, j])[0, 1]
            adj_matrix[i, j] = np.abs(corr)  # 关联强度∈[0,1]
    return adj_matrix

def load_and_preprocess(predict_step=1):
    """
    加载原始数据→预处理→保存过程数据
    predict_step: 当前预测步长（默认1）
    返回：X_train, X_test, y_train, y_test, scaler, adj_matrix
    """
    # 1. 加载原始数据
    try:
        df = pd.read_csv(DATA_RAW_PATH)
        assert list(df.columns) == FEATURE_ORDER, f"CSV表头需为：{FEATURE_ORDER}"
        assert df.shape[1] == FEATURE_NUM, f"数据需包含{FEATURE_NUM}个特征"
        data = df.values
        print(f"✅ 成功加载原始数据：{DATA_RAW_PATH}，数据形状：{data.shape}")
    except Exception as e:
        # 生成示例数据（10分钟分辨率，1年：365*24*6=52560个样本）
        print(f"⚠️  加载真实数据失败：{e}，生成示例数据")
        data = np.random.randn(52560, FEATURE_NUM) * 100
        # 保存示例数据供参考
        df_example = pd.DataFrame(data, columns=FEATURE_ORDER)
        df_example.to_csv(os.path.join(DATA_PROCESSED_PATH, "example_data.csv"), index=False)
        print(f"ℹ️  示例数据已保存至：{os.path.join(DATA_PROCESSED_PATH, 'example_data.csv')}")

    # 2. 数据归一化（论文式(10)）
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)
    # 保存归一化器
    with open(os.path.join(DATA_PROCESSED_PATH, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print(f"✅ 归一化器已保存至：data/processed/scaler.pkl")

    # 3. 构建输入输出序列（按当前预测步长）
    X, y = create_sequence(
        data_scaled=data_scaled,
        history_step=HISTORY_STEP,
        predict_step=predict_step,
        target_index=TARGET_FEATURE_INDEX
    )
    print(f"✅ 序列构建完成：X形状={X.shape}，y形状={y.shape}")

    # 4. 划分训练集/测试集
    split_idx = int(len(X) * TRAIN_TEST_SPLIT)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    # 保存训练集/测试集（按预测步长区分）
    np.save(os.path.join(DATA_PROCESSED_PATH, f"X_train_step_{predict_step}.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED_PATH, f"X_test_step_{predict_step}.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED_PATH, f"y_train_step_{predict_step}.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED_PATH, f"y_test_step_{predict_step}.npy"), y_test)
    print(f"✅ 训练集/测试集已保存（预测步长={predict_step}）")

    # 5. 计算并保存邻接矩阵（仅计算1次）
    adj_matrix_path = os.path.join(DATA_PROCESSED_PATH, "adj_matrix.npy")
    if not os.path.exists(adj_matrix_path):
        adj_matrix = calculate_adj_matrix(data_scaled)
        np.save(adj_matrix_path, adj_matrix)
        print(f"✅ 邻接矩阵已保存至：data/processed/adj_matrix.npy")
    else:
        adj_matrix = np.load(adj_matrix_path)
        print(f"ℹ️  邻接矩阵已存在，直接加载")

    return X_train, X_test, y_train, y_test, scaler, adj_matrix