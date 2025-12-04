import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from config.config import (
    EPOCHS, BATCH_SIZE, LEARNING_RATE, PREDICT_STEPS,
    MAIN_MODEL_WEIGHTS, LSTM_WEIGHTS, TCN_WEIGHTS, CNN_LSTM_WEIGHTS,
    RESULTS_METRICS_DIR, COMPARISON_METRICS_PATH
)
from model.combined_model import STGCN_NBEATS
from model.comparison_models import build_lstm, build_tcn, build_cnn_lstm
from utils.data_utils import expand_adj_matrix
from data_processing.data_loader import load_and_preprocess
from train_predict.predictor import calculate_metrics, save_metrics

def train_main_model(predict_step=1):
    """训练本文模型（改进STGCN+N-BEATS）"""
    # 1. 加载数据
    X_train, X_test, y_train, y_test, scaler, adj_matrix = load_and_preprocess(predict_step)
    # 扩展邻接矩阵
    adj_train = expand_adj_matrix(adj_matrix, len(X_train))
    adj_test = expand_adj_matrix(adj_matrix, len(X_test))

    # 2. 构建模型（移除手动build调用，让fit自动推断）
    model = STGCN_NBEATS(predict_step=predict_step)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )

    # 3. 训练模型
    print(f"\n🚀 开始训练本文模型（预测步长={predict_step}）")
    history = model.fit(
        x=(X_train, adj_train),
        y=y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=((X_test, adj_test), y_test),
        shuffle=True,
        verbose=1
    )

    # 4. 保存模型权重
    model.save_weights(MAIN_MODEL_WEIGHTS.replace(".h5", f"_step_{predict_step}.h5"))
    print(f"✅ 本文模型权重已保存（预测步长={predict_step}）")

    # 5. 保存训练损失
    np.save(os.path.join(RESULTS_METRICS_DIR, f"main_model_loss_step_{predict_step}.npy"),
            np.array([history.history['loss'], history.history['val_loss']]))
    return model, X_test, y_test, scaler, adj_test

# 其余代码保持不变...
# 其余代码（train_comparison_models/train_all_models）保持不变

def train_comparison_models(predict_step=1):
    """训练对比模型（LSTM/TCN/CNN-LSTM）"""
    # 1. 加载数据（无需邻接矩阵）
    X_train, X_test, y_train, y_test, scaler, _ = load_and_preprocess(predict_step)

    # 2. 定义对比模型字典
    models = {
        "LSTM": build_lstm(predict_step),
        "TCN": build_tcn(predict_step),
        "CNN-LSTM": build_cnn_lstm(predict_step)
    }
    weights_paths = {
        "LSTM": LSTM_WEIGHTS.replace(".h5", f"_step_{predict_step}.h5"),
        "TCN": TCN_WEIGHTS.replace(".h5", f"_step_{predict_step}.h5"),
        "CNN-LSTM": CNN_LSTM_WEIGHTS.replace(".h5", f"_step_{predict_step}.h5")
    }

    # 3. 训练每个对比模型
    trained_models = {}
    for name, model in models.items():
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='mse',
            metrics=['mae']
        )
        print(f"\n🚀 开始训练{name}模型（预测步长={predict_step}）")
        history = model.fit(
            x=X_train,
            y=y_train,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=(X_test, y_test),
            shuffle=True,
            verbose=1
        )
        # 保存权重和损失
        model.save_weights(weights_paths[name])
        np.save(os.path.join(RESULTS_METRICS_DIR, f"{name}_loss_step_{predict_step}.npy"),
                np.array([history.history['loss'], history.history['val_loss']]))
        trained_models[name] = model
        print(f"✅ {name}模型训练完成，权重已保存")

    return trained_models, X_test, y_test, scaler

def train_all_models():
    """训练所有模型（本文模型+对比模型），覆盖所有预测步长"""
    # 存储所有模型的评价指标
    all_metrics = {}

    for predict_step in PREDICT_STEPS:
        print(f"\n" + "="*80)
        print(f"📊 开始训练所有模型（预测步长={predict_step}，对应{predict_step*10}分钟）")
        print(f"="*80)

        # 1. 训练本文模型
        main_model, X_test_main, y_test_main, scaler_main, adj_test_main = train_main_model(predict_step)

        # 2. 训练对比模型
        comp_models, X_test_comp, y_test_comp, scaler_comp = train_comparison_models(predict_step)

        # 3. 计算当前步长的所有模型指标
        metrics_step = calculate_metrics(
            main_model=main_model,
            comp_models=comp_models,
            X_test_main=X_test_main,
            X_test_comp=X_test_comp,
            y_test=y_test_main,
            scaler=scaler_main,
            adj_test=adj_test_main,
            predict_step=predict_step
        )
        all_metrics[predict_step] = metrics_step

        # 4. 保存当前步长指标
        save_metrics(metrics_step, predict_step)

    # 5. 保存所有步长的对比指标
    np.save(COMPARISON_METRICS_PATH, all_metrics)
    print(f"\n✅ 所有模型训练完成，对比指标已保存至：{COMPARISON_METRICS_PATH}")
    return all_metrics