import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config.config import (
    TARGET_FEATURE_INDEX, FEATURE_NUM, RESULTS_METRICS_DIR
)


def denorm_power(scaler, power_scaled):
    """反归一化功率：恢复真实值"""
    # 构造与scaler输入维度一致的数据（仅功率非0）
    dummy_data = np.zeros((len(power_scaled), FEATURE_NUM))
    dummy_data[:, TARGET_FEATURE_INDEX] = power_scaled.squeeze()
    denorm_data = scaler.inverse_transform(dummy_data)
    return denorm_data[:, TARGET_FEATURE_INDEX]


def calculate_single_model_metrics(y_true, y_pred):
    """计算单个模型的评价指标（MAE、RMSE、R²）"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R²": r2}


def calculate_metrics(main_model, comp_models, X_test_main, X_test_comp, y_test, scaler, adj_test, predict_step):
    """计算所有模型的评价指标（本文模型+对比模型）"""
    # 1. 反归一化真实值
    y_true_denorm = denorm_power(scaler, y_test)

    # 2. 本文模型预测与指标
    print(f"\n📏 计算本文模型指标（预测步长={predict_step}）")
    y_pred_main_scaled = main_model.predict((X_test_main, adj_test), verbose=0)
    y_pred_main_denorm = denorm_power(scaler, y_pred_main_scaled)
    main_metrics = calculate_single_model_metrics(y_true_denorm, y_pred_main_denorm)

    # 3. 对比模型预测与指标
    comp_metrics = {}
    for name, model in comp_models.items():
        print(f"📏 计算{name}模型指标（预测步长={predict_step}）")
        y_pred_comp_scaled = model.predict(X_test_comp, verbose=0)
        y_pred_comp_denorm = denorm_power(scaler, y_pred_comp_scaled)
        comp_metrics[name] = calculate_single_model_metrics(y_true_denorm, y_pred_comp_denorm)

    # 4. 整合所有指标
    all_metrics = {
        "本文模型(STGCN-NBEATS)": main_metrics,
        **comp_metrics
    }
    return all_metrics


def save_metrics(metrics, predict_step):
    """保存单个预测步长的指标到txt文件"""
    metrics_str = f"===== 模型评价指标（预测步长={predict_step}，{predict_step * 10}分钟）=====\n"
    for model_name, metrics_dict in metrics.items():
        metrics_str += f"\n{model_name}:\n"
        metrics_str += f"  MAE: {metrics_dict['MAE']:.2f}\n"
        metrics_str += f"  RMSE: {metrics_dict['RMSE']:.2f}\n"
        metrics_str += f"  R²: {metrics_dict['R²']:.4f}\n"

    # 保存到本文模型指标文件
    main_metrics_path = os.path.join(RESULTS_METRICS_DIR, "main_model_metrics.txt")
    with open(main_metrics_path, "a", encoding="utf-8") as f:
        f.write(metrics_str)

    # 保存到对比模型指标文件
    comp_metrics_path = os.path.join(RESULTS_METRICS_DIR, "comparison_models_metrics.txt")
    with open(comp_metrics_path, "a", encoding="utf-8") as f:
        f.write(metrics_str)

    print(f"✅ 指标已保存至：{main_metrics_path}")
    return metrics_str