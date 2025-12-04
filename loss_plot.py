import os
import numpy as np
import matplotlib.pyplot as plt
from config.config import (
    EPOCHS, PREDICT_STEPS, RESULTS_METRICS_DIR, RESULTS_FIGURES_DIR,
    DPI, FONT_FAMILY
)

def plot_training_loss(predict_step=1):
    """绘制本文模型与对比模型的训练损失曲线"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = [FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 加载损失数据
    # 本文模型损失
    main_loss = np.load(os.path.join(RESULTS_METRICS_DIR, f"main_model_loss_step_{predict_step}.npy"))
    main_train_loss = main_loss[0]
    main_val_loss = main_loss[1]
    # 对比模型损失
    comp_models = ["LSTM", "TCN", "CNN-LSTM"]
    comp_loss = {}
    for name in comp_models:
        loss = np.load(os.path.join(RESULTS_METRICS_DIR, f"{name}_loss_step_{predict_step}.npy"))
        comp_loss[name] = {"train": loss[0], "val": loss[1]}

    # 2. 创建画布
    plt.figure(figsize=(12, 6))
    # 绘制本文模型
    plt.plot(range(1, EPOCHS+1), main_train_loss, label="本文模型-训练损失",
             color="#2E86AB", linewidth=2, marker="o", markersize=3)
    plt.plot(range(1, EPOCHS+1), main_val_loss, label="本文模型-验证损失",
             color="#A23B72", linewidth=2, marker="s", markersize=3)
    # 绘制对比模型
    colors = ["#F18F01", "#C73E1D", "#7209B7"]
    markers = ["^", "D", "p"]
    for i, name in enumerate(comp_models):
        plt.plot(range(1, EPOCHS+1), comp_loss[name]["train"], label=f"{name}-训练损失",
                 color=colors[i], linewidth=1.5, marker=markers[i], markersize=2.5)
        plt.plot(range(1, EPOCHS+1), comp_loss[name]["val"], label=f"{name}-验证损失",
                 color=colors[i], linewidth=1.5, linestyle="--", marker=markers[i], markersize=2.5)

    # 3. 设置图表属性
    plt.xlabel("训练轮次（Epoch）", fontsize=12)
    plt.ylabel("损失值（MSE）", fontsize=12)
    plt.title(f"模型训练损失曲线（预测步长={predict_step}，{predict_step*10}分钟）", fontsize=14, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.xticks(range(0, EPOCHS+1, 5))

    # 4. 保存图片
    save_path = os.path.join(RESULTS_FIGURES_DIR, f"training_loss_step_{predict_step}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"✅ 训练损失曲线已保存至：{save_path}")

def plot_all_losses():
    """绘制所有预测步长的损失曲线"""
    for predict_step in PREDICT_STEPS:
        plot_training_loss(predict_step)