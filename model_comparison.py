import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from config.config import (
    PREDICT_STEPS, COMPARISON_METRICS_PATH, RESULTS_FIGURES_DIR,
    DPI, FONT_FAMILY
)

def plot_model_comparison(metric_type="MAE"):
    """
    绘制多模型指标对比柱状图
    metric_type: 指标类型（"MAE"或"RMSE"）
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = [FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 加载对比指标
    all_metrics = np.load(COMPARISON_METRICS_PATH, allow_pickle=True).item()
    # 模型列表（本文模型+对比模型）
    model_names = list(all_metrics[PREDICT_STEPS[0]].keys())
    # 预测步长标签
    step_labels = [f"{step}步（{step*10}min）" for step in PREDICT_STEPS]

    # 2. 整理指标数据（模型×预测步长）
    metric_data = {}
    for model in model_names:
        metric_data[model] = [all_metrics[step][model][metric_type] for step in PREDICT_STEPS]

    # 3. 创建画布
    plt.figure(figsize=(14, 8))
    # 柱状图宽度与位置
    bar_width = 0.15
    x = np.arange(len(step_labels))

    # 4. 绘制每个模型的柱状图
    colors = ["#2E86AB", "#F18F01", "#C73E1D", "#7209B7"]  # 本文模型+3个对比模型
    for i, (model, data) in enumerate(metric_data.items()):
        plt.bar(
            x + i*bar_width,
            data,
            width=bar_width,
            label=model,
            color=colors[i],
            alpha=0.8,
            edgecolor="black",
            linewidth=0.5
        )

    # 5. 设置图表属性
    plt.xlabel("预测步长", fontsize=12)
    plt.ylabel(f"{metric_type}（kW）", fontsize=12)
    plt.title(f"不同模型{metric_type}对比图（10分钟分辨率）", fontsize=14, fontweight="bold")
    plt.xticks(x + bar_width*1.5, step_labels, fontsize=10)  # 居中显示x轴标签
    plt.legend(loc="upper left", fontsize=10)
    plt.grid(axis="y", alpha=0.3)

    # 6. 在柱状图上添加数值标签
    for i, (model, data) in enumerate(metric_data.items()):
        for j, value in enumerate(data):
            plt.text(
                x[j] + i*bar_width,
                value + 0.1,  # 数值标签位置（略高于柱子）
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    # 7. 保存图片
    save_path = os.path.join(RESULTS_FIGURES_DIR, f"model_comparison_{metric_type.lower()}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"✅ 模型{metric_type}对比图已保存至：{save_path}")

def plot_all_comparisons():
    """绘制MAE和RMSE两种指标的对比图"""
    plot_model_comparison(metric_type="MAE")
    plot_model_comparison(metric_type="RMSE")