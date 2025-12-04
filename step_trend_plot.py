import os
import numpy as np
import matplotlib.pyplot as plt
from config.config import (
    PREDICT_STEPS, COMPARISON_METRICS_PATH, RESULTS_FIGURES_DIR,
    DPI, FONT_FAMILY
)

def plot_step_trend(metric_type="MAE"):
    """
    绘制预测步长-性能趋势图
    metric_type: 指标类型（"MAE"或"RMSE"）
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = [FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 加载对比指标
    all_metrics = np.load(COMPARISON_METRICS_PATH, allow_pickle=True).item()
    model_names = list(all_metrics[PREDICT_STEPS[0]].keys())
    # 预测步长（转换为分钟）
    step_minutes = [step * 10 for step in PREDICT_STEPS]

    # 2. 整理趋势数据
    trend_data = {}
    for model in model_names:
        trend_data[model] = [all_metrics[step][model][metric_type] for step in PREDICT_STEPS]

    # 3. 创建画布
    plt.figure(figsize=(12, 6))
    # 线条样式
    line_styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D"]
    colors = ["#2E86AB", "#F18F01", "#C73E1D", "#7209B7"]

    # 4. 绘制每个模型的趋势线
    for i, (model, data) in enumerate(trend_data.items()):
        plt.plot(
            step_minutes,
            data,
            label=model,
            color=colors[i],
            linewidth=2,
            linestyle=line_styles[i],
            marker=markers[i],
            markersize=6,
            markerfacecolor="white",
            markeredgecolor=colors[i],
            markeredgewidth=1.5
        )

    # 5. 设置图表属性
    plt.xlabel("预测时间（分钟）", fontsize=12)
    plt.ylabel(f"{metric_type}（kW）", fontsize=12)
    plt.title(f"预测时间对模型{metric_type}的影响趋势（10分钟分辨率）", fontsize=14, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.xticks(step_minutes)

    # 6. 在每个数据点添加数值标签
    for model, data in trend_data.items():
        for step, value in zip(step_minutes, data):
            plt.text(
                step,
                value + 0.15,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=9
            )

    # 7. 保存图片
    save_path = os.path.join(RESULTS_FIGURES_DIR, f"step_trend_{metric_type.lower()}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"✅ 预测步长趋势图已保存至：{save_path}")

def plot_all_trends():
    """绘制MAE和RMSE两种指标的趋势图"""
    plot_step_trend(metric_type="MAE")
    plot_step_trend(metric_type="RMSE")