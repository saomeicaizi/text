import os
import sys
import warnings

# ========================= 1. 环境配置（消除无关警告） =========================
# 关闭oneDNN提示
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# 忽略h5py版本警告
warnings.filterwarnings("ignore", category=UserWarning, module='h5py')

# ========================= 关键：将项目根路径加入Python环境 =========================
PROJECT_ROOT= r"E:\github代码 - 副本\练习小论1"
sys.path.append(PROJECT_ROOT)  # 确保所有子模块能被导入


from utils.dir_utils import create_all_dirs
from train_predict.trainer import train_all_models
from visualization.loss_plot import plot_all_losses
from visualization.model_comparison import plot_all_comparisons
from visualization.step_trend_plot import plot_all_trends
from visualization.prediction_curve import plot_all_prediction_curves

def main():
    """主运行函数：调用所有模块完成流程"""
    print("="*80)
    print("📋 基于改进STGCN与N-BEATS的风功率超短期预测（10分钟分辨率版）")
    print("="*80)

    # 1. 创建所有文件夹
    create_all_dirs()

    # 2. 训练所有模型（本文模型+对比模型）
    print(f"\n🚀 开始训练所有模型（覆盖预测步长：1/4/8/12/16）")
    all_metrics = train_all_models()

    # 3. 生成所有可视化图
    print(f"\n📊 开始生成可视化图表")
    plot_all_losses()          # 训练损失曲线
    plot_all_comparisons()     # 模型MAE/RMSE对比图
    plot_all_trends()          # 预测步长趋势图git --version
    plot_all_prediction_curves()  # 预测曲线对比图

    print(f"\n" + "="*80)
    print("🎉 所有流程完成！结果文件汇总：")
    print(f"1. 过程数据：data/processed（训练集、归一化器、邻接矩阵）")
    print(f"2. 模型权重：model/weights（本文模型+对比模型）")
    print(f"3. 评价指标：results/metrics（MAE/RMSE/R²）")
    print(f"4. 可视化图：results/figures（损失曲线、对比图、趋势图、预测曲线）")
    print("="*80)

if __name__ == "__main__":
    main()