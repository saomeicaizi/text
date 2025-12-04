import os
from config.config import (
    PROJECT_ROOT, DATA_RAW_PATH, DATA_PROCESSED_PATH,
    MODEL_SAVE_DIR, RESULTS_METRICS_DIR, RESULTS_FIGURES_DIR
)


def create_all_dirs():
    """创建项目所需所有文件夹"""
    # 1. 数据文件夹
    dirs = [
        os.path.dirname(DATA_RAW_PATH),  # data/raw
        DATA_PROCESSED_PATH,  # data/processed
        MODEL_SAVE_DIR,  # model/weights
        RESULTS_METRICS_DIR,  # results/metrics
        RESULTS_FIGURES_DIR  # results/figures
    ]

    # 2. 创建文件夹
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"✅ 创建文件夹：{dir_path}")
        else:
            print(f"ℹ️  文件夹已存在：{dir_path}")