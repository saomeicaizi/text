def load_trained_model(model_type, predict_step=1):
    """加载训练好的模型（本文模型/对比模型）"""
    if model_type == "本文模型":
        model = STGCN_NBEATS(predict_step=predict_step)
        # 构建模型（用dummy数据触发call，自动推断形状）
        dummy_X = np.random.randn(1, 144, 6)
        dummy_adj = expand_adj_matrix(np.random.randn(6,6), 1)
        _ = model((dummy_X, dummy_adj))  # 调用call方法自动构建
        # 加载权重
        weight_path = os.path.join(
            r"E:\github代码 - 副本\练习小论1\model\weights",
            f"stgcn_nbeats_weights_step_{predict_step}.h5"
        )
        model.load_weights(weight_path)
    elif model_type == "LSTM":
        model = build_lstm(predict_step=predict_step)
        model.build(input_shape=(None, 144, 6))
        weight_path = os.path.join(
            r"E:\github代码 - 副本\练习小论1\model\weights",
            f"lstm_weights_step_{predict_step}.h5"
        )
        model.load_weights(weight_path)
    elif model_type == "TCN":
        model = build_tcn(predict_step=predict_step)
        model.build(input_shape=(None, 144, 6))
        weight_path = os.path.join(
            r"E:\github代码 - 副本\练习小论1\model\weights",
            f"tcn_weights_step_{predict_step}.h5"
        )
        model.load_weights(weight_path)
    elif model_type == "CNN-LSTM":
        model = build_cnn_lstm(predict_step=predict_step)
        model.build(input_shape=(None, 144, 6))
        weight_path = os.path.join(
            r"E:\github代码 - 副本\练习小论1\model\weights",
            f"cnn_lstm_weights_step_{predict_step}.h5"
        )
        model.load_weights(weight_path)
    else:
        raise ValueError(f"未知模型类型：{model_type}")
    return model

# 其余代码保持不变...

def plot_prediction_curve(predict_step=1):
    """绘制单步预测曲线对比图（取前PLOT_SAMPLES个测试样本）"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = [FONT_FAMILY]
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 加载测试数据和模型
    X_test, _, y_test, scaler, adj_matrix = load_and_preprocess(predict_step)
    adj_test = expand_adj_matrix(adj_matrix, len(X_test))
    # 取前PLOT_SAMPLES个样本
    X_test_plot = X_test[:PLOT_SAMPLES]
    y_test_plot = y_test[:PLOT_SAMPLES]
    adj_test_plot = adj_test[:PLOT_SAMPLES]

    # 2. 加载所有模型
    models = {
        "本文模型(STGCN-NBEATS)": load_trained_model("本文模型", predict_step),
        "LSTM": load_trained_model("LSTM", predict_step),
        "TCN": load_trained_model("TCN", predict_step),
        "CNN-LSTM": load_trained_model("CNN-LSTM", predict_step)
    }

    # 3. 预测并反归一化
    y_true_denorm = denorm_power(scaler, y_test_plot)
    y_pred_denorm = {}
    for name, model in models.items():
        print(f"📊 预测{name}模型（预测步长={predict_step}）")
        if name == "本文模型(STGCN-NBEATS)":
            y_pred_scaled = model.predict((X_test_plot, adj_test_plot), verbose=0)
        else:
            y_pred_scaled = model.predict(X_test_plot, verbose=0)
        y_pred_denorm[name] = denorm_power(scaler, y_pred_scaled)

    # 4. 创建画布
    plt.figure(figsize=(14, 8))
    # 绘制真实值
    time_idx = np.arange(PLOT_SAMPLES) * 10  # 时间轴（分钟）
    plt.plot(time_idx, y_true_denorm, label="真实功率",
             color="black", linewidth=2.5, zorder=5)  # 真实值置于顶层

    # 5. 绘制各模型预测值
    colors = ["#2E86AB", "#F18F01", "#C73E1D", "#7209B7"]
    linestyles = ["-", "--", "-.", ":"]
    for i, (name, y_pred) in enumerate(y_pred_denorm.items()):
        plt.plot(time_idx, y_pred, label=name,
                 color=colors[i], linewidth=2, linestyle=linestyles[i], alpha=0.8)

    # 6. 设置图表属性
    plt.xlabel("时间（分钟，10分钟/步）", fontsize=12)
    plt.ylabel("功率（kW）", fontsize=12)
    plt.title(f"风功率超短期预测曲线对比（预测步长={predict_step}，前{PLOT_SAMPLES}个测试样本）",
              fontsize=14, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(alpha=0.3)
    # 标注波动较大区域（示例：第50-100个样本）
    if PLOT_SAMPLES > 100:
        plt.axvspan(50*10, 100*10, alpha=0.1, color="red", label="波动较大区域")

    # 7. 保存图片
    save_path = os.path.join(RESULTS_FIGURES_DIR, f"prediction_curve_step_{predict_step}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"✅ 预测曲线对比图已保存至：{save_path}")

def plot_all_prediction_curves():
    """绘制所有预测步长的预测曲线（建议仅绘制步长1，避免冗余）"""
    plot_prediction_curve(predict_step=1)  # 重点展示单步预测