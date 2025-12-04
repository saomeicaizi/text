import tensorflow as tf
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Conv1D, MaxPooling1D, Flatten, concatenate
)
from tensorflow.keras.models import Model
from config.config import HISTORY_STEP, FEATURE_NUM

def build_lstm(predict_step=1):
    """构建LSTM模型（对比模型1）"""
    inputs = Input(shape=(HISTORY_STEP, FEATURE_NUM))
    x = LSTM(128, return_sequences=False)(inputs)
    outputs = Dense(predict_step)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

def build_tcn(predict_step=1):
    """构建TCN模型（对比模型2，用Conv1D+ dilation替代循环）"""
    inputs = Input(shape=(HISTORY_STEP, FEATURE_NUM))
    # TCN核心：膨胀卷积
    x = Conv1D(64, 3, dilation_rate=1, padding='same', activation='relu')(inputs)
    x = Conv1D(64, 3, dilation_rate=2, padding='same', activation='relu')(x)
    x = Conv1D(64, 3, dilation_rate=4, padding='same', activation='relu')(x)
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    outputs = Dense(predict_step)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

def build_cnn_lstm(predict_step=1):
    """构建CNN-LSTM模型（对比模型3）"""
    inputs = Input(shape=(HISTORY_STEP, FEATURE_NUM))
    # CNN提取局部特征
    cnn_out = Conv1D(64, 3, padding='same', activation='relu')(inputs)
    cnn_out = MaxPooling1D(pool_size=2)(cnn_out)
    # LSTM提取时序特征
    lstm_out = LSTM(128, return_sequences=False)(cnn_out)
    # 预测输出
    outputs = Dense(predict_step)(lstm_out)
    model = Model(inputs=inputs, outputs=outputs)
    return model