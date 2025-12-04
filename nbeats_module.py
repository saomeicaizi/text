import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense
from tensorflow.keras.models import Model
from config.config import HISTORY_STEP, PREDICT_STEPS

class NBeatsUnit(Layer):
    """N-BEATS单元（论文2.1节）"""
    def __init__(self, units=128, is_trend=False, predict_step=1):
        super(NBeatsUnit, self).__init__()
        self.units = units
        self.is_trend = is_trend
        self.predict_step = predict_step

        # 4层全连接
        self.fc1 = Dense(units, activation='relu')
        self.fc2 = Dense(units, activation='relu')
        self.fc3 = Dense(units, activation='relu')
        self.fc4 = Dense(units, activation='relu')

        # 预测系数层
        self.theta_f = Dense(predict_step)   # 正向预测（预测步长）
        self.theta_b = Dense(HISTORY_STEP)   # 反向预测（历史步长）

        # 趋势模块：3阶多项式
        if self.is_trend:
            self.poly_order = 3
            self.trend_proj = Dense(self.poly_order + 1)
        # 残差模块：线性层
        else:
            self.res_proj = Dense(predict_step)

    def build(self, input_shape):
        # 实现build方法，input_shape为(st_feat_shape, history_power_shape)
        super().build(input_shape)

    def call(self, inputs):
        x, history_seq = inputs  # 改为从列表解包输入
        # 全连接特征提取
        h = self.fc1(x)
        h = self.fc2(h)
        h = self.fc3(h)
        h = self.fc4(h)

        # 预测系数
        theta_f = self.theta_f(h)
        theta_b = self.theta_b(h)

        # 正向预测
        if self.is_trend:
            # 3阶多项式拟合
            t = tf.range(self.predict_step, dtype=tf.float32) / self.predict_step
            poly_basis = tf.stack([t**i for i in range(self.poly_order + 1)], axis=-1)
            poly_coeff = self.trend_proj(theta_f)
            forward_pred = tf.matmul(poly_coeff, tf.transpose(poly_basis))
        else:
            forward_pred = self.res_proj(theta_f)

        # 反向残差更新
        backward_pred = theta_b
        residual = history_seq - backward_pred

        return forward_pred, residual

class NBeatsModel(Model):
    """N-BEATS整体（论文2节）"""
    def __init__(self, stack_num=3, predict_step=1):
        super(NBeatsModel, self).__init__()
        self.stack_num = stack_num
        self.predict_step = predict_step

        # 模块堆
        self.trend_stack = [NBeatsUnit(128, is_trend=True, predict_step=predict_step)
                           for _ in range(stack_num)]
        self.res_stack = [NBeatsUnit(128, is_trend=False, predict_step=predict_step)
                         for _ in range(stack_num)]

        # 输入投影
        self.input_proj = Dense(128, activation='relu')

    def build(self, input_shape):
        # input_shape = [(None, 64), (None, 144)]
        st_feat_shape, history_power_shape = input_shape
        self.input_proj.build(st_feat_shape)
        # 为每个单元构建输入形状
        for unit in self.trend_stack + self.res_stack:
            unit.build([st_feat_shape, history_power_shape])
        super().build(input_shape)

    def call(self, inputs):
        st_feat, history_power = inputs  # 从列表解包输入
        # 输入投影
        x = self.input_proj(st_feat)
        total_pred = tf.zeros((tf.shape(x)[0], self.predict_step), dtype=tf.float32)

        # 趋势模块堆
        for unit in self.trend_stack:
            pred, x = unit([x, history_power])  # 改为列表输入
            total_pred += pred

        # 残差模块堆
        for unit in self.res_stack:
            pred, x = unit([x, history_power])  # 改为列表输入
            total_pred += pred

        return total_pred