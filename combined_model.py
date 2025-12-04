import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.models import Model
from model.stgcn_module import ImprovedSTGCN
from model.nbeats_module import NBeatsModel
from config.config import TARGET_FEATURE_INDEX

class STGCN_NBEATS(Model):
    """改进STGCN + N-BEATS组合模型（论文3节）"""
    def __init__(self, stgcn_filters=64, nbeats_stack=3, predict_step=1):
        super(STGCN_NBEATS, self).__init__()
        # 改进STGCN模块
        self.improved_stgcn = ImprovedSTGCN(filters=stgcn_filters)
        # N-BEATS模块
        self.nbeats = NBeatsModel(stack_num=nbeats_stack, predict_step=predict_step)
        self.predict_step = predict_step

    def call(self, inputs):
        """
        inputs：(X, adj_matrix)
        X：输入时序数据 (batch, 144, 6)
        adj_matrix：扩展后的邻接矩阵 (batch, 1, 6, 6)
        """
        X, adj_matrix = inputs
        # 1. STGCN提取时空特征
        st_feat = self.improved_stgcn(X, adj_matrix)
        # 2. 提取历史功率序列
        history_power = X[:, :, TARGET_FEATURE_INDEX]
        # 3. N-BEATS预测
        return self.nbeats([st_feat, history_power])  # 改为列表形式输入

    # 移除错误的build方法，让Keras自动推断输入形状

    # 可选：显式构建模型，避免未build警告
    def build(self, input_shapes):
        # input_shapes: (X_shape, adj_shape) → ((None,144,6), (None,1,6,6))
        X_shape, adj_shape = input_shapes
        # 构建STGCN
        self.improved_stgcn.build(X_shape)
        # 构建N-BEATS（STGCN输出64维 → N-BEATS输入128维）
        self.nbeats.build(input_shapes=[(None, 64), (None, 144)])
        self.built = True