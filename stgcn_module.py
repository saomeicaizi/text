import tensorflow as tf
from tensorflow.keras.layers import Layer, AveragePooling1D, Conv1D, GlobalAveragePooling1D
from tensorflow.keras.models import Model

class GraphConvLayer(Layer):
    """图卷积层（论文1.1节）"""
    def __init__(self, units):
        super(GraphConvLayer, self).__init__()
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True,
            name='gcn_weight'
        )
        super().build(input_shape)  # 必须调用父类build

    def call(self, inputs, adj_matrix):
        batch_size, seq_len, n_nodes = inputs.shape
        # 提取单个邻接矩阵（所有样本复用）
        adj = tf.squeeze(adj_matrix[:, 0, :, :])
        # 自连接：Ã = A + I
        adj = adj + tf.eye(n_nodes, dtype=tf.float32)
        # 度矩阵标准化
        degree = tf.linalg.diag(tf.reduce_sum(adj, axis=1))
        degree_inv_sqrt = tf.linalg.inv(tf.sqrt(degree + 1e-8))
        adj_norm = tf.matmul(tf.matmul(degree_inv_sqrt, adj), degree_inv_sqrt)

        # 图卷积计算
        inputs_reshaped = tf.reshape(inputs, (-1, n_nodes))
        gcn_out = tf.matmul(inputs_reshaped, adj_norm)
        gcn_out = tf.matmul(gcn_out, self.W)
        gcn_out = tf.reshape(gcn_out, (batch_size, seq_len, self.units))
        return tf.nn.relu(gcn_out)

class SequenceDecompositionModule(Layer):
    """序列分解模块（论文1.2.2节）"""
    def __init__(self, window_size=24):
        super(SequenceDecompositionModule, self).__init__()
        self.avg_pool = AveragePooling1D(
            pool_size=window_size, strides=1, padding='same'
        )

    def build(self, input_shape):
        super().build(input_shape)  # 实现build方法消除警告

    def call(self, x):
        trend_seq = self.avg_pool(x)  # 趋势序列
        residual_seq = x - trend_seq  # 残差序列
        return trend_seq, residual_seq

class MultiResolutionGatedConv(Layer):
    """多分辨率门控卷积（论文1.2.1节）"""
    def __init__(self, filters=64):
        super(MultiResolutionGatedConv, self).__init__()
        self.conv3 = Conv1D(filters, 3, padding='same', activation='relu')
        self.conv5 = Conv1D(filters, 5, padding='same', activation='relu')
        self.conv7 = Conv1D(filters, 7, padding='same', activation='relu')
        self.gate = Conv1D(filters * 3, 3, padding='same', activation='sigmoid')
        self.proj = Conv1D(filters, 1, padding='same')

    def build(self, input_shape):
        super().build(input_shape)  # 实现build方法消除警告

    def call(self, x):
        # 多分辨率特征提取
        conv3_out = self.conv3(x)
        conv5_out = self.conv5(x)
        conv7_out = self.conv7(x)
        multi_feat = tf.concat([conv3_out, conv5_out, conv7_out], axis=-1)
        # 门控机制
        gate_weight = self.gate(x)
        gated_feat = multi_feat * gate_weight
        # 特征融合
        return self.proj(gated_feat)

class ImprovedSTGCN(Model):
    """改进STGCN整体（论文1节）"""
    def __init__(self, filters=64):
        super(ImprovedSTGCN, self).__init__()
        self.filters = filters
        self.decompose = SequenceDecompositionModule()
        self.mr_conv_trend = MultiResolutionGatedConv(filters)
        self.mr_conv_res = MultiResolutionGatedConv(filters)
        self.gcn = GraphConvLayer(filters)
        self.res_proj = Conv1D(filters, 1, padding='same')

    def build(self, input_shape):
        # 显式实现build方法，消除警告
        self.decompose.build(input_shape)
        self.mr_conv_trend.build(input_shape)
        self.mr_conv_res.build(input_shape)
        self.gcn.build(input_shape)
        self.res_proj.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, adj_matrix):
        # 序列分解
        trend_seq, res_seq = self.decompose(inputs)
        # 时间特征提取
        time_feat_trend = self.mr_conv_trend(trend_seq)
        time_feat_res = self.mr_conv_res(res_seq)
        time_feat = time_feat_trend + time_feat_res
        # 空间特征提取
        spatial_feat = self.gcn(inputs, adj_matrix)
        # 时空融合+残差连接
        st_feat = time_feat + spatial_feat + self.res_proj(inputs)
        # 全局池化
        return GlobalAveragePooling1D()(st_feat)