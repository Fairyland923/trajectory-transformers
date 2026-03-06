"""
基于HuggingFace Transformers的轨迹预测Transformer模型。

架构:
  - 输入投影: (2) -> (d_model)
  - 正弦位置编码
  - Transformer Encoder (多层自注意力)
  - 输出投影: 预测未来轨迹点

特点:
  - 继承自 PreTrainedModel，兼容 HuggingFace Trainer
  - 支持保存/加载模型
  - MSE损失函数
"""

import math
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional

from transformers import PreTrainedModel, PretrainedConfig
from transformers.utils import ModelOutput


# ============================================================
# 1. 模型配置
# ============================================================
class TrajectoryTransformerConfig(PretrainedConfig):
    """轨迹预测Transformer的配置类。"""

    model_type = "trajectory_transformer"

    def __init__(
        self,
        input_dim: int = 2,             # 输入特征维度（经度、纬度）
        d_model: int = 64,              # Transformer隐藏层维度
        nhead: int = 4,                 # 多头自注意力头数
        num_encoder_layers: int = 3,    # Encoder层数
        dim_feedforward: int = 256,     # 前馈网络维度
        dropout: float = 0.1,           # Dropout比率
        input_len: int = 60,            # 输入序列长度
        pred_len: int = 10,             # 预测序列长度
        activation: str = "gelu",       # 激活函数
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.input_len = input_len
        self.pred_len = pred_len
        self.activation = activation


# ============================================================
# 2. 模型输出
# ============================================================
@dataclass
class TrajectoryPredictionOutput(ModelOutput):
    """模型输出，兼容HuggingFace Trainer。

    Attributes:
        loss: MSE损失（训练时计算）
        logits: 预测轨迹 (batch, pred_len, input_dim)
    """
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None


# ============================================================
# 3. 位置编码
# ============================================================
class PositionalEncoding(nn.Module):
    """正弦/余弦位置编码。"""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model) 加上位置编码后的张量
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ============================================================
# 4. Transformer 轨迹预测模型
# ============================================================
class TrajectoryTransformerModel(PreTrainedModel):
    """
    基于Transformer Encoder的轨迹预测模型。

    架构:
        输入 (batch, input_len, 2)
          ↓ Linear投影
        (batch, input_len, d_model)
          ↓ 位置编码
        (batch, input_len, d_model)
          ↓ Transformer Encoder
        (batch, input_len, d_model)
          ↓ 平均池化
        (batch, d_model)
          ↓ MLP输出层
        (batch, pred_len, 2)
    """

    config_class = TrajectoryTransformerConfig

    def __init__(self, config: TrajectoryTransformerConfig):
        super().__init__(config)

        # 输入投影: (input_dim) -> (d_model)
        self.input_projection = nn.Linear(config.input_dim, config.d_model)

        # 位置编码
        self.pos_encoder = PositionalEncoding(
            config.d_model, max_len=config.input_len + config.pred_len, dropout=config.dropout
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation=config.activation,
            batch_first=True,  # 输入格式: (batch, seq, feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_encoder_layers
        )

        # 输出投影: 将编码器输出映射为预测值
        self.output_projection = nn.Sequential(
            nn.Linear(config.d_model, config.dim_feedforward),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim_feedforward, config.pred_len * config.input_dim),
        )

        # 初始化权重
        self.post_init()

    def forward(
        self,
        input_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> TrajectoryPredictionOutput:
        """
        前向传播。

        Args:
            input_values: 输入轨迹 (batch, input_len, input_dim)
            labels: 目标轨迹 (batch, pred_len, input_dim)，训练时提供

        Returns:
            TrajectoryPredictionOutput: 包含 loss 和 logits
        """
        # 投影到d_model维度
        x = self.input_projection(input_values)  # (batch, input_len, d_model)

        # 添加位置编码
        x = self.pos_encoder(x)

        # Transformer编码
        x = self.transformer_encoder(x)  # (batch, input_len, d_model)

        # 平均池化所有时间步
        x = x.mean(dim=1)  # (batch, d_model)

        # 投影为预测值
        pred = self.output_projection(x)  # (batch, pred_len * input_dim)
        pred = pred.view(-1, self.config.pred_len, self.config.input_dim)  # (batch, pred_len, input_dim)

        # 计算损失
        loss = None
        if labels is not None:
            loss_fn = nn.MSELoss()
            loss = loss_fn(pred, labels)

        return TrajectoryPredictionOutput(loss=loss, logits=pred)
