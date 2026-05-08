import torch
import torch.nn as nn
from configs.model_config import ModelConfig


class Encoder(nn.Module):
    """编码器，使用GRU进行序列编码"""

    def __init__(self, vocab_size, embed_dim, hidden_dim):
        """初始化编码器

        Args:
            vocab_size: 词表大小
            embed_dim: 嵌入维度
            hidden_dim: 隐藏层维度
        """
        super().__init__()

        # 获取编码器配置
        encoder_config = ModelConfig.ENCODER_CONFIG
        embedding_config = ModelConfig.EMBEDDING_CONFIG

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=ModelConfig.get_pad_idx(),
            max_norm=embedding_config['max_norm'],
            norm_type=embedding_config['norm_type'],
            scale_grad_by_freq=embedding_config['scale_grad_by_freq'],
            sparse=embedding_config['sparse']
        )

        self.gru = nn.GRU(
            embed_dim, 
            hidden_dim,
            num_layers=encoder_config['num_layers'],
            batch_first=True,
            dropout=encoder_config['dropout'] if encoder_config['num_layers'] > 1 else 0
        )

    def forward(self, x):
        """前向传播

        Args:
            x: 输入序列，形状为 (batch, seq_len)

        Returns:
            outputs: 所有时间步的输出，形状为 (B, T, H)
            hidden: 最后的隐藏状态，形状为 (num_layers, B, H)
        """
        emb = self.embedding(x)        # (B, T, E)
        outputs, hidden = self.gru(emb)

        # outputs: (B, T, H)
        # hidden: (num_layers, B, H)

        return outputs, hidden