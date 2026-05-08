import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from configs.model_config import ModelConfig


class Decoder(nn.Module):
    """带注意力机制的解码器"""

    def __init__(self, vocab_size, embed_dim, hidden_dim):
        """初始化解码器

        Args:
            vocab_size: 词表大小
            embed_dim: 嵌入维度
            hidden_dim: 隐藏层维度
        """
        super().__init__()

        # 获取解码器配置
        decoder_config = ModelConfig.DECODER_CONFIG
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
            embed_dim + hidden_dim, 
            hidden_dim, 
            num_layers=decoder_config['num_layers'],
            batch_first=True,
            dropout=decoder_config['dropout'] if decoder_config['num_layers'] > 1 else 0
        )

        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

        # attention projection
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)

    def attention(self, hidden, encoder_outputs):
        """计算注意力权重和上下文向量

        Args:
            hidden: 解码器隐藏状态，形状为 (1, B, H)
            encoder_outputs: 编码器输出，形状为 (B, T, H)

        Returns:
            context: 上下文向量，形状为 (B, 1, H)
            attn_weights: 注意力权重，形状为 (B, 1, T)
        """
        Q = self.W_q(hidden.transpose(0, 1))  # (B, 1, H)
        K = self.W_k(encoder_outputs)         # (B, T, H)
        V = self.W_v(encoder_outputs)

        scores = torch.matmul(Q, K.transpose(-2, -1))  # (B, 1, T)

        # 根据配置决定是否使用缩放
        if ModelConfig.ATTENTION_CONFIG['use_scale']:
            scores = scores / math.sqrt(K.size(-1))

        attn_weights = F.softmax(scores, dim=-1)       # (B, 1, T)

        context = torch.matmul(attn_weights, V)        # (B, 1, H)

        return context, attn_weights

    def forward(self, x, hidden, encoder_outputs):
        """前向传播

        Args:
            x: 输入token，形状为 (B, 1)
            hidden: 隐藏状态，形状为 (1, B, H)
            encoder_outputs: 编码器输出，形状为 (B, T, H)

        Returns:
            logits: 输出logits，形状为 (B, 1, vocab_size)
            hidden: 更新后的隐藏状态
            attn: 注意力权重
        """
        emb = self.embedding(x)  # (B, 1, E)

        # attention
        context, attn = self.attention(hidden, encoder_outputs)

        # concat
        rnn_input = torch.cat([emb, context], dim=-1)

        output, hidden = self.gru(rnn_input, hidden)

        # 拼接 context
        output = torch.cat([output, context], dim=-1)

        logits = self.fc(output)  # (B, 1, vocab)

        return logits, hidden, attn