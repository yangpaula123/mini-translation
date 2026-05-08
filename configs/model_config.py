"""
模型配置文件
包含模型架构相关的配置参数
"""

from .default import Config


class ModelConfig:
    """模型配置类"""

    # ==================== 编码器配置 ====================
    ENCODER_CONFIG = {
        'num_layers': 1,           # GRU层数
        'bidirectional': False,    # 是否使用双向GRU
        'dropout': 0.1,           # Dropout比率
    }

    # ==================== 解码器配置 ====================
    DECODER_CONFIG = {
        'num_layers': 1,           # GRU层数
        'bidirectional': False,    # 是否使用双向GRU
        'dropout': 0.1,           # Dropout比率
        'attention_type': 'dot',   # 注意力类型: 'additive' 或 'dot'
    }

    # ==================== 注意力配置 ====================
    ATTENTION_CONFIG = {
        'hidden_dim': 128,         # 注意力隐藏层维度
        'use_scale': True,         # 是否使用缩放点积
    }

    # ==================== 嵌入层配置 ====================
    EMBEDDING_CONFIG = {
        'padding_idx': None,       # 运行时使用 Config.PAD_IDX
        'max_norm': None,          # 嵌入向量的最大范数
        'norm_type': 2,            # 范数类型
        'scale_grad_by_freq': False,  # 是否根据词频缩放梯度
        'sparse': False,           # 是否使用稀疏梯度
    }

    @classmethod
    def get_pad_idx(cls):
        """获取实际的 padding index"""
        if cls.EMBEDDING_CONFIG['padding_idx'] is None:
            return Config.PAD_IDX
        return cls.EMBEDDING_CONFIG['padding_idx']

    @classmethod
    def get_encoder_config(cls, vocab_size, embed_dim, hidden_dim):
        """获取编码器完整配置

        Args:
            vocab_size: 词表大小
            embed_dim: 嵌入维度
            hidden_dim: 隐藏层维度

        Returns:
            编码器配置字典
        """
        config = {
            'vocab_size': vocab_size,
            'embed_dim': embed_dim,
            'hidden_dim': hidden_dim,
        }
        config.update(cls.ENCODER_CONFIG)
        return config

    @classmethod
    def get_decoder_config(cls, vocab_size, embed_dim, hidden_dim):
        """获取解码器完整配置

        Args:
            vocab_size: 词表大小
            embed_dim: 嵌入维度
            hidden_dim: 隐藏层维度

        Returns:
            解码器配置字典
        """
        config = {
            'vocab_size': vocab_size,
            'embed_dim': embed_dim,
            'hidden_dim': hidden_dim,
        }
        config.update(cls.DECODER_CONFIG)
        return config
