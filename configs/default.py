"""
默认配置文件
包含所有模型、训练和推理相关的默认参数
"""

import torch


class Config:
    """配置类，集中管理所有配置参数"""

    # ==================== 设备配置 ====================
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==================== 模型配置 ====================
    # 嵌入维度
    EMBED_DIM = 64
    # 隐藏层维度
    HIDDEN_DIM = 128
    # Dropout比率（如果需要）
    DROPOUT = 0.1

    # ==================== 训练配置 ====================
    # 训练轮数
    EPOCHS = 200
    # 学习率
    LR = 0.001
    # 批大小
    BATCH_SIZE = 32
    # 教师强制比率
    TEACHER_FORCING_RATIO = 0.5
    # 梯度裁剪阈值
    CLIP = 1.0

    # ==================== 推理配置 ====================
    # 最大生成长度
    MAX_LEN = 20
    # Beam search大小
    BEAM_SIZE = 3
    # 长度惩罚指数 (0=无惩罚, 推荐 0.6~1.0)
    LENGTH_PENALTY = 0.6

    # ==================== 路径配置 ====================
    # 模型保存目录
    CHECKPOINT_DIR = "checkpoints"
    # 数据目录
    DATA_DIR = "data"
    # 模型文件名
    MODEL_FILE = "model.pt"
    # 最佳模型文件名
    BEST_MODEL_FILE = "model_best.pt"

    # ==================== 特殊Token配置 ====================
    # Padding token索引
    PAD_IDX = 0
    # Start of sentence token索引
    SOS_IDX = 1
    # End of sentence token索引
    EOS_IDX = 2
    # Unknown token索引
    UNK_IDX = 3

    # ==================== 随机种子 ====================
    SEED = 42

    # ==================== 数据配置 ====================
    # 是否使用小写（英文）
    LOWERCASE = True
    # 最大句子长度（用于截断）
    MAX_SENTENCE_LENGTH = 50
    # 验证集比例
    VAL_SPLIT = 0.15

    # ==================== 日志配置 ====================
    # 打印间隔（多少个epoch打印一次）
    PRINT_EVERY = 10
    # 保存间隔（多少个epoch保存一次）
    SAVE_EVERY = 50

    @classmethod
    def get_model_path(cls, filename=None):
        """获取模型保存路径

        Args:
            filename: 模型文件名，如果为None则使用默认文件名

        Returns:
            模型文件的完整路径
        """
        if filename is None:
            filename = cls.MODEL_FILE
        return f"{cls.CHECKPOINT_DIR}/{filename}"

    @classmethod
    def get_best_model_path(cls):
        """获取最佳模型保存路径

        Returns:
            最佳模型文件的完整路径
        """
        return f"{cls.CHECKPOINT_DIR}/{cls.BEST_MODEL_FILE}"

    @classmethod
    def display_config(cls):
        """显示当前配置信息"""
        print("=" * 60)
        print("配置信息")
        print("=" * 60)
        print(f"设备: {cls.DEVICE}")
        print(f"嵌入维度: {cls.EMBED_DIM}")
        print(f"隐藏层维度: {cls.HIDDEN_DIM}")
        print(f"训练轮数: {cls.EPOCHS}")
        print(f"学习率: {cls.LR}")
        print(f"批大小: {cls.BATCH_SIZE}")
        print(f"最大生成长度: {cls.MAX_LEN}")
        print(f"Beam Search大小: {cls.BEAM_SIZE}")
        print(f"模型保存目录: {cls.CHECKPOINT_DIR}")
        print("=" * 60)
