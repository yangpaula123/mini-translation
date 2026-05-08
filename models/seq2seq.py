import torch
import torch.nn as nn
from configs import Config


class Seq2Seq(nn.Module):
    """序列到序列模型，包含编码器和解码器"""

    def __init__(self, encoder, decoder, device):
        """初始化Seq2Seq模型

        Args:
            encoder: 编码器
            decoder: 解码器
            device: 设备
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=None):
        """前向传播

        Args:
            src: 源序列，形状为 (batch, src_len)
            tgt: 目标序列，形状为 (batch, tgt_len)
            teacher_forcing_ratio: 教师强制比率，默认使用Config.TEACHER_FORCING_RATIO

        Returns:
            outputs: 输出logits，形状为 (batch, tgt_len, vocab_size)
            attentions: 注意力权重列表
        """
        # 使用默认配置值
        if teacher_forcing_ratio is None:
            teacher_forcing_ratio = Config.TEACHER_FORCING_RATIO

        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        vocab_size = self.decoder.fc.out_features

        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(self.device)

        encoder_outputs, hidden = self.encoder(src)

        # 第一个输入是 <sos>
        input = tgt[:, 0].unsqueeze(1)

        attentions = []

        for t in range(1, tgt_len):
            output, hidden, attn = self.decoder(input, hidden, encoder_outputs)

            outputs[:, t] = output.squeeze(1)
            attentions.append(attn)

            top1 = output.argmax(-1)

            input = tgt[:, t].unsqueeze(1) if torch.rand(1).item() < teacher_forcing_ratio else top1

        return outputs, attentions