import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.dataset import get_data
from models.seq2seq import Seq2Seq
from models.encoder import Encoder
from models.decoder import Decoder
from configs import Config
from utils.beam_search import translate_beam as translate


def set_seed(seed):
    """设置全局随机种子，确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pad_sequences(sequences, pad_idx):
    """将序列列表填充(pad)到相同长度"""
    max_len = max(len(seq) for seq in sequences)
    padded = []
    for seq in sequences:
        padded.append(seq + [pad_idx] * (max_len - len(seq)))
    return torch.tensor(padded)


def train():
    """训练主函数"""
    # 设置随机种子
    set_seed(Config.SEED)

    # 创建模型保存目录
    if not os.path.exists(Config.CHECKPOINT_DIR):
        os.makedirs(Config.CHECKPOINT_DIR)

    Config.display_config()

    # ========== 数据加载与划分 ==========
    data, zh_tokenizer, en_tokenizer = get_data()
    random.shuffle(data)

    val_size = max(1, int(len(data) * Config.VAL_SPLIT))
    train_data = data[val_size:]
    val_data = data[:val_size]

    print(f"训练数据: {len(train_data)} 条, 验证数据: {len(val_data)} 条")

    def encode_data(data_list):
        src, tgt = [], []
        for zh, en in data_list:
            src.append(zh_tokenizer.encode(zh, add_sos=True, add_eos=True))
            tgt.append(en_tokenizer.encode(en, add_sos=True, add_eos=True))
        return (
            pad_sequences(src, Config.PAD_IDX).to(Config.DEVICE),
            pad_sequences(tgt, Config.PAD_IDX).to(Config.DEVICE),
        )

    src_tensor, tgt_tensor = encode_data(train_data)
    val_src_tensor, val_tgt_tensor = encode_data(val_data)

    # ========== 模型初始化 ==========
    encoder = Encoder(len(zh_tokenizer.stoi), Config.EMBED_DIM, Config.HIDDEN_DIM)
    decoder = Decoder(len(en_tokenizer.stoi), Config.EMBED_DIM, Config.HIDDEN_DIM)
    model = Seq2Seq(encoder, decoder, Config.DEVICE).to(Config.DEVICE)

    criterion = nn.CrossEntropyLoss(ignore_index=Config.PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=Config.LR)

    print(f"开始训练，使用设备: {Config.DEVICE}")

    best_loss = float('inf')

    for epoch in range(Config.EPOCHS):
        # ===== 训练 =====
        model.train()
        optimizer.zero_grad()

        output, _ = model(src_tensor, tgt_tensor)

        output = output[:, 1:].reshape(-1, output.shape[-1])
        tgt = tgt_tensor[:, 1:].reshape(-1)

        loss = criterion(output, tgt)
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), Config.CLIP)

        optimizer.step()

        # ===== 验证 =====
        model.eval()
        with torch.no_grad():
            val_output, _ = model(val_src_tensor, val_tgt_tensor)
            val_output = val_output[:, 1:].reshape(-1, val_output.shape[-1])
            val_tgt_flat = val_tgt_tensor[:, 1:].reshape(-1)
            val_loss = criterion(val_output, val_tgt_flat)

        # ===== 日志与保存 =====
        if epoch % Config.PRINT_EVERY == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")

            if val_loss.item() < best_loss:
                best_loss = val_loss.item()
                torch.save(model.state_dict(), Config.get_best_model_path())
                print(f"  -> 保存最佳模型 (val_loss={best_loss:.4f})")

    # 保存最终模型
    torch.save(model.state_dict(), Config.get_model_path())
    print(f"\n训练完成！最佳验证损失: {best_loss:.4f}")
    print(f"模型已保存到 {Config.get_model_path()}")

    # ========== 测试翻译 ==========
    print("\n" + "=" * 50)
    print("测试翻译功能")
    print("=" * 50)

    test_sentences = ["我 爱 你", "你 好", "今 天 天 气 好"]
    for test_sentence in test_sentences:
        result, attn = translate(
            test_sentence, model, zh_tokenizer, en_tokenizer, Config.DEVICE
        )
        print(f"输入: {test_sentence}")
        print(f"输出: {result}")
        print("-" * 30)


if __name__ == "__main__":
    train()
