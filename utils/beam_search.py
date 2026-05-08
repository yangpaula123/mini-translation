import torch
import torch.nn.functional as F
from configs import Config


def _normalize_score(score, length, alpha):
    """对 beam 分数做长度归一化，防止偏好短句子

    Args:
        score: 累计 log probability
        length: 序列长度（含 <sos>）
        alpha: 长度惩罚指数，0 表示不惩罚

    Returns:
        归一化后的分数
    """
    if alpha == 0 or length == 0:
        return score
    return score / (length ** alpha)


def translate_beam(sentence, model, zh_tokenizer, en_tokenizer, device,
                   beam_size=None, max_len=None, length_penalty=None):
    """使用beam search进行翻译

    Args:
        sentence: 输入句子
        model: 翻译模型
        zh_tokenizer: 中文分词器
        en_tokenizer: 英文分词器
        device: 设备
        beam_size: beam search大小，默认使用Config.BEAM_SIZE
        max_len: 最大生成长度，默认使用Config.MAX_LEN
        length_penalty: 长度惩罚指数，默认使用Config.LENGTH_PENALTY

    Returns:
        translation: 翻译结果
        best_attns: 注意力权重
    """
    # 使用默认配置值
    if beam_size is None:
        beam_size = Config.BEAM_SIZE
    if max_len is None:
        max_len = Config.MAX_LEN
    if length_penalty is None:
        length_penalty = Config.LENGTH_PENALTY

    model.eval()

    # =========================
    # Encoder
    # =========================
    src = zh_tokenizer.encode(sentence, add_sos=True, add_eos=True)
    src_tensor = torch.tensor(src).unsqueeze(0).to(device)

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)

    # =========================
    # Beam 初始化
    # =========================
    # (tokens, raw_log_prob, hidden_state, attentions)
    beams = [(
        [en_tokenizer.stoi["<sos>"]],  # tokens
        0.0,                           # log prob (原始累计)
        hidden,                        # hidden state
        []                             # attentions
    )]

    completed = []

    # =========================
    # 开始生成
    # =========================
    for _ in range(max_len):

        new_beams = []

        for tokens, score, hidden, attns in beams:

            # 如果已经结束，移到 completed 并用 length_penalty 重算分数
            if tokens[-1] == en_tokenizer.stoi["<eos>"]:
                norm_score = _normalize_score(score, len(tokens), length_penalty)
                completed.append((tokens, norm_score, attns))
                continue

            input_token = torch.tensor([[tokens[-1]]]).to(device)

            with torch.no_grad():
                output, new_hidden, attn = model.decoder(
                    input_token, hidden, encoder_outputs
                )

            log_probs = F.log_softmax(output.squeeze(1), dim=-1)

            # 选 top-k
            topk_log_probs, topk_ids = torch.topk(log_probs, beam_size)

            for i in range(beam_size):
                new_token = topk_ids[0][i].item()
                new_score = score + topk_log_probs[0][i].item()

                new_beams.append((
                    tokens + [new_token],
                    new_score,
                    new_hidden,
                    attns + [attn]
                ))

        # 用归一化后的分数排序，选最优 k 个
        beams = sorted(
            new_beams,
            key=lambda x: _normalize_score(x[1], len(x[0]), length_penalty),
            reverse=True
        )[:beam_size]

    # =========================
    # 选最优结果
    # =========================
    if len(completed) == 0:
        # 把未完成的 beam 用长度惩罚算分后加入候选
        for tokens, score, attns in beams:
            norm_score = _normalize_score(score, len(tokens), length_penalty)
            completed.append((tokens, norm_score, attns))

    best_tokens, best_score, best_attns = sorted(
        completed, key=lambda x: x[1], reverse=True
    )[0]

    # 去掉 <sos>
    best_tokens = best_tokens[1:]

    # 截断 <eos>
    if en_tokenizer.stoi["<eos>"] in best_tokens:
        idx = best_tokens.index(en_tokenizer.stoi["<eos>"])
        best_tokens = best_tokens[:idx]

    translation = en_tokenizer.decode(best_tokens)

    return translation, best_attns
