import random
from configs import Config
from .tokenizer import Tokenizer

# 1. toy 平行语料
raw_data = [
    ("我 爱 你", "i love you"),
    ("你 好", "hello"),
    ("今 天 天 气 好", "today weather good"),
    ("我 喜 欢 学 习", "i like study"),
    ("他 很 聪 明", "he is smart"),
    ("这 是 一 个 测 试", "this is a test"),
    ("我 在 学 深 度 学 习", "i am learning deep learning"),
    ("我 喜 欢 PyTorch", "i like pytorch"),
    ("我 是 学 生", "i am a student"),
    ("他 是 老 师", "he is a teacher"),
    ("这 是 一 本 书", "this is a book"),
    ("我 想 喝 水", "i want to drink water"),
    ("她 很 漂 亮", "she is beautiful"),
    ("我 们 是 朋 友", "we are friends"),
    ("今 天 是 星 期 一", "today is monday"),
    ("明 天 见", "see you tomorrow"),
    ("谢 谢 你", "thank you"),
    ("不 客 气", "you are welcome"),
    ("我 会 说 英 语", "i can speak english"),
    ("这 很 有 趣", "this is interesting"),
]

# 2. 构建词表（字符级）
def build_vocab(sentences):
    """构建字符级词表

    Args:
        sentences: 句子列表

    Returns:
        stoi: 字符到索引的字典
        itos: 索引到字符的字典
    """
    chars = set()
    for s in sentences:
        for c in s:
            if c != " ":
                chars.add(c)
    chars = sorted(list(chars))

    # 使用Config中的特殊token索引
    stoi = {c: i + 4 for i, c in enumerate(chars)}
    stoi["<pad>"] = Config.PAD_IDX
    stoi["<sos>"] = Config.SOS_IDX
    stoi["<eos>"] = Config.EOS_IDX
    stoi["<unk>"] = Config.UNK_IDX

    itos = {i: c for c, i in stoi.items()}
    return stoi, itos



# 4. 获取数据
def get_data():
    """获取数据集和tokenizer

    Returns:
        raw_data: 原始平行语料
        zh_tokenizer: 中文tokenizer
        en_tokenizer: 英文tokenizer
    """
    zh = [x[0] for x in raw_data]
    en = [x[1] for x in raw_data]

    zh_stoi, zh_itos = build_vocab(zh)
    en_stoi, en_itos = build_vocab(en)

    zh_tokenizer = Tokenizer(zh_stoi, zh_itos)
    en_tokenizer = Tokenizer(en_stoi, en_itos)

    return raw_data, zh_tokenizer, en_tokenizer