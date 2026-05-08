class Tokenizer:
    """字符级Tokenizer，用于文本的编码和解码"""

    def __init__(self, stoi, itos):
        """初始化Tokenizer

        Args:
            stoi: 字符到索引的字典 (string to index)
            itos: 索引到字符的字典 (index to string)
        """
        self.stoi = stoi
        self.itos = itos
        self.vocab_size = len(stoi)

        # 特殊token名称
        self.pad_token = "<pad>"
        self.sos_token = "<sos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

    def encode(self, text, add_sos=False, add_eos=False):
        """将文本编码为token索引序列

        Args:
            text: 输入文本
            add_sos: 是否添加句子开始标记
            add_eos: 是否添加句子结束标记

        Returns:
            token索引列表
        """
        tokens = []
        if add_sos:
            tokens.append(self.stoi[self.sos_token])

        for c in text:
            if c == " ":
                continue
            tokens.append(self.stoi.get(c, self.stoi[self.unk_token]))

        if add_eos:
            tokens.append(self.stoi[self.eos_token])

        return tokens

    def decode(self, tokens):
        """将token索引序列解码为文本

        Args:
            tokens: token索引列表

        Returns:
            解码后的文本
        """
        # 获取特殊token的索引集合
        special_tokens = {self.stoi[self.pad_token], 
                         self.stoi[self.sos_token], 
                         self.stoi[self.eos_token], 
                         self.stoi[self.unk_token]}

        out = []
        for t in tokens:
            # 跳过特殊token
            if t in special_tokens:
                continue
            out.append(self.itos.get(t, ""))
        return "".join(out)
