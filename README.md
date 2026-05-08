# mini-translation

基于 PyTorch + GRU + Attention 的中英翻译学习 demo。

## 技术栈

| 组件 | 用途 |
|------|------|
| Python 3.9+ | 编程语言 |
| PyTorch | 深度学习框架（GRU、注意力机制、自动求导） |
| Streamlit | Web 交互界面 |
| Matplotlib + Seaborn | 注意力热力图可视化 |
| NumPy | 数据处理 |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练模型（20 条 toy 语料，约 1-2 分钟）
python train.py

# 3. 启动 Web Demo
streamlit run app.py
```

## 项目结构

```
mini-translation/
├── configs/              # 配置（超参数、模型结构参数）
│   ├── default.py
│   └── model_config.py
├── data/                 # 数据（平行语料、词表、编解码器）
│   ├── dataset.py
│   └── tokenizer.py
├── models/               # 模型（Encoder / Decoder / Seq2Seq）
│   ├── encoder.py
│   ├── decoder.py
│   └── seq2seq.py
├── utils/                # 工具（beam search、可视化）
│   ├── beam_search.py
│   └── visualization.py
├── app.py                # Streamlit Web 界面
├── train.py              # 训练入口
└── requirements.txt
```

## 模型架构

```
输入中文 → Encoder(GRU) → 隐状态 → Decoder(GRU + Attention) → 输出英文
                                    ↑
                         Dot-product Cross-Attention
```

- 编码器：单层 GRU，将输入序列编码为隐状态序列
- 解码器：单层 GRU + dot-product 注意力，逐 token 生成译文
- 解码策略：Beam Search（默认 beam size=3，带长度归一化）

## 训练特性

- Teacher forcing 训练（比率 0.5）
- 梯度裁剪（阈值 1.0）
- 自动训练/验证集划分（默认 15% 作为验证）
- 保存最优模型（基于验证 loss）
- 随机种子固定（seed=42），结果可复现
