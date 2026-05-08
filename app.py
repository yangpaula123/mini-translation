import streamlit as st
import torch

from data.dataset import get_data
from models.encoder import Encoder
from models.decoder import Decoder
from models import Seq2Seq
from utils.beam_search import translate_beam
from utils.visualization import plot_attention
from configs import Config

# 页面设置
st.set_page_config(page_title="Mini Translator", layout="centered")
st.title("🌏 中英翻译 Demo（Self-Attention）")


# 加载数据 & tokenizer
@st.cache_resource
def load_model():
    try:
        data, zh_tokenizer, en_tokenizer = get_data()

        encoder = Encoder(len(zh_tokenizer.stoi), Config.EMBED_DIM, Config.HIDDEN_DIM)
        decoder = Decoder(len(en_tokenizer.stoi), Config.EMBED_DIM, Config.HIDDEN_DIM)

        model = Seq2Seq(encoder, decoder, Config.DEVICE).to(Config.DEVICE)
        model.load_state_dict(torch.load(Config.get_model_path(), map_location=Config.DEVICE))
        model.eval()

        return model, zh_tokenizer, en_tokenizer
    except FileNotFoundError:
        st.error("模型文件未找到，请先运行 train.py 训练模型！")
        return None, None, None


model, zh_tokenizer, en_tokenizer = load_model()

# 如果模型加载失败，停止执行
if model is None:
    st.stop()


# 输入区域
input_text = st.text_input("请输入中文（用空格分开字）：", "我 爱 你")

if st.button("翻译"):
    if not input_text.strip():
        st.warning("请输入中文文本！")
    else:
        with st.spinner("正在翻译..."):
            translation, attentions = translate_beam(
                input_text,
                model,
                zh_tokenizer,
                en_tokenizer,
                Config.DEVICE,
                beam_size=Config.BEAM_SIZE
            )

        st.subheader("翻译结果：")
        st.success(translation)

        # Attention 可视化
        if len(attentions) > 0:
            st.subheader("Attention Heatmap")

            attn_matrix = torch.cat(attentions, dim=1)  # (1, T_out, T_in)
            attn_matrix = attn_matrix.squeeze(0).cpu().detach().numpy()

            src_tokens = list(input_text.replace(" ", ""))
            tgt_tokens = list(translation)

            fig = plot_attention(attn_matrix, src_tokens, tgt_tokens)
            st.pyplot(fig)