import matplotlib.pyplot as plt
import seaborn as sns


def plot_attention(attn_matrix, src_tokens, tgt_tokens):
    """绘制注意力热力图

    Args:
        attn_matrix: 注意力权重矩阵，形状为 (tgt_len, src_len)
        src_tokens: 源序列 token 列表
        tgt_tokens: 目标序列 token 列表

    Returns:
        matplotlib.figure.Figure: 可直接用于 st.pyplot(fig) 的 figure 对象
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        attn_matrix,
        xticklabels=src_tokens,
        yticklabels=tgt_tokens,
        cmap="viridis",
        ax=ax,
    )

    ax.set_xlabel("Source")
    ax.set_ylabel("Target")
    ax.set_title("Attention Alignment")

    plt.tight_layout()
    return fig
