import torch
import torch.nn as nn


class MultimodalCrossAttentionVQA(nn.Module):
    """
    Mo hinh hoc sau da phuong thuc ket hop Text Embedding va Cross-Attention
    de lien ket bieu dien cau hoi voi cac token dac trung ngu canh/anh.
    """

    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.q_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.vis_token_proj = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, q_ids: torch.Tensor, vis_meta: torch.Tensor):
        q_emb = self.embedding(q_ids).mean(dim=1, keepdim=True)
        q_vec = self.q_proj(q_emb)
        v_tokens = self.vis_token_proj(vis_meta.unsqueeze(-1))
        attn_out, attn_weights = self.cross_attn(q_vec, v_tokens, v_tokens)
        fused = torch.cat([q_vec.squeeze(1), attn_out.squeeze(1)], dim=-1)
        logits = self.classifier(fused)
        return logits, attn_weights.squeeze(1)
