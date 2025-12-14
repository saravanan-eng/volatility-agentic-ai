import torch
import torch.nn as nn

class AttentionFusion(nn.Module):
    """
    Attention layer to fuse agent embeddings
    """
    def __init__(self, embed_dim, num_heads=2):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, embeddings):
        """
        embeddings: (batch_size, num_agents, embed_dim)
        """
        attn_output, attn_weights = self.attention(
            embeddings, embeddings, embeddings
        )
        fused = attn_output.mean(dim=1)
        return fused, attn_weights
