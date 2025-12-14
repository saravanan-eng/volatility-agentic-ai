import torch
import torch.nn as nn
from models.encoders import Encoder
from models.attention_fusion import AttentionFusion

class VolatilityPredictionModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Agent encoders
        self.micro_encoder = Encoder(input_dim=3)
        self.gold_encoder = Encoder(input_dim=1)
        self.sentiment_encoder = Encoder(input_dim=1)

        # Attention fusion
        self.fusion = AttentionFusion(embed_dim=32)

        # Prediction head
        self.regressor = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, micro_x, gold_x, sentiment_x):
        # Encode each agent
        micro_embed = self.micro_encoder(micro_x)
        gold_embed = self.gold_encoder(gold_x)
        sent_embed = self.sentiment_encoder(sentiment_x)

        # Stack embeddings for attention
        embeddings = torch.stack(
            [micro_embed, gold_embed, sent_embed],
            dim=1
        )

        fused, attn_weights = self.fusion(embeddings)

        # Predict volatility
        output = self.regressor(fused)

        return output.squeeze(), attn_weights
