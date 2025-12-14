import torch
from models.volatility_model import VolatilityPredictionModel

def test_model():
    model = VolatilityPredictionModel()

    batch_size = 4

    micro_x = torch.randn(batch_size, 3)
    gold_x = torch.randn(batch_size, 1)
    sentiment_x = torch.randn(batch_size, 1)

    output, attn = model(micro_x, gold_x, sentiment_x)

    print("Predicted volatility shape:", output.shape)
    print("Attention weights shape:", attn.shape)

if __name__ == "__main__":
    test_model()
