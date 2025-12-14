import torch
import torch.nn as nn

class Encoder(nn.Module):
    """
    Generic encoder for agent-specific features
    """
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return self.network(x)
