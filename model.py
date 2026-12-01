
import torch
from torch import nn

class NomiModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, layers=2, dropout=0.15):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, num_layers=layers,
            batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens, hidden=None):
        x = self.embedding(tokens)
        x, hidden = self.gru(x, hidden)
        return self.output(self.norm(x)), hidden
