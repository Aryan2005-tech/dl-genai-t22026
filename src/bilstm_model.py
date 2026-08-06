"""BiLSTM with Cross-Attention model for MCQ answering."""

import torch
import torch.nn as nn


class BiLSTMCrossAttentionMCQ(nn.Module):

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256,
                 num_layers=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.prompt_encoder = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            bidirectional=True, batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.option_encoder = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            bidirectional=True, batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2, num_heads=4,
            dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def _encode_and_attend(self, prompt_ids, option_ids):
        prompt_out, _ = self.prompt_encoder(self.embedding(prompt_ids))
        option_out, _ = self.option_encoder(self.embedding(option_ids))
        attn_out, _ = self.cross_attention(prompt_out, option_out, option_out)
        attn_out = self.layer_norm(attn_out + prompt_out)
        combined = torch.cat([attn_out.mean(dim=1), option_out.mean(dim=1)], dim=-1)
        return self.classifier(combined)

    def forward(self, prompt_ids, options_ids):
        """Returns logits of shape (batch, 5)."""
        scores = [self._encode_and_attend(prompt_ids, options_ids[:, i, :]) for i in range(5)]
        return torch.cat(scores, dim=-1)
