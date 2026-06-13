import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 513):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)           # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)                          # (max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)


class SmellTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model

        # index 0 = padding; indices 1..vocab_size = real tokens
        self.embedding = nn.Embedding(vocab_size + 1, d_model, padding_idx=0)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_encoding = PositionalEncoding(d_model, dropout, max_len=max_seq_len + 1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.embedding.weight.data[0].zero_()  # keep padding row zero

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len) — long tensor, 0 = padding
        batch_size = x.size(0)

        # True where padding — CLS position is never masked
        pad_mask = x == 0                                           # (batch, seq_len)
        cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device)
        src_key_padding_mask = torch.cat([cls_mask, pad_mask], dim=1)  # (batch, seq_len+1)

        x = self.embedding(x)                                       # (batch, seq_len, d_model)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)      # (batch, 1, d_model)
        x = torch.cat([cls_tokens, x], dim=1)                      # (batch, seq_len+1, d_model)
        x = self.pos_encoding(x)
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        cls_output = x[:, 0, :]                                     # (batch, d_model)
        return self.classifier(cls_output)                          # (batch, 1)
