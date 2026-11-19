"""Sequence models over chronologically ordered windows of related flows (PBL item 9).

Input: x (B, T, F) - T consecutive flows of the same host-pair group (see
:mod:`nexus_ids.sequences.builder`), mask (B, T) with True for real (non-padded) steps.

Each model has two heads:
    * a per-step head  -> (B, T, C): labels every flow of the window ("1D semantic segmentation")
    * a window head    -> (B, C): attention-pooled summary used for window classification
The attention weights alpha (B, T) are returned for visualisation:  alpha = softmax_t(v^T tanh(W h_t)).

LSTM cell (per step t), with sigma = logistic and (.) the Hadamard product:
    i_t = sigma(W_i x_t + U_i h_{t-1} + b_i)        input gate
    f_t = sigma(W_f x_t + U_f h_{t-1} + b_f)        forget gate
    o_t = sigma(W_o x_t + U_o h_{t-1} + b_o)        output gate
    g_t = tanh (W_g x_t + U_g h_{t-1} + b_g)        candidate cell state
    c_t = f_t (.) c_{t-1} + i_t (.) g_t              cell state (additive path -> stable gradients)
    h_t = o_t (.) tanh(c_t)                          hidden state
"""

from __future__ import annotations

import math

import torch
from torch import nn


class _AttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.v = nn.Linear(d, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        score = self.v(torch.tanh(self.proj(h))).squeeze(-1)
        score = score.masked_fill(~mask, -1e4)
        alpha = torch.softmax(score, dim=1)
        return (alpha.unsqueeze(-1) * h).sum(1), alpha


class RecurrentTagger(nn.Module):
    """Deep (stacked) RNN / LSTM / GRU with per-step and window heads."""

    def __init__(self, n_features: int, n_classes: int, hidden: int = 128, layers: int = 2, cell: str = "lstm",
                 bidirectional: bool = False, dropout: float = 0.2):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.inp = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU())
        self.rnn = rnn_cls(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if layers > 1 else 0.0)
        d = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.step_head = nn.Linear(d, n_classes)
        self.pool = _AttnPool(d)
        self.win_head = nn.Linear(d, n_classes)
        self.config = dict(n_features=n_features, n_classes=n_classes, hidden=hidden, layers=layers, cell=cell,
                           bidirectional=bidirectional, dropout=dropout)

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.inp(x), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.drop(h)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(x, mask)
        pooled, alpha = self.pool(h, mask)
        return {"step_logits": self.step_head(h), "window_logits": self.win_head(pooled), "attention": alpha,
                "embedding": pooled}


class _PositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.shape[1]]


class TransformerTagger(nn.Module):
    """Transformer encoder (Vaswani et al. 2017): self-attention relates every flow in the window.

    A causal mask is used so the model, like the unidirectional LSTM, only looks at past flows
    (deployable online). Attention(Q,K,V) = softmax(QK^T / sqrt(d_k) + M) V.
    """

    def __init__(self, n_features: int, n_classes: int, d_model: int = 128, heads: int = 4, layers: int = 2,
                 dropout: float = 0.1, causal: bool = True):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = _PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.causal = causal
        self.step_head = nn.Linear(d_model, n_classes)
        self.pool = _AttnPool(d_model)
        self.win_head = nn.Linear(d_model, n_classes)
        self.config = dict(n_features=n_features, n_classes=n_classes, d_model=d_model, heads=heads, layers=layers,
                           dropout=dropout, causal=causal)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        t = x.shape[1]
        attn_mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1) if self.causal else None
        h = self.enc(self.pos(self.inp(x)), mask=attn_mask, src_key_padding_mask=~mask)
        pooled, alpha = self.pool(h, mask)
        return {"step_logits": self.step_head(h), "window_logits": self.win_head(pooled), "attention": alpha,
                "embedding": pooled}


class LSTMAutoencoder(nn.Module):
    """LSTM-AE (cf. Hnamte et al., IEEE Access 2023): encode a benign window, reconstruct it.

    Trained on benign windows only; the per-window reconstruction error is an anomaly score for
    'anomalous window' detection, independent of the attack labels.
    """

    def __init__(self, n_features: int, hidden: int = 64, latent: int = 16):
        super().__init__()
        self.enc = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_z = nn.Linear(hidden, latent)
        self.from_z = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)
        self.config = dict(n_features=n_features, hidden=hidden, latent=latent)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pack so the encoder's final state is taken at the last REAL step, not after the padding
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.enc(packed)
        z = self.to_z(h[-1])
        rep = self.from_z(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(rep)
        return self.out(y), z

    @staticmethod
    def window_error(x: torch.Tensor, recon: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        se = ((x - recon) ** 2).mean(-1) * mask
        return se.sum(1) / mask.sum(1).clamp(min=1)


SEQUENCE_MODELS = {"lstm": RecurrentTagger, "transformer": TransformerTagger}
