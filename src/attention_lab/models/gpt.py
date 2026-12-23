"""Causal GPT-style decoder unifying char- and word-level autoregressive generation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from attention_lab.layers import (
    SinusoidalPositionalEncoding,
    generate_causal_mask,
    sample_next_token,
)
from attention_lab.tokenizers import CharTokenizer, Vocabulary, WordTokenizer


class GPTDecoder(nn.Module):
    """Self-contained GPT-style causal Transformer decoder with zero global state."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        *,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoding = SinusoidalPositionalEncoding(
            d_model, max_len=block_size, dropout=dropout
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute next-token logits ``[B, T, vocab_size]`` and optional cross-entropy loss."""
        seq_len = idx.size(1)
        if seq_len < 1:
            raise ValueError(f"Input sequence length must be >= 1, got {seq_len}")
        if seq_len > self.block_size:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds block_size={self.block_size}"
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match idx shape {tuple(idx.shape)}"
            )

        x = self.token_embedding(idx) * math.sqrt(self.d_model)
        x = self.position_encoding(x)
        causal_mask = generate_causal_mask(seq_len, device=idx.device, dtype=x.dtype)
        x = self.transformer(x, mask=causal_mask, is_causal=True)
        logits = self.head(self.ln_f(x))

        loss: Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressively append ``max_new_tokens`` to ``idx`` of shape ``[B, T]``."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        was_training = self.training
        self.eval()
        out = idx
        try:
            for _ in range(max_new_tokens):
                idx_cond = out[:, -self.block_size :]
                logits, _ = self.forward(idx_cond)
                next_token = sample_next_token(
                    logits[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
                out = torch.cat((out, next_token), dim=1)
            return out
        finally:
            if was_training:
                self.train()


def train_gpt(
    text: str,
    *,
    mode: str = "char",
    block_size: int = 32,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    steps: int = 80,
    batch_size: int = 16,
    lr: float = 3e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[GPTDecoder, CharTokenizer | WordTokenizer, Vocabulary, list[float]]:
    """Train a ``GPTDecoder`` on ``text`` in ``'char'`` or ``'word'`` mode."""
    if mode not in {"char", "word"}:
        raise ValueError(f"mode must be 'char' or 'word', got {mode!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    torch.manual_seed(seed)
    target_device = torch.device(device)
    tokenizer: CharTokenizer | WordTokenizer = (
        CharTokenizer() if mode == "char" else WordTokenizer(keep_punctuation=True)
    )
    vocab = Vocabulary.from_texts([text], tokenizer)
    ids = vocab.encode(tokenizer(text))
    if len(ids) <= block_size:
        raise ValueError(
            f"Encoded corpus length ({len(ids)}) must exceed block_size ({block_size})"
        )

    data = torch.tensor(ids, dtype=torch.long, device=target_device)
    model = GPTDecoder(
        vocab_size=len(vocab),
        block_size=block_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
    ).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    losses: list[float] = []
    model.train()
    max_start = len(data) - block_size
    offsets = torch.arange(block_size, device=target_device)
    for _ in range(steps):
        starts = torch.randint(0, max_start, (batch_size,), device=target_device)
        idx = starts.unsqueeze(1) + offsets  # [batch_size, block_size]
        xb = data[idx]
        yb = data[idx + 1]

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    return model, tokenizer, vocab, losses
