"""Bidirectional MiniBERT masked language model with accurate attention extraction."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Literal, overload

import torch
import torch.nn as nn
from torch import Tensor

from attention_lab.layers import MultiHeadAttention
from attention_lab.tokenizers import MASK_TOKEN, Vocabulary, WordTokenizer


class BidirectionalEncoderBlock(nn.Module):
    """Pre-LN bidirectional Transformer encoder block that exposes attention weights."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: Tensor,
        *,
        key_padding_mask: Tensor | None = None,
        average_attn_weights: bool = True,
    ) -> tuple[Tensor, Tensor]:
        attn_out, attn_weights = self.self_attn(
            self.norm1(x),
            key_padding_mask=key_padding_mask,
            average_attn_weights=average_attn_weights,
        )
        x = x + self.dropout1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class MiniBERT(nn.Module):
    """Bidirectional Transformer encoder for masked language modeling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        *,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.pad_id = pad_id

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList(
            [BidirectionalEncoderBlock(d_model, nhead, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size)

    def _embed(self, x: Tensor) -> Tensor:
        batch_size, seq_len = x.shape
        if seq_len > self.max_len:
            raise ValueError(f"Input sequence length {seq_len} exceeds max_len={self.max_len}")
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        embedded: Tensor = self.embedding(x) + self.pos_embedding(positions)
        return embedded

    @overload
    def forward(
        self,
        x: Tensor,
        *,
        key_padding_mask: Tensor | None = None,
        return_attentions: Literal[False] = False,
        average_attn_weights: bool = True,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        x: Tensor,
        *,
        key_padding_mask: Tensor | None = None,
        return_attentions: Literal[True],
        average_attn_weights: bool = True,
    ) -> tuple[Tensor, list[Tensor]]: ...

    def forward(
        self,
        x: Tensor,
        *,
        key_padding_mask: Tensor | None = None,
        return_attentions: bool = False,
        average_attn_weights: bool = True,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Run bidirectional encoding.

        Returns ``logits [B, T, V]`` by default, or ``(logits, list_of_layer_attentions)``
        when ``return_attentions=True``.
        """
        hidden = self._embed(x)
        attentions: list[Tensor] = []
        for layer in self.layers:
            hidden, weights = layer(
                hidden,
                key_padding_mask=key_padding_mask,
                average_attn_weights=average_attn_weights,
            )
            if return_attentions:
                attentions.append(weights)
        logits: Tensor = self.fc(self.final_norm(hidden))
        if return_attentions:
            return logits, attentions
        return logits

    @torch.no_grad()
    def extract_attention(
        self,
        input_ids: Tensor,
        *,
        layer_idx: int = 0,
        average_attn_weights: bool = True,
    ) -> Tensor:
        """Extract attention weights for ``layer_idx`` using full token + position embeddings."""
        if not (-len(self.layers) <= layer_idx < len(self.layers)):
            raise IndexError(
                f"layer_idx={layer_idx} out of range for {len(self.layers)} encoder layers"
            )
        was_training = self.training
        self.eval()
        try:
            _, attentions = self.forward(
                input_ids,
                return_attentions=True,
                average_attn_weights=average_attn_weights,
            )
            return attentions[layer_idx]
        finally:
            if was_training:
                self.train()


def train_mini_bert(
    sentences: Sequence[str],
    *,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    epochs: int = 120,
    lr: float = 3e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[MiniBERT, WordTokenizer, Vocabulary, list[float]]:
    """Train ``MiniBERT`` with single-token masked language modeling on ``sentences``."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    target_device = torch.device(device)

    tokenizer = WordTokenizer(keep_brackets=True)
    vocab = Vocabulary.from_texts(sentences, tokenizer)
    encoded_sentences = [vocab.encode(tokenizer(s)) for s in sentences if tokenizer(s)]
    if not encoded_sentences:
        raise ValueError("sentences must contain at least one non-empty tokenized sentence")

    model = MiniBERT(
        vocab_size=len(vocab),
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        pad_id=vocab.pad_id,
    ).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        order = list(range(len(encoded_sentences)))
        rng.shuffle(order)
        for idx in order:
            ids = list(encoded_sentences[idx])
            mask_pos = rng.randrange(len(ids))
            target_id = ids[mask_pos]
            ids[mask_pos] = vocab.mask_id

            input_tensor = torch.tensor([ids], dtype=torch.long, device=target_device)
            target_tensor = torch.tensor([target_id], dtype=torch.long, device=target_device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_tensor)
            loss = criterion(logits[:, mask_pos, :], target_tensor)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        losses.append(epoch_loss / len(encoded_sentences))

    model.eval()
    return model, tokenizer, vocab, losses


@torch.no_grad()
def predict_mask(
    model: MiniBERT,
    tokenizer: WordTokenizer,
    vocab: Vocabulary,
    sentence: str,
    *,
    top_k: int = 1,
) -> tuple[str, list[tuple[str, float]]]:
    """Fill the first ``[MASK]`` (case-insensitive) in ``sentence`` and return top predictions."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        words = tokenizer(sentence)
        try:
            mask_pos = words.index(MASK_TOKEN)
        except ValueError as exc:
            raise ValueError("Input sentence must include '[MASK]' (case-insensitive)") from exc

        input_ids = vocab.encode(words)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        logits = model(input_tensor)

        probs = torch.softmax(logits[0, mask_pos, :], dim=-1)
        k = min(top_k, len(vocab))
        top_probs, top_ids = torch.topk(probs, k=k)
        predictions = [
            (vocab.decode([int(tid.item())])[0], float(prob.item()))
            for tid, prob in zip(top_ids, top_probs, strict=True)
        ]

        filled = list(words)
        filled[mask_pos] = predictions[0][0]
        return " ".join(filled), predictions
    finally:
        if was_training:
            model.train()
