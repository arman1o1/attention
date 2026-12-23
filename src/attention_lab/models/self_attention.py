"""Next-token SpaceTransformer built on from-scratch MultiHeadAttention."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from attention_lab.layers import MultiHeadAttention, generate_causal_mask, sample_next_token
from attention_lab.tokenizers import Vocabulary, WordTokenizer


class SpaceTransformer(nn.Module):
    """Single-block Transformer next-token predictor with explicit attention weights."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        *,
        embed_dim: int = 32,
        num_heads: int = 4,
        dropout: float = 0.0,
        causal: bool = True,
    ) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")

        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.causal = causal

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(seq_len, embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass returning ``(next_token_logits [B, V], attn_weights [B, T, T])``."""
        batch_size, seq_len = x.shape
        if seq_len < 1:
            raise ValueError(f"Input sequence length must be >= 1, got {seq_len}")
        if seq_len > self.seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds model seq_len={self.seq_len}"
            )

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        hidden = self.token_embedding(x) + self.pos_embedding(positions)

        attn_mask = generate_causal_mask(seq_len, device=x.device) if self.causal else None
        attn_out, attn_weights = self.attn(hidden, attn_mask=attn_mask)
        hidden = self.norm1(hidden + attn_out)
        hidden = self.norm2(hidden + self.ffn(hidden))

        logits = self.fc(hidden[:, -1, :])
        return logits, attn_weights


def build_sliding_windows(
    sentences: Sequence[str],
    tokenizer: WordTokenizer,
    vocab: Vocabulary,
    seq_len: int,
) -> tuple[Tensor, Tensor]:
    """Create ``(inputs [N, seq_len], targets [N])`` sliding-window pairs."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    inputs: list[list[int]] = []
    targets: list[int] = []
    for sentence in sentences:
        ids = vocab.encode(tokenizer(sentence))
        for i in range(len(ids) - seq_len):
            inputs.append(ids[i : i + seq_len])
            targets.append(ids[i + seq_len])
    if not inputs:
        raise ValueError(f"No sliding windows could be created for seq_len={seq_len}")
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def train_space_transformer(
    sentences: Sequence[str],
    *,
    seq_len: int = 4,
    embed_dim: int = 32,
    num_heads: int = 4,
    epochs: int = 60,
    lr: float = 5e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[SpaceTransformer, WordTokenizer, Vocabulary, list[float]]:
    """Train a ``SpaceTransformer`` on ``sentences`` and return ``(model, tok, vocab, losses)``."""
    torch.manual_seed(seed)
    target_device = torch.device(device)
    tokenizer = WordTokenizer()
    vocab = Vocabulary.from_texts(sentences, tokenizer)
    x_data, y_data = build_sliding_windows(sentences, tokenizer, vocab, seq_len=seq_len)
    x_data = x_data.to(target_device)
    y_data = y_data.to(target_device)

    model = SpaceTransformer(
        vocab_size=len(vocab),
        seq_len=seq_len,
        embed_dim=embed_dim,
        num_heads=num_heads,
    ).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x_data)
        loss = criterion(logits, y_data)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    return model, tokenizer, vocab, losses


@torch.no_grad()
def generate_space_log(
    model: SpaceTransformer,
    tokenizer: WordTokenizer,
    vocab: Vocabulary,
    prompt: str,
    *,
    length: int = 8,
    temperature: float = 0.8,
    top_k: int | None = None,
    seed: int | None = None,
) -> str:
    """Autoregressively extend ``prompt`` using a trained ``SpaceTransformer``."""
    if length < 0:
        raise ValueError(f"length must be >= 0, got {length}")
    tokens = tokenizer(prompt)
    if not tokens:
        raise ValueError("prompt must contain at least one token")
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        current_ids = vocab.encode(tokens)
        output_tokens = list(tokens)

        generator: torch.Generator | None = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        for _ in range(length):
            window = torch.tensor([current_ids[-model.seq_len :]], dtype=torch.long, device=device)
            logits, _ = model(window)
            next_id = int(
                sample_next_token(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                ).item()
            )
            current_ids.append(next_id)
            output_tokens.append(vocab.decode([next_id])[0])

        return " ".join(output_tokens)
    finally:
        if was_training:
            model.train()
