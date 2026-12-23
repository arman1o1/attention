"""Core attention layers, positional encodings, masking, and sampling utilities."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def generate_causal_mask(
    seq_len: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return an upper-triangular causal attention mask of shape ``[seq_len, seq_len]``.

    Positions ``(i, j)`` with ``j > i`` are filled with ``-inf`` so attention
    weights strictly forbid attending to future tokens; allowed positions are ``0.0``.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if not dtype.is_floating_point:
        raise ValueError(f"dtype must be floating-point, got {dtype}")
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding from *Attention Is All You Need*."""

    pe: Tensor

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}")

        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            cos_div = div_term[: d_model // 2]
            pe[:, 1::2] = torch.cos(position * cos_div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Input sequence length {seq_len} exceeds max_len={self.max_len}")
        out: Tensor = self.dropout(x + self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device))
        return out


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention with optional additive/boolean masking."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute scaled dot-product attention.

        Args:
            query: ``[..., T_q, d_k]``
            key: ``[..., T_k, d_k]``
            value: ``[..., T_k, d_v]``
            attn_mask: Optional mask broadcastable to ``[..., T_q, T_k]``.
                Boolean masks treat ``True`` as masked-out positions; float masks
                are added directly to attention logits (e.g. ``-inf`` for masked).

        Returns:
            ``(context, attn_weights)`` with shapes ``[..., T_q, d_v]`` and
            ``[..., T_q, T_k]``.
        """
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask.to(device=scores.device), float("-inf"))
            else:
                scores = scores + attn_mask.to(dtype=scores.dtype, device=scores.device)

        attn_weights = F.softmax(scores, dim=-1)
        # Guard against all-masked rows producing NaNs.
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        dropped_weights = self.dropout(attn_weights)
        context = torch.matmul(dropped_weights, value)
        return context, attn_weights


class MultiHeadAttention(nn.Module):
    """From-scratch Multi-Head Attention with explicit Q, K, V, and output projections."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if num_heads < 1 or d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: Tensor) -> Tensor:
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        *,
        attn_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        average_attn_weights: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Run multi-head attention over ``[B, T, d_model]`` tensors.

        Args:
            attn_mask: Optional mask of shape ``[T_q, T_k]``, ``[B, T_q, T_k]``,
                or ``[B, num_heads, T_q, T_k]`` (``True`` = masked-out for bool;
                additive for float).
            key_padding_mask: Optional boolean mask of shape ``[B, T_k]`` where
                ``True`` marks padding positions to ignore.

        Returns:
            ``(output, attn_weights)`` where ``output`` has shape ``[B, T_q, d_model]``
            and ``attn_weights`` has shape ``[B, T_q, T_k]`` (when averaged) or
            ``[B, num_heads, T_q, T_k]``.
        """
        k_in = query if key is None else key
        v_in = k_in if value is None else value

        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(k_in))
        v = self._split_heads(self.w_v(v_in))

        combined_mask: Tensor | None = None
        if attn_mask is not None:
            mask_on_device = attn_mask.to(device=q.device)
            if mask_on_device.dim() == 2:
                combined_mask = mask_on_device.unsqueeze(0).unsqueeze(0)
            elif mask_on_device.dim() == 3:
                combined_mask = mask_on_device.unsqueeze(1)
            else:
                combined_mask = mask_on_device

        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool:
                raise ValueError(
                    f"key_padding_mask must have dtype torch.bool, got {key_padding_mask.dtype}"
                )
            pad_mask = (
                key_padding_mask.to(device=q.device).unsqueeze(1).unsqueeze(2)
            )  # [B, 1, 1, T_k]
            if combined_mask is None:
                combined_mask = pad_mask
            elif combined_mask.dtype == torch.bool:
                combined_mask = combined_mask | pad_mask
            else:
                combined_mask = combined_mask.masked_fill(pad_mask, float("-inf"))

        context, weights = self.attention(q, k, v, attn_mask=combined_mask)
        output = self.w_o(self._merge_heads(context))
        if average_attn_weights:
            weights = weights.mean(dim=1)
        return output, weights


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample a next token index from ``[B, vocab_size]`` or ``[vocab_size]`` logits.

    Supports deterministic greedy decoding when ``temperature == 0.0`` and
    optional ``top_k`` truncation.
    """
    if logits.ndim < 1:
        raise ValueError(f"logits must have at least 1 dimension, got shape {tuple(logits.shape)}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 when set, got {top_k}")

    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # Shift in fp32 before scaling so tiny temperatures underflow to -inf instead of overflowing to NaN.
    logits_f32 = logits.float()
    scaled = (logits_f32 - logits_f32.amax(dim=-1, keepdim=True)) / temperature
    if top_k is not None and top_k < scaled.size(-1):
        top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = top_vals[..., -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
