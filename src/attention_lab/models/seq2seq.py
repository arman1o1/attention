"""Encoder-Decoder Transformer for sequence-to-sequence translation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from attention_lab.layers import SinusoidalPositionalEncoding
from attention_lab.tokenizers import Vocabulary, WordTokenizer, normalize_ascii


class Seq2SeqTransformer(nn.Module):
    """Standard Encoder-Decoder Transformer with embedding scaling and padding/causal masks."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        *,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 512,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if src_vocab_size < 1 or tgt_vocab_size < 1:
            raise ValueError("src_vocab_size and tgt_vocab_size must be >= 1")

        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding_src = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.embedding_tgt = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            custom_encoder=nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers, enable_nested_tensor=False
            ),
            custom_decoder=nn.TransformerDecoder(decoder_layer, num_layers=num_layers),
        )
        self.out_fc = nn.Linear(d_model, tgt_vocab_size)

    def create_src_mask(self, src: Tensor) -> Tensor:
        """Boolean padding mask (``True`` where ``src == pad_id``)."""
        return src == self.pad_id

    def create_tgt_mask(self, tgt: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(causal_mask [T, T], pad_mask [B, T])`` with matching bool dtypes."""
        tgt_pad_mask = tgt == self.pad_id
        seq_len = tgt.size(1)
        tgt_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=tgt.device), diagonal=1
        )
        return tgt_mask, tgt_pad_mask

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor]:
        src_key_padding_mask = self.create_src_mask(src)
        src_emb = self.pos_encoder(self.embedding_src(src) * math.sqrt(self.d_model))
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        return memory, src_key_padding_mask

    def decode(
        self,
        tgt: Tensor,
        memory: Tensor,
        *,
        memory_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        tgt_mask, tgt_key_padding_mask = self.create_tgt_mask(tgt)
        tgt_emb = self.pos_encoder(self.embedding_tgt(tgt) * math.sqrt(self.d_model))
        out = self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        logits: Tensor = self.out_fc(out)
        return logits

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        src_key_padding_mask = self.create_src_mask(src)
        tgt_mask, tgt_key_padding_mask = self.create_tgt_mask(tgt)
        src_emb = self.pos_encoder(self.embedding_src(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoder(self.embedding_tgt(tgt) * math.sqrt(self.d_model))
        outs = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            src_key_padding_mask=src_key_padding_mask,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        logits: Tensor = self.out_fc(outs)
        return logits


def train_seq2seq(
    pairs: Sequence[tuple[str, str]],
    *,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    epochs: int = 80,
    lr: float = 3e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[Seq2SeqTransformer, WordTokenizer, Vocabulary, Vocabulary, list[float]]:
    """Train ``Seq2SeqTransformer`` on ``(source, target)`` sentence pairs."""
    if not pairs:
        raise ValueError("pairs must be non-empty")

    torch.manual_seed(seed)
    target_device = torch.device(device)
    tokenizer = WordTokenizer(keep_punctuation=True)

    norm_pairs = [(normalize_ascii(src), normalize_ascii(tgt)) for src, tgt in pairs]
    src_vocab = Vocabulary.from_texts((s for s, _ in norm_pairs), tokenizer)
    tgt_vocab = Vocabulary.from_texts((t for _, t in norm_pairs), tokenizer)
    if src_vocab.pad_id != tgt_vocab.pad_id:
        raise ValueError(
            f"Source and target vocab pad_id must match, got {src_vocab.pad_id} and {tgt_vocab.pad_id}"
        )

    src_tensors = [
        torch.tensor(src_vocab.encode(tokenizer(s), add_sos=True, add_eos=True), dtype=torch.long)
        for s, _ in norm_pairs
    ]
    tgt_tensors = [
        torch.tensor(tgt_vocab.encode(tokenizer(t), add_sos=True, add_eos=True), dtype=torch.long)
        for _, t in norm_pairs
    ]
    src_batch = pad_sequence(src_tensors, batch_first=True, padding_value=src_vocab.pad_id).to(
        target_device
    )
    tgt_batch = pad_sequence(tgt_tensors, batch_first=True, padding_value=tgt_vocab.pad_id).to(
        target_device
    )

    model = Seq2SeqTransformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        pad_id=src_vocab.pad_id,
    ).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id)

    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        tgt_in = tgt_batch[:, :-1]
        tgt_out = tgt_batch[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        logits = model(src_batch, tgt_in)
        loss = criterion(logits.reshape(-1, len(tgt_vocab)), tgt_out.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    return model, tokenizer, src_vocab, tgt_vocab, losses


@torch.no_grad()
def translate(
    model: Seq2SeqTransformer,
    tokenizer: WordTokenizer,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    sentence: str,
    *,
    max_len: int = 32,
) -> str:
    """Greedily translate ``sentence`` under ``torch.no_grad()``."""
    if max_len < 0:
        raise ValueError(f"max_len must be >= 0, got {max_len}")
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        cleaned = normalize_ascii(sentence)
        src_ids = src_vocab.encode(tokenizer(cleaned), add_sos=True, add_eos=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

        memory, src_pad_mask = model.encode(src_tensor)
        tgt_ids: list[int] = [tgt_vocab.sos_id]

        for _ in range(max_len):
            tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long, device=device)
            logits = model.decode(tgt_tensor, memory, memory_key_padding_mask=src_pad_mask)
            next_token = int(torch.argmax(logits[0, -1, :]).item())
            if next_token == tgt_vocab.eos_id:
                break
            tgt_ids.append(next_token)

        words = tgt_vocab.decode(tgt_ids[1:], skip_special=True)
        return " ".join(words)
    finally:
        if was_training:
            model.train()
