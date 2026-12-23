"""End-to-end CPU model tests, notebook bug regressions, and CLI smoke tests."""

from __future__ import annotations

import io
import json
import sys

import pytest
import torch

from attention_lab.cli import main as cli_main
from attention_lab.datasets import (
    FACTOID_CORPUS,
    MINI_SHAKESPEARE_CORPUS,
    SCIFI_CORPUS,
    TINY_EN_FR_PAIRS,
)
from attention_lab.models.bert import MiniBERT, predict_mask, train_mini_bert
from attention_lab.models.gpt import GPTDecoder, train_gpt
from attention_lab.models.self_attention import (
    generate_space_log,
    train_space_transformer,
)
from attention_lab.models.seq2seq import Seq2SeqTransformer, train_seq2seq, translate


def test_space_transformer_is_causal_and_learns() -> None:
    model, tok, vocab, losses = train_space_transformer(SCIFI_CORPUS, epochs=40, seed=42)
    assert losses[-1] < losses[0]

    tokens = tok("the alien saw the")
    x = torch.tensor([vocab.encode(tokens)], dtype=torch.long)
    logits, weights = model(x)
    assert logits.shape == (1, len(vocab))
    assert weights.shape == (1, 4, 4)
    # Regression check: causal mask prevents attending to future positions
    future = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.allclose(weights[:, future], torch.zeros_like(weights[:, future]))

    generated = generate_space_log(model, tok, vocab, "the alien", length=4, temperature=0.0)
    assert len(generated.split()) == 6

    model.train()
    _ = generate_space_log(model, tok, vocab, "the", length=2, temperature=0.0)
    assert model.training
    with pytest.raises(ValueError, match="prompt"):
        generate_space_log(model, tok, vocab, "!!!", length=2)
    with pytest.raises(ValueError, match="length"):
        generate_space_log(model, tok, vocab, "the", length=-1)

    with pytest.raises(ValueError, match="exceeds model seq_len"):
        model(torch.zeros(1, model.seq_len + 1, dtype=torch.long))


def test_mini_bert_mlm_and_positional_attention_regression() -> None:
    model, tok, vocab, losses = train_mini_bert(FACTOID_CORPUS, epochs=60, seed=42)
    assert losses[-1] < losses[0]

    # Regression check: lowercase [mask] maps to [MASK] rather than [UNK]
    filled, preds = predict_mask(model, tok, vocab, "paris is the [mask] of france", top_k=3)
    assert "[MASK]" not in filled
    assert len(preds) == 3
    assert sum(p for _, p in preds) <= 1.0001

    # Regression check: extract_attention MUST include positional embeddings
    # Identical repeated token IDs should still have position-dependent attention weights
    # once pos_embedding is non-zero.
    repeated = torch.full((1, 4), vocab.mask_id, dtype=torch.long)
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        model.pos_embedding.weight.copy_(
            torch.randn(model.max_len, model.d_model, generator=gen) * 2.0
        )
    weights = model.extract_attention(repeated, layer_idx=0)
    assert weights.shape == (1, 4, 4)
    assert not torch.allclose(weights[0, 0], weights[0, 3], atol=1e-4)

    with pytest.raises(ValueError, match=r"\[MASK\]"):
        predict_mask(model, tok, vocab, "paris is the capital of france")

    model.train()
    _ = predict_mask(model, tok, vocab, "paris is the [MASK] of france")
    assert model.training

    with pytest.raises(ValueError, match="exceeds max_len"):
        small_bert = MiniBERT(vocab_size=10, max_len=4)
        small_bert(torch.zeros(1, 5, dtype=torch.long))


def test_gpt_decoder_has_no_global_coupling_and_supports_char_and_word() -> None:
    # Standalone instantiation with arbitrary vocab_size and block_size (no globals needed)
    standalone = GPTDecoder(vocab_size=17, block_size=8, d_model=32, nhead=4, num_layers=2)
    x = torch.randint(0, 17, (2, 8))
    y = torch.randint(0, 17, (2, 8))
    logits, loss = standalone(x, y)
    assert logits.shape == (2, 8, 17)
    assert loss is not None and torch.isfinite(loss)

    # Greedy generation works with temperature=0.0 and crops sequences > block_size
    out = standalone.generate(x[:1], max_new_tokens=5, temperature=0.0)
    assert out.shape == (1, 13)
    with pytest.raises(ValueError, match="must match idx shape"):
        standalone(x, torch.randint(0, 17, (1, 16)))

    # Train in both char and word modes offline
    for mode in ("char", "word"):
        model, tok, vocab, losses = train_gpt(
            MINI_SHAKESPEARE_CORPUS,
            mode=mode,
            block_size=12,
            d_model=32,
            nhead=4,
            num_layers=1,
            steps=25,
            batch_size=8,
            seed=7,
        )
        assert losses[-1] < losses[0]
        prompt = "ROMEO" if mode == "char" else "romeo :"
        ids = torch.tensor([vocab.encode(tok(prompt))], dtype=torch.long)
        generated = model.generate(ids, max_new_tokens=6, temperature=0.0)
        assert generated.size(1) == ids.size(1) + 6


def test_seq2seq_trains_and_translates_under_no_grad() -> None:
    model, tok, src_vocab, tgt_vocab, losses = train_seq2seq(
        TINY_EN_FR_PAIRS,
        d_model=32,
        nhead=4,
        num_layers=1,
        epochs=60,
        seed=42,
    )
    assert losses[-1] < losses[0]

    # Regression check: translate() must not enable grad or leave grad_fn on outputs
    assert torch.is_grad_enabled()
    result = translate(model, tok, src_vocab, tgt_vocab, "i am happy.")
    assert isinstance(result, str)
    assert len(result) > 0
    # Verify model parameters have no new grads accumulated from translate()
    model.zero_grad(set_to_none=True)
    _ = translate(model, tok, src_vocab, tgt_vocab, "she is my friend.")
    assert all(p.grad is None for p in model.parameters())

    model.train()
    _ = translate(model, tok, src_vocab, tgt_vocab, "i am happy.")
    assert model.training
    with pytest.raises(ValueError, match="max_len"):
        translate(model, tok, src_vocab, tgt_vocab, "i am happy.", max_len=-1)

    # Sanity check standalone Seq2SeqTransformer forward shape
    standalone = Seq2SeqTransformer(
        src_vocab_size=12, tgt_vocab_size=14, d_model=16, nhead=4, num_layers=1
    )
    out = standalone(torch.tensor([[1, 4, 2, 0]]), torch.tensor([[1, 5, 6]]))
    assert out.shape == (1, 3, 14)


@pytest.mark.parametrize(
    "argv",
    [
        ["demo", "self-attention", "--steps", "10", "--json"],
        ["demo", "bert", "--steps", "10", "--json"],
        ["demo", "gpt", "--steps", "10", "--mode", "char", "--json"],
        ["demo", "gpt", "--steps", "10", "--mode", "word", "--json"],
        ["demo", "seq2seq", "--steps", "10", "--json"],
        ["inspect-attention", "--model", "bert", "--steps", "5", "--json"],
        ["inspect-attention", "--model", "self-attention", "--steps", "5", "--json"],
    ],
)
def test_cli_subcommands_emit_valid_json(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli_main(argv)
    assert code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert isinstance(payload, dict)
    assert len(payload) > 0


@pytest.mark.parametrize(
    "argv",
    [
        ["demo", "bert", "--steps", "0"],
        ["demo", "gpt", "--max-new-tokens", "-1"],
        ["demo", "gpt", "--temperature", "-0.5"],
        ["demo", "gpt", "--temperature", "nan"],
        ["inspect-attention", "--model", "self-attention", "--layer", "1"],
        ["inspect-attention", "--model", "self-attention", "--text", "!!!"],
        ["inspect-attention", "--model", "bert", "--text", "!!!"],
    ],
)
def test_cli_invalid_args_exit_with_code_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(argv)
    assert exc_info.value.code == 2


def test_cli_inspect_long_text_and_cp1252_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Cp1252Buf(io.TextIOWrapper):
        def __init__(self) -> None:
            super().__init__(io.BytesIO(), encoding="cp1252")

    buf = _Cp1252Buf()
    monkeypatch.setattr(sys, "stdout", buf)
    code = cli_main(
        [
            "inspect-attention",
            "--model",
            "self-attention",
            "--steps",
            "2",
            "--text",
            "one two three four five six seven eight nine ten eleven twelve",
        ]
    )
    assert code == 0
    buf.flush()
    assert b"weights:" in buf.buffer.getvalue()

    code = cli_main(["demo", "bert", "--steps", "2", "--prompt", "hello \u4e16\u754c [MASK]"])
    assert code == 0
