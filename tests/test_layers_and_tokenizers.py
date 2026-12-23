"""Unit and regression tests for attention layers, tokenizers, and safe dataset helpers."""

from __future__ import annotations

import io
import stat
import urllib.request
import zipfile
from pathlib import Path

import pytest
import torch

from attention_lab.datasets import download_text, safe_extract_zip
from attention_lab.layers import (
    MultiHeadAttention,
    ScaledDotProductAttention,
    SinusoidalPositionalEncoding,
    generate_causal_mask,
    sample_next_token,
)
from attention_lab.tokenizers import (
    MASK_TOKEN,
    CharTokenizer,
    Vocabulary,
    WordTokenizer,
    normalize_ascii,
)


def test_causal_mask_structure_and_validation() -> None:
    mask = generate_causal_mask(4)
    assert mask.shape == (4, 4)
    assert torch.all(torch.tril(mask) == 0.0)
    upper = torch.triu(mask, diagonal=1)
    assert torch.all(torch.isneginf(upper[torch.triu(torch.ones(4, 4, dtype=torch.bool), 1)]))
    with pytest.raises(ValueError, match="seq_len"):
        generate_causal_mask(0)
    with pytest.raises(ValueError, match="floating-point"):
        generate_causal_mask(4, dtype=torch.long)


def test_scaled_dot_product_attention_row_sums_and_causal_mask() -> None:
    torch.manual_seed(0)
    q = torch.randn(2, 5, 8)
    k = torch.randn(2, 5, 8)
    v = torch.randn(2, 5, 8)
    attn = ScaledDotProductAttention()

    mask = generate_causal_mask(5)
    out, weights = attn(q, k, v, attn_mask=mask)
    assert out.shape == (2, 5, 8)
    assert weights.shape == (2, 5, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-5)
    # Strictly zero probability on future positions
    future_mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    assert torch.allclose(weights[:, future_mask], torch.zeros_like(weights[:, future_mask]))


def test_multi_head_attention_shapes_padding_mask_and_gradients() -> None:
    torch.manual_seed(1)
    mha = MultiHeadAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 6, 16, requires_grad=True)
    pad_mask = torch.tensor(
        [
            [False, False, False, False, True, True],
            [False, False, False, True, True, True],
        ]
    )
    out, avg_weights = mha(x, key_padding_mask=pad_mask, average_attn_weights=True)
    assert out.shape == (2, 6, 16)
    assert avg_weights.shape == (2, 6, 6)
    assert torch.allclose(avg_weights[0, :, 4:], torch.zeros(6, 2), atol=1e-6)
    assert torch.allclose(avg_weights[1, :, 3:], torch.zeros(6, 3), atol=1e-6)

    _, per_head = mha(x, average_attn_weights=False)
    assert per_head.shape == (2, 4, 6, 6)

    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=15, num_heads=4)

    combined_out, combined_w = mha(x, attn_mask=generate_causal_mask(6), key_padding_mask=pad_mask)
    assert combined_out.shape == (2, 6, 16)
    assert torch.allclose(combined_w[0, :, 4:], torch.zeros(6, 2), atol=1e-6)
    future_mask = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.allclose(combined_w[:, future_mask], torch.zeros_like(combined_w[:, future_mask]))

    with pytest.raises(ValueError, match=r"torch\.bool"):
        mha(x, key_padding_mask=pad_mask.float())


def test_sinusoidal_positional_encoding_bounds_and_odd_dim() -> None:
    pe = SinusoidalPositionalEncoding(d_model=7, max_len=10)
    x = torch.zeros(2, 10, 7)
    y = pe(x)
    assert y.shape == (2, 10, 7)
    assert not torch.allclose(y[:, 0, :], y[:, 1, :])

    with pytest.raises(ValueError, match="exceeds max_len"):
        pe(torch.zeros(1, 11, 7))


def test_sample_next_token_greedy_topk_and_validation() -> None:
    logits = torch.tensor([[0.1, 2.5, -1.0, 0.4]])
    greedy = sample_next_token(logits, temperature=0.0)
    assert int(greedy.item()) == 1

    gen = torch.Generator().manual_seed(123)
    top1 = sample_next_token(logits, temperature=1.0, top_k=1, generator=gen)
    assert int(top1.item()) == 1

    with pytest.raises(ValueError, match="temperature"):
        sample_next_token(logits, temperature=-0.1)
    with pytest.raises(ValueError, match="temperature"):
        sample_next_token(logits, temperature=float("nan"))
    with pytest.raises(ValueError, match="top_k"):
        sample_next_token(logits, top_k=0)

    # Tiny temperature (including fp16) and 1D logits must stay finite without NaNs.
    tiny = sample_next_token(logits.half(), temperature=1e-5, top_k=2)
    assert int(tiny.item()) == 1
    one_d = sample_next_token(logits[0], temperature=1e-40, top_k=2)
    assert int(one_d.item()) == 1
    passthrough = sample_next_token(logits, temperature=0.5, top_k=100)
    assert 0 <= int(passthrough.item()) < logits.size(-1)


def test_tokenizers_and_vocab_canonical_mask_roundtrip() -> None:
    assert normalize_ascii("Café! Où vas-tu?") == "cafe ! ou vas tu ?"

    tok = WordTokenizer(keep_brackets=True)
    words = tok("paris is the [mask] of france")
    assert MASK_TOKEN in words

    vocab = Vocabulary.from_texts(["paris is the capital of france"], tok)
    encoded = vocab.encode(["paris", "[mask]", "france"])
    assert encoded[1] == vocab.mask_id
    assert vocab.from_dict(vocab.to_dict()).tokens == vocab.tokens

    char_tok = CharTokenizer()
    assert char_tok("Hi!") == ["H", "i", "!"]

    no_unk = Vocabulary(tokens=["paris", "france"])
    assert no_unk.encode(["paris", "france"]) == [0, 1]
    with pytest.raises(KeyError):
        no_unk.encode(["unknown"])


def test_safe_extract_zip_blocks_zip_slip(tmp_path: Path) -> None:
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("subdir/hello.txt", "world")
    extracted = safe_extract_zip(good_zip, tmp_path / "out")
    assert len(extracted) == 1
    assert extracted[0].read_text(encoding="utf-8") == "world"

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    bad_out = tmp_path / "out_bad"
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        safe_extract_zip(bad_zip, bad_out)
    assert not bad_out.exists()

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        info = zipfile.ZipInfo("link.txt")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="Unsafe zip member type"):
        safe_extract_zip(symlink_zip, tmp_path / "out_sym")

    for malicious_name in ("ok.txt:hidden", "C:rel.txt", ".", "/abs.txt"):
        evil_zip = tmp_path / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr(malicious_name, "x")
        with pytest.raises(ValueError, match="Unsafe zip member path"):
            safe_extract_zip(evil_zip, tmp_path / "out_evil")


def test_download_text_rejects_insecure_scheme_and_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="insecure"):
        download_text("http://example.com/data.txt")
    with pytest.raises(ValueError, match="missing host"):
        download_text("https://")
    with pytest.raises(ValueError, match="timeout"):
        download_text("https://example.com/data.txt", timeout=0.0)

    class _FakeResp(io.BytesIO):
        def __init__(self, payload: bytes, final_url: str) -> None:
            super().__init__(payload)
            self._final_url = final_url

        def geturl(self) -> str:
            return self._final_url

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_build_opener(*handlers: object) -> object:
        redirect_handler = handlers[0]

        class _Opener:
            def open(self, req: urllib.request.Request, timeout: float = 15.0) -> _FakeResp:
                assert redirect_handler.redirect_request(  # type: ignore[attr-defined]
                    req, None, 302, "Found", {}, "http://evil.example/payload"
                )
                return _FakeResp(b"ok", "http://evil.example/payload")

        return _Opener()

    monkeypatch.setattr(urllib.request, "build_opener", _fake_build_opener)
    with pytest.raises(ValueError, match="insecure"):
        download_text("https://example.com/start")

    def _fake_bom_opener(*handlers: object) -> object:
        class _Opener:
            def open(self, req: urllib.request.Request, timeout: float = 15.0) -> _FakeResp:
                return _FakeResp(b"\xef\xbb\xbfhello", req.full_url)

        return _Opener()

    monkeypatch.setattr(urllib.request, "build_opener", _fake_bom_opener)
    assert download_text("HTTPS://example.com/bom.txt") == "hello"
    with pytest.raises(ValueError, match="size limit"):
        download_text("https://example.com/big.txt", max_bytes=3)
