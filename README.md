# attention (`attention-lab`)

[![CI](https://github.com/arman1o1/attention/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/attention/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

From-scratch PyTorch implementations of core attention mechanisms and the three canonical Transformer architectures – **Encoder-only (MiniBERT)**, **Decoder-only (GPT)**, and **Encoder-Decoder (Seq2Seq)** – packaged as a typed, CPU-runnable Python library and CLI (`attention-lab`).

## What's Inside

| Component | Module | Description |
| :--- | :--- | :--- |
| Core Attention & Layers | `attention_lab.layers` | `ScaledDotProductAttention`, from-scratch `MultiHeadAttention` (explicit Q/K/V/$W_O$ projections), `SinusoidalPositionalEncoding`, `generate_causal_mask`, and `sample_next_token` (greedy + temperature + top-k). |
| Tokenizers & Vocab | `attention_lab.tokenizers` | `WordTokenizer` (canonical `[MASK]` handling), `CharTokenizer`, `normalize_ascii`, and serializable `Vocabulary`. |
| Self-Attention LM | `attention_lab.models.self_attention` | `SpaceTransformer` causal next-token predictor with attention weight extraction and offline sci-fi corpus training. |
| Encoder-Only (BERT) | `attention_lab.models.bert` | `MiniBERT` bidirectional masked language model with full token+position attention extraction and `predict_mask`. |
| Decoder-Only (GPT) | `attention_lab.models.gpt` | Self-contained `GPTDecoder` supporting both character-level and word-level autoregressive generation. |
| Encoder-Decoder | `attention_lab.models.seq2seq` | `Seq2SeqTransformer` with $\sqrt{d_{\text{model}}}$ scaling, padding/causal masks, and `torch.no_grad()` greedy decoding. |
| Offline Corpora & Loaders | `attention_lab.datasets` | Bundled toy corpora for instant offline CPU runs, plus Zip Slip-safe archive extraction (`safe_extract_zip`) and HTTPS-enforced `download_text`. |
| Original Notebooks | `notebooks/` | Archived original educational Jupyter notebooks (`Self-Attention.ipynb`, `BERT_Encoder.ipynb`, `Shakespeare_Decoder_GPT.ipynb`, `Shakespeare_GPT.ipynb`, `Encoder_Decoder_Translation_en2fr.ipynb`). |

## Installation

Using `uv` (recommended, CPU-only PyTorch):

```bash
uv venv
source .venv/bin/activate  # PowerShell: .venv\Scripts\Activate.ps1
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[dev]"
```

(If you skip activating `.venv`, prefix the CLI and dev commands below with `uv run --no-sync`.)

Or with `pip`:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
```

## CLI Quickstart

All demos train and run offline on CPU in seconds:

```bash
# Bidirectional masked language modeling (MiniBERT)
attention-lab demo bert --steps 80 --prompt "paris is the [MASK] of france"

# Causal Self-Attention next-token prediction
attention-lab demo self-attention --steps 60 --prompt "the alien ship"

# Character- or word-level GPT decoder on bundled Shakespeare excerpt
attention-lab demo gpt --mode char --steps 60 --prompt "ROMEO: " --max-new-tokens 32
attention-lab demo gpt --mode word --steps 60 --prompt "romeo :" --max-new-tokens 12

# Encoder-Decoder English-to-French translation
attention-lab demo seq2seq --steps 80 --prompt "i am happy."

# Inspect averaged self-attention weights as JSON
attention-lab inspect-attention --model bert --text "paris is the [mask] of france" --json
```

## Python API Example

```python
import torch
from attention_lab import (
    MultiHeadAttention,
    generate_causal_mask,
    predict_mask,
    train_mini_bert,
)
from attention_lab.datasets import FACTOID_CORPUS

# 1. From-scratch causal Multi-Head Attention
mha = MultiHeadAttention(d_model=32, num_heads=4)
x = torch.randn(2, 6, 32)
out, weights = mha(x, attn_mask=generate_causal_mask(6))
print(out.shape, weights.shape)  # torch.Size([2, 6, 32]) torch.Size([2, 6, 6])

# 2. Train MiniBERT offline and fill a masked token
model, tokenizer, vocab, losses = train_mini_bert(FACTOID_CORPUS, epochs=80, seed=42)
filled, top_preds = predict_mask(model, tokenizer, vocab, "paris is the [mask] of france", top_k=3)
print(filled, top_preds)
```

## Development & Verification

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest -v
```

## License

MIT License – see [LICENSE](LICENSE).
