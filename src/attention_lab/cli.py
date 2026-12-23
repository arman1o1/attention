"""Command-line interface for running CPU demos and inspecting attention weights."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

import torch

from attention_lab.datasets import (
    FACTOID_CORPUS,
    MINI_SHAKESPEARE_CORPUS,
    SCIFI_CORPUS,
    TINY_EN_FR_PAIRS,
)
from attention_lab.models.bert import predict_mask, train_mini_bert
from attention_lab.models.gpt import train_gpt
from attention_lab.models.self_attention import generate_space_log, train_space_transformer
from attention_lab.models.seq2seq import train_seq2seq, translate
from attention_lab.tokenizers import WordTokenizer


def _safe_print(text: str) -> None:
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding:
        text = text.encode(encoding, errors="replace").decode(encoding)
    print(text)


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, allow_nan=False))
        return
    for key, value in payload.items():
        if isinstance(value, list) and value and isinstance(value[0], list):
            _safe_print(f"{key}:")
            for row in value:
                formatted = " ".join(f"{float(v):.3f}" for v in row)
                _safe_print(f"  {formatted}")
        else:
            _safe_print(f"{key}: {value}")


def _run_demo(args: argparse.Namespace) -> int:
    arch: str = args.arch
    if arch == "self-attention":
        sa_model, sa_tok, sa_vocab, losses = train_space_transformer(
            SCIFI_CORPUS,
            epochs=args.steps,
            seed=args.seed,
            device=args.device,
        )
        prompt = args.prompt or "the alien ship"
        generated = generate_space_log(
            sa_model,
            sa_tok,
            sa_vocab,
            prompt,
            length=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )
        _emit(
            {
                "architecture": "self-attention",
                "steps": args.steps,
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "prompt": prompt,
                "generated": generated,
            },
            as_json=args.json,
        )
        return 0

    if arch == "bert":
        bert_model, bert_tok, bert_vocab, losses = train_mini_bert(
            FACTOID_CORPUS,
            epochs=args.steps,
            seed=args.seed,
            device=args.device,
        )
        query = args.prompt or "paris is the [MASK] of france"
        filled, top_preds = predict_mask(bert_model, bert_tok, bert_vocab, query, top_k=3)
        _emit(
            {
                "architecture": "bert",
                "steps": args.steps,
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "query": query,
                "filled": filled,
                "top_predictions": [
                    {"token": token, "prob": round(prob, 4)} for token, prob in top_preds
                ],
            },
            as_json=args.json,
        )
        return 0

    if arch == "gpt":
        gpt_model, gpt_tok, gpt_vocab, losses = train_gpt(
            MINI_SHAKESPEARE_CORPUS,
            mode=args.mode,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
        )
        prompt = args.prompt or ("ROMEO: " if args.mode == "char" else "romeo :")
        prompt_ids = gpt_vocab.encode(gpt_tok(prompt)) or [gpt_vocab.unk_id]
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
        gen = torch.Generator(device=args.device)
        gen.manual_seed(args.seed)
        out_ids = gpt_model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            generator=gen,
        )
        decoded_tokens = gpt_vocab.decode(out_ids[0].tolist(), skip_special=True)
        generated = "".join(decoded_tokens) if args.mode == "char" else " ".join(decoded_tokens)
        _emit(
            {
                "architecture": "gpt",
                "mode": args.mode,
                "steps": args.steps,
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "prompt": prompt,
                "generated": generated,
            },
            as_json=args.json,
        )
        return 0

    if arch == "seq2seq":
        seq_model, seq_tok, src_vocab, tgt_vocab, losses = train_seq2seq(
            TINY_EN_FR_PAIRS,
            epochs=args.steps,
            seed=args.seed,
            device=args.device,
        )
        sentence = args.prompt or "i am happy."
        translated = translate(seq_model, seq_tok, src_vocab, tgt_vocab, sentence)
        _emit(
            {
                "architecture": "seq2seq",
                "steps": args.steps,
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "source": sentence,
                "translation": translated,
            },
            as_json=args.json,
        )
        return 0

    raise ValueError(f"Unsupported architecture: {arch}")


def _run_inspect(args: argparse.Namespace) -> int:
    if args.model == "bert":
        text = args.text if args.text is not None else "paris is the [mask] of france"
        raw_tokens = WordTokenizer(keep_brackets=True)(text)
        if not raw_tokens:
            raise ValueError("Input text must contain at least one token")
        model, tok, vocab, _ = train_mini_bert(
            FACTOID_CORPUS,
            epochs=args.steps,
            seed=args.seed,
            device=args.device,
        )
        tokens = tok(text)
        ids = torch.tensor([vocab.encode(tokens)], dtype=torch.long, device=args.device)
        weights = model.extract_attention(ids, layer_idx=args.layer)[0].cpu().tolist()
    else:
        if args.layer != 0:
            raise ValueError("--layer must be 0 when --model is 'self-attention'")
        text = args.text if args.text is not None else "alien saw the astronaut"
        preview_tok = WordTokenizer()
        raw_tokens = preview_tok(text)
        if not raw_tokens:
            raise ValueError("Input text must contain at least one token")
        max_seq_len = max(len(preview_tok(s)) for s in SCIFI_CORPUS) - 1
        seq_len = min(max(4, len(raw_tokens)), max_seq_len)
        model_sa, tok, vocab, _ = train_space_transformer(
            SCIFI_CORPUS,
            seq_len=seq_len,
            epochs=args.steps,
            seed=args.seed,
            device=args.device,
        )
        tokens = tok(text)[: model_sa.seq_len]
        ids = torch.tensor([vocab.encode(tokens)], dtype=torch.long, device=args.device)
        with torch.no_grad():
            _, attn = model_sa(ids)
        weights = attn[0].cpu().tolist()

    _emit(
        {
            "model": args.model,
            "tokens": tokens,
            "weights": [[round(float(v), 4) for v in row] for row in weights],
        },
        as_json=args.json,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attention-lab",
        description="Run offline CPU Transformer demos and inspect attention matrices.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Train and run a tiny offline demo model.")
    demo.add_argument(
        "arch",
        choices=["self-attention", "bert", "gpt", "seq2seq"],
        help="Transformer architecture to train and evaluate.",
    )
    demo.add_argument("--steps", type=int, default=40, help="Training epochs/steps.")
    demo.add_argument("--seed", type=int, default=42, help="Random seed.")
    demo.add_argument("--device", default="cpu", help="PyTorch device (default: cpu).")
    demo.add_argument("--prompt", default=None, help="Input prompt, masked query, or sentence.")
    demo.add_argument(
        "--max-new-tokens",
        type=int,
        default=12,
        help="Tokens/characters to generate (self-attention/gpt).",
    )
    demo.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = deterministic greedy).",
    )
    demo.add_argument(
        "--mode",
        choices=["char", "word"],
        default="char",
        help="Tokenization mode for GPT demo.",
    )
    demo.add_argument("--json", action="store_true", help="Emit JSON output.")

    inspect = subparsers.add_parser(
        "inspect-attention",
        help="Print averaged self-attention weights for a sentence.",
    )
    inspect.add_argument(
        "--model",
        choices=["self-attention", "bert"],
        default="bert",
        help="Model architecture to inspect.",
    )
    inspect.add_argument("--text", default=None, help="Sentence to inspect.")
    inspect.add_argument("--layer", type=int, default=0, help="Encoder layer index for BERT.")
    inspect.add_argument("--steps", type=int, default=15, help="Warm-up training epochs.")
    inspect.add_argument("--seed", type=int, default=42, help="Random seed.")
    inspect.add_argument("--device", default="cpu", help="PyTorch device (default: cpu).")
    inspect.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if args.command == "demo":
        if args.max_new_tokens < 0:
            parser.error("--max-new-tokens must be >= 0")
        if not math.isfinite(args.temperature) or args.temperature < 0.0:
            parser.error("--temperature must be finite and >= 0.0")
    try:
        if args.command == "demo":
            return _run_demo(args)
        if args.command == "inspect-attention":
            return _run_inspect(args)
    except ValueError as exc:
        parser.error(str(exc))
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
