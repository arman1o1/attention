"""From-scratch PyTorch attention mechanisms and Transformer architectures."""

from attention_lab.layers import (
    MultiHeadAttention,
    ScaledDotProductAttention,
    SinusoidalPositionalEncoding,
    generate_causal_mask,
    sample_next_token,
)
from attention_lab.models.bert import MiniBERT, predict_mask, train_mini_bert
from attention_lab.models.gpt import GPTDecoder, train_gpt
from attention_lab.models.self_attention import (
    SpaceTransformer,
    generate_space_log,
    train_space_transformer,
)
from attention_lab.models.seq2seq import Seq2SeqTransformer, train_seq2seq, translate
from attention_lab.tokenizers import CharTokenizer, Vocabulary, WordTokenizer, normalize_ascii

__version__ = "0.2.0"

__all__ = [
    "CharTokenizer",
    "GPTDecoder",
    "MiniBERT",
    "MultiHeadAttention",
    "ScaledDotProductAttention",
    "Seq2SeqTransformer",
    "SinusoidalPositionalEncoding",
    "SpaceTransformer",
    "Vocabulary",
    "WordTokenizer",
    "__version__",
    "generate_causal_mask",
    "generate_space_log",
    "normalize_ascii",
    "predict_mask",
    "sample_next_token",
    "train_gpt",
    "train_mini_bert",
    "train_seq2seq",
    "train_space_transformer",
    "translate",
]
