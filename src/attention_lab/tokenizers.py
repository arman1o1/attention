"""Tokenization and vocabulary utilities shared across all Transformer models."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
MASK_TOKEN = "[MASK]"

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN,
    MASK_TOKEN,
)


def normalize_ascii(text: str) -> str:
    """Fold Unicode accents to plain ASCII, lowercase, and separate basic punctuation."""
    stripped = "".join(
        ch
        for ch in unicodedata.normalize("NFD", text.lower().strip())
        if unicodedata.category(ch) != "Mn"
    )
    spaced = re.sub(r"([.!?])", r" \1", stripped)
    cleaned = re.sub(r"[^a-zA-Z.!?']+", " ", spaced)
    return re.sub(r"\s+", " ", cleaned).strip()


class WordTokenizer:
    """Regex word tokenizer with optional bracketed special-token and punctuation support."""

    def __init__(
        self,
        *,
        keep_brackets: bool = False,
        keep_punctuation: bool = False,
        lowercase: bool = True,
    ) -> None:
        self.keep_brackets = keep_brackets
        self.keep_punctuation = keep_punctuation
        self.lowercase = lowercase

        parts: list[str] = []
        if keep_brackets:
            parts.append(r"\[[A-Za-z0-9_]+\]")
        parts.append(r"[A-Za-z0-9']+")
        if keep_punctuation:
            parts.append(r"[.,!?;:]")
        self._pattern = re.compile("|".join(parts))

    def __call__(self, text: str) -> list[str]:
        tokens = self._pattern.findall(text)
        normalized: list[str] = []
        for tok in tokens:
            if self.keep_brackets and tok.startswith("[") and tok.endswith("]"):
                # Canonicalize bracketed special tokens like [mask] -> [MASK]
                normalized.append(tok.upper())
            elif self.lowercase:
                normalized.append(tok.lower())
            else:
                normalized.append(tok)
        return normalized


class CharTokenizer:
    """Character-level tokenizer for character-level causal language models."""

    def __call__(self, text: str) -> list[str]:
        return list(text)


@dataclass
class Vocabulary:
    """Bidirectional token <-> index vocabulary with explicit special-token support."""

    tokens: list[str] = field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))
    token_to_id: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique")
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.tokens)}

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        tokenizer: WordTokenizer | CharTokenizer,
        *,
        min_freq: int = 1,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> Vocabulary:
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenizer(text))
        special_set = set(special_tokens)
        regular = sorted(
            tok for tok, freq in counts.items() if freq >= min_freq and tok not in special_set
        )
        return cls(tokens=[*special_tokens, *regular])

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def sos_id(self) -> int:
        return self.token_to_id[SOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def mask_id(self) -> int:
        return self.token_to_id[MASK_TOKEN]

    def encode(
        self,
        tokens: Sequence[str],
        *,
        add_sos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        if add_sos:
            ids.append(self.sos_id)
        for tok in tokens:
            # Handle lowercase [mask] gracefully even if passed directly
            if tok.lower() == MASK_TOKEN.lower() and MASK_TOKEN in self.token_to_id:
                ids.append(self.mask_id)
            elif tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
            else:
                ids.append(self.unk_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special: bool = False) -> list[str]:
        special = {PAD_TOKEN, SOS_TOKEN, EOS_TOKEN}
        out: list[str] = []
        for idx in ids:
            tok = self.tokens[idx] if 0 <= idx < len(self.tokens) else UNK_TOKEN
            if skip_special and tok in special:
                continue
            out.append(tok)
        return out

    def to_dict(self) -> dict[str, list[str]]:
        return {"tokens": list(self.tokens)}

    @classmethod
    def from_dict(cls, payload: dict[str, list[str]]) -> Vocabulary:
        return cls(tokens=list(payload["tokens"]))
