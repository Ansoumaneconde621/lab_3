"""Tokenize a sentence with multiple tokenizers, count tokens, estimate cost."""

from dataclasses import dataclass
from typing import Callable


# ----------------------------------------------------------------------------
# Tokenizer loaders
# ----------------------------------------------------------------------------
def load_tiktoken(encoding: str = "cl100k_base") -> Callable[[str], list]:
    """Return a function (text -> list of int) for a tiktoken encoding.

    Common encodings:
      cl100k_base : GPT-3.5 / GPT-4
      o200k_base  : GPT-4o
      p50k_base   : older Codex / text-davinci
    """
    import tiktoken
    enc = tiktoken.get_encoding(encoding)
    return enc.encode


def load_hf_tokenizer(model_name: str):
    """Return a function (text -> list of int) for any HF tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    return lambda text: tok.encode(text, add_special_tokens=False)


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------
@dataclass
class TokenCount:
    name: str
    text: str
    n_chars: int
    n_tokens: int

    @property
    def tokens_per_char(self) -> float:
        return self.n_tokens / max(self.n_chars, 1)


def count(tokenize_fn: Callable[[str], list], text: str, name: str) -> TokenCount:
    ids = tokenize_fn(text)
    return TokenCount(name=name, text=text, n_chars=len(text), n_tokens=len(ids))


def compare_languages(tokenize_fn: Callable, samples: dict) -> list:
    """samples: dict[language_label, text]. Returns list[TokenCount]."""
    return [count(tokenize_fn, text, lang) for lang, text in samples.items()]


# ----------------------------------------------------------------------------
# Cost helpers
# ----------------------------------------------------------------------------
USD_PER_CFA = 1 / 600.0  # rough 2025-26 rate; update if needed


def cost_usd(n_tokens: int, price_per_million: float) -> float:
    """price_per_million in USD per 1M tokens."""
    return n_tokens / 1_000_000 * price_per_million


def cost_cfa(n_tokens: int, price_per_million_usd: float) -> float:
    return cost_usd(n_tokens, price_per_million_usd) / USD_PER_CFA


def premium_vs_english(counts: list, english_label: str = "EN") -> dict:
    """Return {lang: ratio_vs_english} for the same content in N languages."""
    en = next(c for c in counts if c.name == english_label)
    return {c.name: c.n_tokens / en.n_tokens for c in counts}
