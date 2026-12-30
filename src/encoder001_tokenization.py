"""Direct SentencePiece tokenisation and chunking for ENCODER-001 (deberta-v3-base).

Why direct SentencePiece: the training-only audit found that the transformers 5.x DeBERTa wrapper turns the no-break
space into an unknown token; the checkpoint's own SentencePiece model does not. Amendment A1 requires this pipeline to
be validated against the checkpoint's ORIGINAL slow tokenizer (see ``encoder001_validate_tokenization.py``).

Policy (Amendment A1): unknown tokens that SentencePiece legitimately produces are counted, never a reason to drop an
essay. Errors are raised only for an empty token sequence or an id outside the model's embedding table.
"""

from __future__ import annotations

import math

PAD, CLS, SEP, UNK = 0, 1, 2, 3
VOCAB_SIZE_MODEL = 128100          # rows of the embedding table (config.json)
CONTENT_BUDGET = 510               # 512 positions - [CLS] - [SEP]


class TokenisationError(ValueError):
    """Empty input or an invalid id (the only reasons an essay may be rejected)."""


class DirectTokenizer:
    """SentencePiece called directly on the pinned ``spm.model``; ids are the checkpoint's ids."""

    def __init__(self, spm_model_path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))
        if (self.sp.pad_id(), self.sp.bos_id(), self.sp.eos_id(), self.sp.unk_id()) != (PAD, CLS, SEP, UNK):
            raise TokenisationError("SentencePiece special ids differ from the checkpoint's (pad, cls, sep, unk) = (0, 1, 2, 3)")

    def encode_content(self, text: str) -> list[int]:
        """Content token ids of a whole essay (no special tokens). Raises on empty output or an invalid id."""
        ids = self.sp.encode(text)
        validate_ids(ids)
        return ids

    def with_specials(self, ids: list[int]) -> list[int]:
        return [CLS] + list(ids) + [SEP]


def validate_ids(ids) -> None:
    """Errors only for an empty sequence or an id outside [0, VOCAB_SIZE_MODEL)."""
    if len(ids) == 0:
        raise TokenisationError("empty token sequence")
    lo, hi = min(ids), max(ids)
    if lo < 0 or hi >= VOCAB_SIZE_MODEL:
        raise TokenisationError(f"token id out of range [0, {VOCAB_SIZE_MODEL}): min {lo}, max {hi}")


def count_unknown(ids) -> int:
    """Legitimate unknown tokens (id 3) in a content sequence; counted and reported, never a reason to drop an essay."""
    return sum(1 for t in ids if t == UNK)


def chunk_sizes(length: int, budget: int = CONTENT_BUDGET) -> list[int]:
    """Near-equal contiguous chunk sizes: n = ceil(L / budget) pieces differing by at most one token."""
    n = max(1, math.ceil(length / budget))
    base, extra = divmod(length, n)
    return [base + 1] * extra + [base] * (n - extra)


def chunk_ids(ids: list[int], budget: int = CONTENT_BUDGET) -> list[list[int]]:
    """Cut content ids into the even chunks (nothing discarded, order preserved, no overlap)."""
    out, pos = [], 0
    for size in chunk_sizes(len(ids), budget):
        out.append(list(ids[pos:pos + size]))
        pos += size
    assert pos == len(ids)
    return out
