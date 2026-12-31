"""Plaintext autokey restarted every few letters, words as written or reversed.

2017 8B: each letter keyed by the plaintext letter before it, the chain
restarted every 12 letters with primer A, then each word written backwards.

The primer costs nothing to search. Decrypt each block with primer A to get
d; primer k then gives d - k at even places in the block and d + k at odd
places (Vigenere form), or d + k everywhere (Beaufort form). So each block
length is one pass plus 26 shifted letter counts, and only the few closest
to English are scored.
"""

from __future__ import annotations

import math
import re

from .candidates import Candidate, CandidateSet
from .normalize import NormalizedText, normalize
from .scoring import annotate, default_scorer
from .statistics import ENGLISH_LETTER_FREQUENCY, SAMPLE_LETTERS

EN = [ENGLISH_LETTER_FREQUENCY[chr(65 + i)] / 100 for i in range(26)]


def _chi(counts: list[int], n: int) -> float:
    return sum((c - n * e) ** 2 / (n * e) for c, e in zip(counts, EN))


def _unchain(values: list[int], block: int,
             sign: int) -> tuple[list[int], list[bool]]:
    """Decrypt with primer A, and say which places a primer k adds k to.

    *sign* 1 is Vigenere, p = c - prev; -1 is Beaufort, p = prev - c.
    """
    base, prev = [], 0
    for i, c in enumerate(values):
        prev = sign * (c - (0 if i % block == 0 else prev)) % 26
        base.append(prev)
    return base, [sign == -1 or i % block % 2 == 1 for i in range(len(values))]


def solve(source: str | NormalizedText, *, scorer=None, top: int = 5,
          max_block: int = 40, keep: int = 4,
          time_budget: float | None = None) -> CandidateSet:
    """Every block length to *max_block* and none; both forms; both word orders.

    *time_budget* is accepted for the pipeline; 4,300 letters take a second,
    and the block length of a longer text is chosen on its first letters.
    """
    engine = scorer or default_scorer()
    norm = normalize(source) if isinstance(source, str) else source
    vals = [ord(c) - 65 for c in norm.letters]
    n, out = len(vals), CandidateSet()
    if n < 200:
        return out
    orders = [(False, vals)]
    lengths = [len(w) for w in re.findall(r"[A-Za-z]+", norm.original)]
    if len(lengths) > 1 and sum(lengths) == n:
        flipped, at = [], 0
        for m in lengths:
            flipped += vals[at:at + m][::-1]
            at += m
        orders.append((True, flipped))

    tried = []
    for reverse, v in orders:
        for block in [*range(2, min(max_block, n - 1) + 1), n]:
            for sign in (1, -1):
                base, up = _unchain(v[:SAMPLE_LETTERS], block, sign)
                plus, minus = [0] * 26, [0] * 26
                for d, u in zip(base, up):
                    (plus if u else minus)[d] += 1
                chi, k = min((_chi([plus[(x - k) % 26] + minus[(x + k) % 26]
                                    for x in range(26)], len(base)), k)
                             for k in range(26))
                tried.append((chi, reverse, block, sign, k, v))

    for _, reverse, block, sign, k, v in sorted(tried, key=lambda t: t[0])[:keep]:
        base, up = _unchain(v, block, sign)
        plain = "".join(chr(65 + (d + (k if u else -k)) % 26) for d, u in zip(base, up))
        form = "Vigenere" if sign == 1 else "Beaufort"
        restart = block < n
        diag = {"block": block if restart else None, "words_reversed": reverse,
                "form": form, "primer": chr(65 + k),
                "key_space_log10": math.log10(26 * len(tried))}
        annotate(diag, plain, engine)
        every = f"restarted every {block} letters" if restart else "one chain"
        flip = ", each word written backwards" if reverse else ""
        out.add(Candidate(
            method=f"{form} autokey ({every}{flip})",
            key=f"primer={chr(65 + k)} block={block if restart else 'none'}"
                + (" words reversed" if reverse else ""),
            score=engine.score(plain), plaintext=plain, diagnostics=diag,
            display=norm.relayout(plain),
        ))
    return CandidateSet(out.top(top))
