"""Autokey restarted in fixed blocks, optionally with every word reversed.

2017 challenge 8B keyed each letter by the plaintext letter before it
(Vigenere autokey), restarted the chain every 12 letters with primer A, and
then wrote each word backwards. Word lengths survive, so a repeated word
mostly repeats its cipher except at the end that took the previous word's
letter. The autokey stage assumes one unbroken chain and reads words in the
order written, so it found nothing.

The search is cheap because the primer drops out. Decrypt each block with
primer A; any other primer then only moves the letters at even places in the
block one way and the odd places the other (Vigenere form), or all of them
together (Beaufort form). So each block length, form and word order costs one
pass over the text plus 26 letter-count checks, and only the few whose
letters look most like English are scored as English.
"""

from __future__ import annotations

import re

from .candidates import Candidate, CandidateSet
from .normalize import NormalizedText, normalize
from .scoring import EnglishScorer, annotate, default_scorer
from .statistics import ENGLISH_LETTER_FREQUENCY

A = ord("A")
EXPECTED = [ENGLISH_LETTER_FREQUENCY[chr(A + i)] / 100.0 for i in range(26)]
FORMS = ("Vigenere", "Beaufort")
MIN_LETTERS = 200


def _chi(counts: list[int], total: int) -> float:
    return sum((c - total * e) ** 2 / (total * e)
               for c, e in zip(counts, EXPECTED)) / total


def _base(values: list[int], block: int, form: str) -> list[int]:
    """Decrypt every block with primer A (0)."""
    out: list[int] = []
    for start in range(0, len(values), block):
        prev = 0
        for c in values[start:start + block]:
            prev = (c - prev) % 26 if form == "Vigenere" else (prev - c) % 26
            out.append(prev)
    return out


def _with_primer(base: list[int], block: int, form: str, k: int) -> list[int]:
    if form == "Beaufort":
        return [(d + k) % 26 for d in base]
    return [(d + k if (i % block) % 2 else d - k) % 26
            for i, d in enumerate(base)]


def _best_primer(base: list[int], block: int, form: str) -> tuple[float, int]:
    even, odd = [0] * 26, [0] * 26
    for i, d in enumerate(base):
        (odd if (i % block) % 2 else even)[d] += 1
    best = (float("inf"), 0)
    for k in range(26):
        if form == "Beaufort":
            counts = [even[(x - k) % 26] + odd[(x - k) % 26] for x in range(26)]
        else:
            counts = [even[(x + k) % 26] + odd[(x - k) % 26] for x in range(26)]
        best = min(best, (_chi(counts, len(base)), k))
    return best


def solve(source: str | NormalizedText, *, scorer: EnglishScorer | None = None,
          top: int = 5, max_block: int = 40, keep: int = 4,
          time_budget: float | None = None) -> CandidateSet:
    """Try every block length up to *max_block* (and no restart at all),
    both autokey forms, and the words as written or reversed.

    *time_budget* is accepted for the pipeline and not needed: 4,300 letters
    take about a second.
    """
    engine = scorer if scorer is not None else default_scorer()
    normalized = normalize(source) if isinstance(source, str) else source
    letters = normalized.letters
    out = CandidateSet()
    if len(letters) < MIN_LETTERS:
        return out
    values = [ord(c) - A for c in letters]
    orders = [(False, values)]
    lengths = [len(w) for w in re.findall(r"[A-Za-z]+", normalized.original)]
    if len(lengths) > 1 and sum(lengths) == len(values):
        flipped: list[int] = []
        at = 0
        for n in lengths:
            flipped.extend(reversed(values[at:at + n]))
            at += n
        orders.append((True, flipped))

    blocks = list(range(2, min(max_block, len(values) - 1) + 1)) + [len(values)]
    ranked = []
    for reverse, vals in orders:
        for block in blocks:
            for form in FORMS:
                base = _base(vals, block, form)
                chi, k = _best_primer(base, block, form)
                ranked.append((chi, reverse, block, form, k, base))
    ranked.sort(key=lambda r: r[0])

    for chi, reverse, block, form, k, base in ranked[:keep]:
        plain = "".join(chr(A + v) for v in _with_primer(base, block, form, k))
        restart = block < len(values)
        diagnostics = {"block": block if restart else None,
                       "words_reversed": reverse, "form": form,
                       "primer": chr(A + k), "chi_squared": round(chi, 4)}
        annotate(diagnostics, plain, engine)
        every = f"restarted every {block} letters" if restart else "one chain"
        flip = ", each word written backwards" if reverse else ""
        out.add(Candidate(
            method=f"{form} autokey ({every}{flip})",
            key=f"primer={chr(A + k)} block={block if restart else 'none'}"
                + (" words reversed" if reverse else ""),
            score=engine.score(plain),
            plaintext=plain,
            diagnostics=diagnostics,
            display=normalized.relayout(plain),
        ))
    return CandidateSet(out.top(top)) if top else out
