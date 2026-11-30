"""A substitution under a periodic shift: line the columns up, then substitute.

The gap this closes
-------------------
2017 challenge 6B is 2,238 letters that read as polyalphabetic (index of
coincidence 0.042) and came back `weak` from every stage. Against its published
decrypt, at period 15 EVERY column is the same substitution of the plaintext,
an affine one (c = 7p + b), each with its own shift. Vigenere assumes the
plain alphabet is in order, so it could not read it; the substitution climber
sees fifteen alphabets at once and cannot either.

The attack
----------
1. **The period** is the smallest one whose columns have an English index of
   coincidence (0.065 on 6B at 15 and 30, about 0.049 elsewhere).
2. **The shifts.** Because every column is the same alphabet moved along, the
   letter counts of column j are the counts of column 0 rotated by the
   difference of their shifts. That rotation is the one that maximises the
   dot product of the two count vectors; each column is then re-aligned
   against the sum of all the others, which is steadier than column 0 alone.
3. **One substitution.** Subtracting each column's shift leaves a single
   monoalphabetic substitution of the plaintext, and the existing climber
   reads it.

Any plain alphabet works, not only an affine one: this is the Quagmire I
construction (keyed plain alphabet, straight cipher alphabet) as well. A plain
Vigenere would pass too, as the case where the alphabet is in order, and is
refused on purpose: its aligned text is English under one Caesar shift, the
Vigenere stage reads it exactly, and the substitution climb's near-miss
(99.5% on 2017 6A, 99.8% on 2023 8A) outranked that exact reading.

It refuses cheaply: a monoalphabetic text is turned away by its own index of
coincidence, and a text with no period at or below :data:`MAX_PERIOD` whose
columns read as English is turned away before any work.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .candidates import Candidate, CandidateSet
from .normalize import ALPHABET, NormalizedText, normalize
from .scoring import EnglishScorer, annotate, default_scorer
from .statistics import chi_squared_english

METHOD = "Substitution under a periodic shift (columns aligned)"

#: Longest period screened.
MAX_PERIOD = 30

#: Fewest letters per column. Below it the count vectors are too thin for the
#: alignment to be trusted.
MIN_PER_COLUMN = 40

#: A column reads as English at or above this index of coincidence (English
#: is about 0.066; a period-15 polyalphabetic sits near 0.042 overall).
MIN_COLUMN_IC = 0.058

#: A whole text at or above this is already monoalphabetic, and other stages
#: read it.
MAX_TEXT_IC = 0.058

#: Below this, the aligned text is English under a single Caesar shift: the
#: plain alphabet was in order and this is a plain Vigenere. MEASURED with
#: `chi_squared_english` at the best shift: 0.0 on 2017 6A and 2023 8A and
#: 0.0-0.1 on English, against 1.0-3.1 for affine, keyword and reversed
#: alphabets at 600 and 2,200 letters (2.4 on 2017 6B).
CAESAR_CHI = 0.4

#: Columns whose index of coincidence is within this of the best are treated
#: as equally good, so the smallest such period wins over its multiples.
PERIOD_TIE = 0.006


@dataclass(frozen=True)
class Alignment:
    period: int
    column_ic: float
    shifts: tuple[int, ...]
    aligned: str
    aligned_ic: float


def _ic(text) -> float:
    counts = Counter(text)
    n = sum(counts.values())
    if n < 2:
        return 0.0
    return sum(v * (v - 1) for v in counts.values()) / (n * (n - 1))


def _counts(column: str) -> list[int]:
    found = Counter(column)
    return [found.get(letter, 0) for letter in ALPHABET]


def _best_rotation(reference: list[int], column: list[int]) -> int:
    """The shift s for which column[(x + s) % 26] best matches reference[x]."""
    return max(range(26), key=lambda s: (
        sum(reference[x] * column[(x + s) % 26] for x in range(26)), -s))


def detect(source: str | NormalizedText) -> Alignment | None:
    """Find the period and the column shifts, or return None."""
    letters = (source.letters if isinstance(source, NormalizedText)
               else normalize(source).letters)
    if _ic(letters) >= MAX_TEXT_IC:
        return None
    column_ic = {}
    for period in range(2, MAX_PERIOD + 1):
        if len(letters) // period < MIN_PER_COLUMN:
            break
        column_ic[period] = sum(_ic(letters[i::period])
                                for i in range(period)) / period
    passing = {p: v for p, v in column_ic.items() if v >= MIN_COLUMN_IC}
    if not passing:
        return None
    top = max(passing.values())
    period = min(p for p, v in passing.items() if v >= top - PERIOD_TIE)

    columns = [_counts(letters[i::period]) for i in range(period)]
    shifts = [0] + [_best_rotation(columns[0], columns[j])
                    for j in range(1, period)]
    for _ in range(3):
        # Re-align each column against the sum of all the others, already
        # rotated into column 0's frame.
        total = [0] * 26
        for j in range(period):
            for x in range(26):
                total[x] += columns[j][(x + shifts[j]) % 26]
        changed = False
        for j in range(1, period):
            others = [total[x] - columns[j][(x + shifts[j]) % 26]
                      for x in range(26)]
            best = _best_rotation(others, columns[j])
            if best != shifts[j]:
                shifts[j], changed = best, True
        if not changed:
            break

    aligned = "".join(
        ALPHABET[(ALPHABET.index(c) - shifts[i % period]) % 26]
        for i, c in enumerate(letters))
    aligned_ic = _ic(aligned)
    if aligned_ic < MIN_COLUMN_IC:
        return None
    best_shift = min(chi_squared_english(
        "".join(ALPHABET[(ALPHABET.index(c) - s) % 26] for c in aligned))
        for s in range(26))
    if best_shift < CAESAR_CHI:
        return None
    return Alignment(period=period, column_ic=round(passing[period], 5),
                     shifts=tuple(shifts), aligned=aligned,
                     aligned_ic=round(aligned_ic, 5))


def solve(source: str | NormalizedText, *, scorer: EnglishScorer | None = None,
          top: int = 5, seed: int | None = None,
          time_budget: float | None = None) -> CandidateSet:
    """Align the columns, then solve the substitution underneath."""
    from . import substitution

    normalized = source if isinstance(source, NormalizedText) else normalize(source)
    found = CandidateSet(source_letters=normalized.letters)
    alignment = detect(normalized)
    if alignment is None:
        return found
    engine = scorer if scorer is not None else default_scorer()
    inner = substitution.solve(
        alignment.aligned, scorer=engine, top=top, seed=seed,
        **({"time_budget": time_budget} if time_budget else {}))
    shifts = "".join(ALPHABET[s] for s in alignment.shifts)
    for candidate in inner.ranked()[:top]:
        diagnostics = dict(candidate.diagnostics)
        diagnostics.update({
            "period": alignment.period,
            "column_index_of_coincidence": alignment.column_ic,
            "aligned_index_of_coincidence": alignment.aligned_ic,
            "column_shifts": shifts,
        })
        annotate(diagnostics, candidate.plaintext, engine)
        found.add(Candidate(
            method=METHOD,
            key=(f"period {alignment.period}, column shifts {shifts} "
                 f"(column 1 = A); then {candidate.key}"),
            score=candidate.score,
            plaintext=candidate.plaintext,
            diagnostics=diagnostics,
            display=normalized.relayout(candidate.plaintext),
        ))
    return CandidateSet(found.top(top), source_letters=normalized.letters)
