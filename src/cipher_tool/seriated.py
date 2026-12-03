"""A Polybius square whose two coordinates are written as separate BLOCKS.

Every row coordinate first, then every column coordinate (2024 8B, 3,025
digits; 2024 7B in two alphabets), or the same done in STRIPS of a few
letters at a time, block after block (2026 8B: strips of five, 2,414
digits). The split point or strip length is found without a key by scoring
the pairing: the right one gives cells with an English-like index of
coincidence; then the cells are solved as a substitution. Method and
measurements: ALGORITHMS.md, "Polybius with split coordinates".
"""

from __future__ import annotations

import collections
import random
from dataclasses import dataclass

#: Each half must hold at least this many coordinates. Below it the index of
#: coincidence is noise: sweeping every split position on a message that is
#: NOT seriated threw up "peaks" of 0.0647 on 213 units, which is what noise
#: looks like when you let a search look at short windows.
MINIMUM_UNITS = 300

#: How far from the exact middle to look. A true split fractionation has two
#: halves of equal length by construction, so this only allows for a message
#: that gained or lost a symbol in transcription -- and hand-copied
#: competition material does that routinely. 2024 8B is 3,025 symbols with the
#: split at 1,513, one clear of the middle.
SLACK = 6

#: The cells must have the index of coincidence of English text. English over
#: a 25-cell square is about 0.069; a wrong pairing sits near 1/25 = 0.040,
#: and the observed median over every wrong split was 0.0409. The bar sits in
#: the gap.
MINIMUM_IC = 0.055

#: The cells must also beat the same construction on a SHUFFLE of the same
#: symbols by this much. The absolute bar alone would be a statement about the
#: alphabet size; this one is a statement about the ORDER, which is where the
#: cipher is.
MINIMUM_GAP = 0.012

#: Fixed so a rerun gives the same control, and a reported gap is reproducible
#: rather than a lucky shuffle.
CONTROL_SEED = 0

#: A seriated Polybius is written in the labels of a square -- five or six
#: symbols, sometimes eight. A 26-letter stream is not this cipher, and saying
#: so up front keeps the stage free on everything else.
MAX_SYMBOLS = 8

#: The cells must be a real alphabet, not a handful of values repeated.
#:
#: FOUND BY A CONTROL, not by reasoning. Handed an ordinary INTERLEAVED
#: Polybius message whose plaintext happened to repeat with a period dividing
#: the half-length, the detector paired every symbol with an identical one and
#: reported an index of coincidence of 0.204 -- the highest number in these
#: tests, from five distinct cells, on the wrong cipher entirely. A high index
#: of coincidence is also what COLLAPSE looks like, and nothing above
#: distinguishes the two. Real text over a 25-cell square uses 23 to 25 cells;
#: the reference message uses 23.
MINIMUM_CELLS = 18

#: Letters used to relabel cells before handing them to the substitution
#: solver. J is omitted because a 5x5 square omits one letter and J is the
#: usual choice; the label is arbitrary either way.
_CELL_LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXYZ"

METHOD = "Polybius with the two coordinates written as separate blocks"
METHOD_STRIPS = "Polybius with the coordinates written in strips"

#: Strip lengths tried, in letters. Each strip is the rows of that many
#: letters, then their columns. A strip as long as the message is the
#: whole-message split, which :func:`detect` tries first with its own slack.
STRIP_PERIODS = range(2, 41)


@dataclass(frozen=True)
class Seriation:
    """A split that turns a symbol stream into letter-shaped cells.

    Attributes
    ----------
    split:
        Index where the second coordinate block starts.
    cells:
        The recovered cells, one per plaintext letter.
    index_of_coincidence:
        Of the cells. English over a 25-cell square is about 0.069.
    control:
        The same figure for the same construction over a shuffle of the same
        symbols, which is what the finding has to beat.
    """

    split: int
    cells: tuple[str, ...]
    index_of_coincidence: float
    control: float
    #: Strip length in letters, or None when the whole message is one split.
    period: int | None = None

    @property
    def gap(self) -> float:
        """How far the finding beats its own null control.

        The raw index of coincidence is not evidence by itself: it partly
        measures how many distinct cells there are. The margin over the same
        construction on shuffled symbols is the part that is about ORDER.
        """
        return self.index_of_coincidence - self.control


def index_of_coincidence(items) -> float:
    """Probability that two items drawn from *items* are equal."""
    counts = collections.Counter(items)
    total = sum(counts.values())
    if total < 2:
        return 0.0
    return sum(n * (n - 1) for n in counts.values()) / (total * (total - 1))


def pair_at(stream: str, split: int) -> list[str]:
    """Cells formed by pairing symbol *i* with symbol *split + i*."""
    count = min(split, len(stream) - split)
    return [stream[i] + stream[split + i] for i in range(count)]


def unstrip(stream: str, period: int) -> list[str]:
    """Cells from strips of *period* letters: in each block of ``2 * period``
    symbols, symbol *k* pairs with symbol *k + half*. The last block is
    usually short and is split at its own middle."""
    cells: list[str] = []
    for start in range(0, len(stream), 2 * period):
        block = stream[start:start + 2 * period]
        half = len(block) // 2
        cells.extend(block[k] + block[k + half] for k in range(half))
    return cells


def encipher(plaintext: str, square: str, *, rows: str = "12345",
             columns: str = "12345", period: int | None = None) -> str:
    """Encipher with a 5x5 square, first coordinates then second coordinates.

    Written out so the family can be exercised on more than the one real
    message: a solver measured against nothing but its own single example is
    measured against nothing.

    *rows* and *columns* are the labels each coordinate is written in. 2024
    7B wrote the rows as ``a``-``e`` and the columns as ``1``-``5``. With a
    *period*, the same is done strip by strip, *period* letters at a time.
    """
    size = 5
    letters = [c for c in plaintext.upper() if c in square]
    step = period or max(len(letters), 1)
    out = []
    for start in range(0, len(letters), step):
        strip = letters[start:start + step]
        out.extend(rows[square.index(c) // size] for c in strip)
        out.extend(columns[square.index(c) % size] for c in strip)
    return "".join(out)


def decipher(ciphertext: str, square: str, *, rows: str = "12345",
             columns: str = "12345", period: int | None = None) -> str:
    """Invert :func:`encipher`. Written out rather than inferred."""
    size = 5
    stream = "".join(ciphertext.split())
    cells = (unstrip(stream, period) if period
             else pair_at(stream, len(stream) // 2))
    out = []
    for cell in cells:
        row, column = rows.index(cell[0]), columns.index(cell[1])
        out.append(square[row * size + column])
    return "".join(out)


def detect(stream: str) -> Seriation | None:
    """Find the split, or return None. Cheap, and refuses far more than it finds.

    Only splits within :data:`SLACK` of the middle are tried, because a true
    split fractionation has two halves of equal length by construction. That
    is not a shortcut, it is the reason the finding can be trusted: there are
    thirteen candidates, not two thousand, so there is no room for the best of
    N coincidences.
    """
    stream = "".join(str(stream).split())
    if not _labels_fit(stream):
        return None
    if len(stream) < 2 * MINIMUM_UNITS:
        return None

    shuffled = list(stream)
    random.Random(CONTROL_SEED).shuffle(shuffled)
    shuffled = "".join(shuffled)

    middle = len(stream) // 2
    best: Seriation | None = None
    for split in range(middle - SLACK, middle + SLACK + 1):
        if min(split, len(stream) - split) < MINIMUM_UNITS:
            continue
        cells = pair_at(stream, split)
        found = Seriation(
            split=split,
            cells=tuple(cells),
            index_of_coincidence=index_of_coincidence(cells),
            control=index_of_coincidence(pair_at(shuffled, split)),
        )
        if best is None or found.index_of_coincidence > best.index_of_coincidence:
            best = found

    if _accepted(best):
        return best
    if len(set(stream)) > MAX_SYMBOLS:
        return None  # two alphabets are a whole-message split form only
    # Strips: thirty-nine more candidates. Noise over ~1,000 cells sits near
    # 0.041 with a spread of about 0.001, so the best of 39 wrong strip
    # lengths stays far below MINIMUM_IC; the shuffle control still applies.
    strips: Seriation | None = None
    for period in STRIP_PERIODS:
        if 2 * period >= len(stream):
            break
        cells = unstrip(stream, period)
        found = Seriation(
            split=2 * period,
            cells=tuple(cells),
            index_of_coincidence=index_of_coincidence(cells),
            control=index_of_coincidence(unstrip(shuffled, period)),
            period=period,
        )
        if strips is None or found.index_of_coincidence > strips.index_of_coincidence:
            strips = found
    return strips if _accepted(strips) else None


def _accepted(best: Seriation | None) -> bool:
    """The bars every finding must clear, whole-message or strips."""
    if best is None:
        return False
    if best.index_of_coincidence < MINIMUM_IC or best.gap < MINIMUM_GAP:
        return False
    if len(set(best.cells)) < MINIMUM_CELLS:
        # A high index of coincidence is also what a COLLAPSE looks like. See
        # MINIMUM_CELLS: this exact case was produced by a control and scored
        # higher than any real finding here.
        return False
    # More cells than there are letters to name them with: a 6x6 square
    # carrying digits can do that, a letters-only plaintext cannot.
    return len(set(best.cells)) <= len(_CELL_LETTERS)


def _labels_fit(stream: str) -> bool:
    """True when the symbols could be the labels of a split square.

    One alphabet of two to :data:`MAX_SYMBOLS` labels is the usual form. The
    other is two alphabets, one per half: 2024 7B wrote its rows as ``a``-``e``
    and its columns as ``1``-``5``, ten symbols in all, and the eight-symbol
    limit refused it before the split was looked at. Two alphabets are only
    accepted when they are disjoint and each one keeps to its own half of the
    message, give or take :data:`SLACK`, so a stream that merely mixes ten
    symbols is still refused here.
    """
    alphabet = set(stream)
    if 2 <= len(alphabet) <= MAX_SYMBOLS:
        return True
    if len(alphabet) > 2 * MAX_SYMBOLS:
        return False
    middle = len(stream) // 2
    first = set(stream[:middle - SLACK])
    second = set(stream[middle + SLACK:])
    return (bool(first) and bool(second) and not first & second
            and 2 <= len(first) <= MAX_SYMBOLS
            and 2 <= len(second) <= MAX_SYMBOLS
            and first | second == alphabet)


def solve(source, *, scorer=None, top: int = 5, seed: int | None = None,
          time_budget: float | None = None, **options):
    """Read a split-coordinate Polybius message, or return nothing.

    ``time_budget`` is accepted and handed to the substitution climb
    underneath. Refusing it outright is what once got a whole stage silently
    dropped from the pipeline, because every real run sets a clock and none of
    the tests did.
    """
    from . import substitution
    from .candidates import Candidate, CandidateSet
    from .scoring import annotate, default_scorer

    raw = source if isinstance(source, str) else getattr(source, "symbols", "")
    found = CandidateSet()
    seriation = detect(raw)
    if seriation is None:
        return found

    cells = sorted(set(seriation.cells))
    label = {cell: _CELL_LETTERS[i] for i, cell in enumerate(cells)}
    relabelled = "".join(label[cell] for cell in seriation.cells)

    engine = scorer if scorer is not None else default_scorer()
    inner = substitution.solve(
        relabelled, scorer=engine, top=top, seed=seed,
        **({"time_budget": time_budget} if time_budget else {}))

    for candidate in inner.ranked()[:top]:
        square = _square_from(seriation.cells, candidate.plaintext)
        diagnostics = dict(candidate.diagnostics)
        diagnostics.update({
            "split": seriation.split,
            "strip_period": seriation.period,
            "cell_index_of_coincidence": round(
                seriation.index_of_coincidence, 5),
            "cell_control": round(seriation.control, 5),
            "cell_gap": round(seriation.gap, 5),
            "cells_seen": len(cells),
        })
        annotate(diagnostics, candidate.plaintext, engine)
        where = (f"coordinates written in strips of {seriation.period} "
                 f"(rows of {seriation.period} letters, then their columns)"
                 if seriation.period else
                 f"second coordinates start at symbol {seriation.split}")
        found.add(Candidate(
            method=METHOD_STRIPS if seriation.period else METHOD,
            key=f"{where}; square={_render(square, seriation.cells)}",
            score=candidate.score,
            plaintext=candidate.plaintext,
            diagnostics=diagnostics,
        ))
    return found


def _square_from(cells, plaintext: str) -> dict:
    """The square implied by a cell stream and its reading."""
    square: dict = {}
    for cell, letter in zip(cells, plaintext):
        square.setdefault(cell, letter)
    return square


def _render(square: dict, cells) -> str:
    """The whole grid in cell order, a cell the message never used as a dot.

    Never closed up. A square printed short reads at the wrong coordinates
    from the hole onward, which is a key that cannot be checked by hand
    wearing the costume of one that can. The grid is built from the symbol
    alphabet, not from the cells that happened to occur, so an unused cell
    still takes up its place.
    """
    rows = sorted({cell[0] for cell in cells})
    columns = sorted({cell[1] for cell in cells})
    return "".join(square.get(row + column, ".")
                   for row in rows for column in columns)
