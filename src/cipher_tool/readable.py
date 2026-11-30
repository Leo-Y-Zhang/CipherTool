"""Turn a recovered plaintext into something a person can actually read.

Restores word spacing (from the scorer's segmentation, only when enough of
the text falls inside known words) and two certain capitals: the first
letter and the pronoun I. Everything else stays lower case, because the
learned alternatives were measured and were worse than nothing. A reading
only adds spaces and changes case: strip them and the plaintext comes back
letter for letter. Method and measurements: ALGORITHMS.md, "Readable output".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .normalize import letters_only

__all__ = [
    "SEGMENTATION_THRESHOLD",
    "Reading",
    "read_plaintext",
    "sentence_case",
    "wrap_words",
]


#: How much of a plaintext must fall inside recognised words before the spaced
#: version is worth showing. Below this the split invents word breaks that are
#: not there, which makes a correct decryption look wrong.
SEGMENTATION_THRESHOLD = 0.85


def sentence_case(pieces: Sequence[str]) -> str:
    """Join *pieces* into a lower-case sentence with the two safe capitals.

    The capitals are the opening letter and the pronoun ``I``; see the module
    docstring for the measurements that ruled out every other rule tried.
    """
    words: list[str] = []
    for index, piece in enumerate(pieces):
        if not piece:
            continue
        if piece.upper() == "I":
            # The one single letter English always capitalises, wherever it
            # sits. Checked before the opening-letter rule so a message that
            # begins "I AM WRITING" is not capitalised twice over.
            words.append("I")
            continue
        word = piece.lower()
        if index == 0:
            word = word[:1].upper() + word[1:]
        words.append(word)
    return " ".join(words)


def wrap_words(text: str, width: int) -> list[str]:
    """Wrap on spaces only, so a copied line never splits a word.

    A piece longer than *width* is emitted on a line of its own and left
    intact: an unexplained run is the part of the reading a person most needs
    to see whole, and breaking it would hide that it was one run.
    """
    if not text:
        return []
    if width <= 0:
        return [text]
    lines: list[str] = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


@dataclass(frozen=True)
class Reading:
    """A plaintext with the spaces and the case put back, plus how far to trust it.

    Attributes:
        text:
            The reading itself: words separated by single spaces, lower case
            but for the opening letter and any standalone ``I``.
        pieces:
            The word split the reading was built from, upper case, exactly as
            the segmenter returned it.
        coverage:
            Fraction of LETTERS falling inside words the lexicon holds.
        trustworthy:
            Whether the split is worth showing at all. Compare *coverage*
            against :data:`SEGMENTATION_THRESHOLD`.
        submission_safe:
            Whether EVERY piece is a word the lexicon holds -- a far stricter
            bar than *trustworthy*, and the one to use before putting a
            reading anywhere it might be pasted as an answer. Coverage counts
            letters and so cannot see a word cut in half: every fragment of
            ``CH A RLES`` is inside something, which is how a real message
            scored 0.889 while 43 of its 670 tokens were not words at all.
    """

    text: str
    pieces: tuple[str, ...]
    coverage: float
    trustworthy: bool
    submission_safe: bool

    def wrapped(self, width: int) -> list[str]:
        """The reading broken into lines of at most *width*, never mid-word."""
        return wrap_words(self.text, width)

    def __bool__(self) -> bool:
        return bool(self.text)


def read_plaintext(text: str, *, scorer: Any | None = None) -> Reading:
    """Space and case *text* for a human reader.

    *text* may be anything -- raw plaintext, five-letter groups, an already
    spaced sentence. It is reduced to letters first, so callers never have to
    normalise on our behalf and a reading of a reading is the same reading.

    Pass *scorer* when one is already built; otherwise the shared default is
    used. Nothing here is expensive except building a scorer from scratch.
    """
    if scorer is None:  # imported lazily: scoring builds a language model
        from .scoring import default_scorer

        scorer = default_scorer()

    letters = letters_only(text)
    if not letters:
        return Reading("", (), 0.0, False, False)

    pieces = tuple(scorer.segment(letters))
    if not pieces:
        return Reading("", (), 0.0, False, False)

    lexicon = scorer.lexicon
    total = sum(len(piece) for piece in pieces)
    known = sum(len(piece) for piece in pieces if piece in lexicon)
    coverage = known / total if total else 0.0

    return Reading(
        text=sentence_case(pieces),
        pieces=pieces,
        coverage=coverage,
        trustworthy=coverage >= SEGMENTATION_THRESHOLD,
        submission_safe=all(piece in lexicon for piece in pieces),
    )
