"""Bit-plane word codes: each word written one bit position at a time.

2016 challenge 8B gave every letter a five-bit code, then wrote each word as
five runs of 0s and 1s -- the first bit of every letter in the word, then the
second bit of every letter, and so on -- closing each run with a 2. Cut into
the fives it was printed in, it looks like a ternary stream with 135
different groups, so the fixed-code, Trifid and homophonic routes all failed.

Recognition is exact and costs nothing: every run of a word has the same
length, and a stream of random marks breaks that within a few words. Once the
runs are read back, each word is a list of letter codes, which is a
substitution with the word breaks intact.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from . import substitution
from .candidates import Candidate, CandidateSet
from .normalize import NormalizedText
from .scoring import EnglishScorer

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WIDTHS = range(3, 9)
MIN_WORDS = 20


@dataclass(frozen=True)
class Layout:
    end: str
    width: int
    words: tuple[tuple[str, ...], ...]  # each word: one code per letter

    def as_text(self) -> tuple[str, dict[str, str]]:
        """Relabel the codes as letters, most frequent first; keep word breaks."""
        order = [c for c, _ in Counter(c for w in self.words for c in w).most_common()]
        label = dict(zip(order, ALPHABET))
        return " ".join("".join(label[c] for c in w) for w in self.words), label


def _stream(source: str | NormalizedText) -> str:
    raw = source.original if isinstance(source, NormalizedText) else source
    return "".join(raw.split())


def detect(source: str | NormalizedText) -> Layout | None:
    """The word layout, if the stream is written in bit-planes; else None."""
    stream = _stream(source)
    marks = set(stream)
    if len(marks) != 3 or len(stream) < 100:
        return None
    for end in sorted(marks):
        runs = stream.split(end)
        if runs[-1]:
            continue  # the last run must be closed too
        runs = runs[:-1]
        for width in WIDTHS:
            if len(runs) % width or len(runs) // width < MIN_WORDS:
                continue
            words = []
            for i in range(0, len(runs), width):
                planes = runs[i:i + width]
                size = len(planes[0])
                if not size or any(len(p) != size for p in planes):
                    break
                words.append(tuple("".join(p[k] for p in planes)
                                   for k in range(size)))
            else:
                if len({c for w in words for c in w}) <= len(ALPHABET):
                    return Layout(end, width, tuple(words))
    return None


def solve(source: str | NormalizedText, *, scorer: EnglishScorer | None = None,
          top: int = 5, seed: int | None = None,
          time_budget: float | None = 60.0) -> CandidateSet:
    """Read the planes back into letter codes and solve the substitution."""
    out = CandidateSet()
    layout = detect(source)
    if layout is None:
        return out
    text, label = layout.as_text()
    found = substitution.solve(text, scorer=scorer, top=top, seed=seed,
                               time_budget=time_budget)
    back = {letter: code for code, letter in label.items()}
    letters = text.replace(" ", "")
    for candidate in found.ranked()[:top]:
        book = {}
        for code_letter, plain in zip(letters, candidate.plaintext):
            book.setdefault(back[code_letter], plain)
        key = " ".join(f"{code}={plain}" for code, plain
                       in sorted(book.items(), key=lambda kv: kv[1]))
        out.add(Candidate(
            method=(f"Bit-plane word code ({layout.width} bits per letter, "
                    f"each plane closed by {layout.end!r}) + substitution"),
            key=key,
            score=candidate.score,
            plaintext=candidate.plaintext,
            diagnostics={**candidate.diagnostics, "reads": "symbols",
                         "code_width": layout.width,
                         "plane_end": layout.end,
                         "distinct_codes": len(label)},
            display=candidate.display,
        ))
    return out
