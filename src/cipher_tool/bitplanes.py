"""Bit-plane word codes (2016 8B).

Each letter has a code of a few bits. Each word is written as one run per
bit -- bit 1 of every letter, then bit 2, ... -- each run closed by a third
mark. Every run in a word has the same length, which random marks never
manage, so recognition is exact. Read back, it is a substitution with the
word breaks kept.
"""

from __future__ import annotations

from collections import Counter

from . import substitution
from .candidates import Candidate, CandidateSet
from .normalize import NormalizedText

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def detect(source: str | NormalizedText):
    """(closing mark, bits per letter, words as lists of codes), or None."""
    raw = source.original if isinstance(source, NormalizedText) else source
    stream = "".join(raw.split())
    if len(set(stream)) != 3 or len(stream) < 100:
        return None
    for end in sorted(set(stream)):
        runs = stream.split(end)
        if runs.pop():
            continue  # the last run must be closed too
        for width in range(3, 9):
            if len(runs) % width or len(runs) < 20 * width:
                continue
            words = [runs[i:i + width] for i in range(0, len(runs), width)]
            if all(w[0] and len(set(map(len, w))) == 1 for w in words):
                codes = [["".join(bits) for bits in zip(*w)] for w in words]
                if len({c for w in codes for c in w}) <= 26:
                    return end, width, codes
    return None


def solve(source: str | NormalizedText, *, scorer=None, top: int = 5,
          seed: int | None = None, time_budget: float | None = 60.0) -> CandidateSet:
    """Read the runs back into letter codes and solve the substitution."""
    out = CandidateSet()
    found = detect(source)
    if found is None:
        return out
    end, width, words = found
    ranked = Counter(c for w in words for c in w).most_common()
    label = {code: ALPHABET[i] for i, (code, _) in enumerate(ranked)}
    codes = [c for w in words for c in w]
    text = " ".join("".join(label[c] for c in w) for w in words)
    for cand in substitution.solve(text, scorer=scorer, top=top, seed=seed,
                                   time_budget=time_budget).ranked()[:top]:
        book = dict(zip(codes, cand.plaintext))
        out.add(Candidate(
            method=(f"Bit-plane word code ({width} bits per letter, runs "
                    f"closed by {end!r}) + substitution"),
            key=" ".join(f"{c}={p}" for c, p in sorted(book.items(), key=lambda kv: kv[1])),
            score=cand.score, plaintext=cand.plaintext, display=cand.display,
            diagnostics={**cand.diagnostics, "reads": "symbols",
                         "code_width": width, "plane_end": end},
        ))
    return out
