"""Bit-plane word codes: each word written one bit position at a time.

2016 challenge 8B gave every letter a five-bit code, then wrote each word
as five runs of 0s and 1s (bit 1 of every letter, bit 2 of every letter, and
so on), each run closed by a 2. Cut into groups of five it looks like a
ternary stream with 135 different groups, so nothing read it.
"""

from __future__ import annotations

import itertools
import random
import re
import unittest

from cipher_tool import bitplanes
from cipher_tool.auto import auto_solve
from cipher_tool.scoring import corpus_files


def sample_words(count: int) -> list[str]:
    text = corpus_files()[2].read_text(encoding="utf-8").upper()
    return re.findall(r"[A-Z]+", text)[:count]


def encode(words: list[str], seed: int, width: int = 5,
           bits: str = "01", end: str = "2") -> str:
    rng = random.Random(seed)
    codes = ["".join(c) for c in itertools.product(bits, repeat=width)]
    book = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", rng.sample(codes, 26)))
    stream = "".join(
        "".join("".join(book[ch][j] for ch in word) + end
                for j in range(width))
        for word in words)
    return " ".join(stream[i:i + 5] for i in range(0, len(stream), 5))


class TestDetect(unittest.TestCase):
    def test_reads_the_word_layout(self) -> None:
        words = sample_words(300)
        layout = bitplanes.detect(encode(words, seed=1))
        self.assertIsNotNone(layout)
        self.assertEqual(layout.width, 5)
        self.assertEqual(layout.end, "2")
        self.assertEqual([len(w) for w in layout.words], [len(w) for w in words])

    def test_any_mark_can_close_a_plane(self) -> None:
        words = sample_words(300)
        layout = bitplanes.detect(encode(words, seed=2, bits="12", end="0"))
        self.assertIsNotNone(layout)
        self.assertEqual(layout.end, "0")

    def test_refuses_random_ternary(self) -> None:
        rng = random.Random(5)
        noise = "".join(rng.choice("012") for _ in range(6000))
        self.assertIsNone(bitplanes.detect(noise))

    def test_refuses_letters(self) -> None:
        self.assertIsNone(bitplanes.detect(" ".join(sample_words(300))))


class TestSolve(unittest.TestCase):
    def test_recovers_the_words(self) -> None:
        words = sample_words(400)
        best = bitplanes.solve(encode(words, seed=3), seed=1).best()
        self.assertIsNotNone(best)
        self.assertEqual(best.plaintext, "".join(words))
        self.assertEqual(best.display.split(), words)

    def test_auto_solve_finds_it(self) -> None:
        words = sample_words(400)
        result = auto_solve(encode(words, seed=4), seed=1, max_time=60)
        best = result.candidates.best()
        self.assertEqual(best.plaintext, "".join(words))
        self.assertEqual(best.confidence(), "strong")
        self.assertIn("bit-plane", best.method.lower())


if __name__ == "__main__":
    unittest.main()
