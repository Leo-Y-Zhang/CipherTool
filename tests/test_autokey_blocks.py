"""Autokey restarted in blocks, with every word written backwards.

2017 challenge 8B: each letter keyed by the plaintext letter before it, the
chain restarted every 12 letters with primer A, and each word of the result
reversed. Word lengths survive, so repeated words mostly repeat their cipher
except near one end, and neither the autokey stage nor any periodic test
reads it.
"""

from __future__ import annotations

import re
import unittest

from cipher_tool import autokey_blocks
from cipher_tool.auto import auto_solve
from cipher_tool.scoring import corpus_files

A = ord("A")


def sample_words(count: int) -> list[str]:
    text = corpus_files()[2].read_text(encoding="utf-8").upper()
    return re.findall(r"[A-Z]+", text)[:count]


def encode(words: list[str], block: int, primer: str, reverse: bool,
           beaufort: bool = False) -> str:
    plain = [ord(c) - A for c in "".join(words)]
    out = []
    for i, p in enumerate(plain):
        key = ord(primer) - A if i % block == 0 else plain[i - 1]
        out.append((key - p) % 26 if beaufort else (p + key) % 26)
    letters = "".join(chr(v + A) for v in out)
    cipher, at = [], 0
    for word in words:
        piece = letters[at:at + len(word)]
        at += len(word)
        cipher.append(piece[::-1] if reverse else piece)
    return " ".join(cipher)


class TestSolve(unittest.TestCase):
    def check(self, block: int, primer: str, reverse: bool,
              beaufort: bool = False) -> None:
        words = sample_words(700)
        text = encode(words, block, primer, reverse, beaufort)
        best = autokey_blocks.solve(text).best()
        self.assertIsNotNone(best)
        self.assertEqual(best.plaintext, "".join(words))
        self.assertEqual(best.display.split(), words)
        self.assertEqual(best.diagnostics["block"], block)
        self.assertEqual(best.diagnostics["words_reversed"], reverse)

    def test_2017_8b_shape(self) -> None:
        self.check(12, "A", reverse=True)

    def test_other_block_and_primer(self) -> None:
        self.check(7, "K", reverse=False)

    def test_beaufort_form(self) -> None:
        self.check(15, "D", reverse=True, beaufort=True)

    def test_plain_english_is_not_claimed(self) -> None:
        found = autokey_blocks.solve(" ".join(sample_words(700)))
        for candidate in found.ranked():
            self.assertNotEqual(candidate.confidence(), "strong")

    def test_auto_solve_finds_it(self) -> None:
        words = sample_words(700)
        result = auto_solve(encode(words, 12, "A", reverse=True), seed=1,
                            max_time=90)
        best = result.candidates.best()
        self.assertEqual(best.plaintext, "".join(words))
        self.assertEqual(best.confidence(), "strong")


if __name__ == "__main__":
    unittest.main()
