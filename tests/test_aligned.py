"""A substitution under a periodic shift: line the columns up, then substitute.

2017 challenge 6B: at period 15 every column is the SAME substitution of the
plaintext (an affine one, c = 7p + b) with its own shift. Vigenere assumes the
plain alphabet is in order and came back `weak`; the substitution climber sees
fifteen alphabets at once. Shifting each column back by its offset against the
others turns the message into one monoalphabetic substitution, which the
existing climber reads.
"""

from __future__ import annotations

import random
import unittest

from cipher_tool import aligned, auto
from cipher_tool.normalize import letters_only
from cipher_tool.scoring import corpus_files

A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def prose(n: int) -> str:
    return letters_only(corpus_files()[0].read_text(encoding="utf-8"))[:n]


def encipher(text: str, alphabet: str, shifts: list[int]) -> str:
    """Substitute with *alphabet*, then add a periodic shift."""
    out = []
    for i, ch in enumerate(text):
        c = A.index(alphabet[A.index(ch)])
        out.append(A[(c + shifts[i % len(shifts)]) % 26])
    return "".join(out)


AFFINE = "".join(A[(7 * i + 3) % 26] for i in range(26))
KEYED = "QUAGMIRESTOLDBCFHJKNPVWXYZ"


class TestDetect(unittest.TestCase):

    def test_the_period_is_found(self) -> None:
        rng = random.Random(1)
        shifts = [rng.randrange(26) for _ in range(15)]
        found = aligned.detect(encipher(prose(2200), AFFINE, shifts))
        self.assertIsNotNone(found)
        self.assertEqual(found.period, 15)

    def test_english_is_refused(self) -> None:
        self.assertIsNone(aligned.detect(prose(2200)))

    def test_a_plain_vigenere_is_left_to_its_own_stage(self) -> None:
        # 2017 6A and 2023 8A: a period-4 Vigenere aligns too, and the
        # substitution climb's 99.5% reading outranked the exact Vigenere one.
        rng = random.Random(4)
        shifts = [rng.randrange(26) for _ in range(4)]
        self.assertIsNone(aligned.detect(encipher(prose(2200), A, shifts)))

    def test_noise_is_refused(self) -> None:
        rng = random.Random(4)
        self.assertIsNone(aligned.detect("".join(rng.choice(A) for _ in range(2200))))


class TestSolve(unittest.TestCase):

    def check(self, alphabet: str, period: int, length: int = 2200) -> None:
        rng = random.Random(period)
        shifts = [rng.randrange(26) for _ in range(period)]
        text = prose(length)
        best = aligned.solve(encipher(text, alphabet, shifts), seed=1).best()
        self.assertIsNotNone(best)
        self.assertEqual(best.plaintext, text)
        self.assertEqual(best.confidence(), "strong")

    def test_an_affine_alphabet_at_period_15(self) -> None:
        self.check(AFFINE, 15)

    def test_a_keyword_alphabet_at_period_7(self) -> None:
        self.check(KEYED, 7)

    def test_the_pipeline_reads_it(self) -> None:
        rng = random.Random(15)
        shifts = [rng.randrange(26) for _ in range(15)]
        text = prose(2200)
        cipher = encipher(text, AFFINE, shifts)
        best = auto.auto_solve(cipher, effort="normal", seed=1).candidates.best()
        self.assertEqual(best.plaintext, text)
        self.assertEqual(best.method, aligned.METHOD)


if __name__ == "__main__":
    unittest.main()
