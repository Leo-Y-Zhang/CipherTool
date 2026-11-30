"""The square climb's planned decrypt must equal bifid.decrypt exactly.

The climb decrypts the whole message at every step, and decrypting cost
about 1.0 ms of each 1.4 ms step on 1,639 letters (2016 7B). Bifid's
decryption is a fixed rearrangement of the ciphertext's coordinates, so it is
planned once per period and each step is table lookups. These tests hold the
planned version to the reference one on random squares, periods and lengths,
including a short last block.
"""

from __future__ import annotations

import random
import unittest

from cipher_tool import bifid
from cipher_tool.polybius import PolybiusSquare


class TestPlannedDecrypt(unittest.TestCase):

    def test_it_matches_the_reference_everywhere(self) -> None:
        rng = random.Random(3)
        alphabet = list(bifid.SQUARE_ALPHABET)
        for trial in range(60):
            rng.shuffle(alphabet)
            cells = "".join(alphabet)
            length = rng.randrange(20, 400)
            period = rng.choice([2, 3, 4, 5, 7, 8, 11, 15, 20, length + 5])
            text = "".join(rng.choice(bifid.SQUARE_ALPHABET) for _ in range(length))
            plan = bifid._decrypt_plan(text, period)
            self.assertEqual(bifid._planned_decrypt(plan, cells),
                             bifid.decrypt(text, PolybiusSquare(cells), period),
                             (trial, length, period))

    def test_a_letter_outside_the_square_has_no_plan(self) -> None:
        self.assertIsNone(bifid._decrypt_plan("ABCJDE" * 10, 4))


if __name__ == "__main__":
    unittest.main()
