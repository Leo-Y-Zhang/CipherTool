"""The non-prose block: exact edges, and the block put back in the answer.

2017 challenge 5A carries 1,500 letters of an enciphered black-and-white tile
frieze. The block finder works in windows of 100 letters, so it cut letters
900 to 2,400 when the frieze runs from about 880 to 2,450: 49 letters of tiles
stayed in the "prose", the reading fell to `promising`, and the published
decrypt (which includes the tiles, read with the same key) graded it 63%,
because the answer left the frieze out altogether.
"""

from __future__ import annotations

import unittest

from cipher_tool import auto, substitution
from cipher_tool.statistics import find_low_alphabet_block
from cipher_tool.normalize import letters_only
from cipher_tool.scoring import corpus_files

KEY = "QWERTYUIOPASDFGHJKLZXCVBNM"


def prose() -> str:
    return letters_only(corpus_files()[0].read_text(encoding="utf-8"))


def tiles(count: int) -> str:
    return ("WWWB" * (count // 4 + 1))[:count]


class TestEdges(unittest.TestCase):

    def test_the_edges_are_found_to_within_a_few_letters(self) -> None:
        text = prose()[:937] + tiles(1500) + prose()[937:1300]
        start, end = find_low_alphabet_block(text)
        self.assertLessEqual(abs(start - 937), 3)
        self.assertLessEqual(abs(end - 2437), 3)

    def test_aligned_edges_stay_where_they_are(self) -> None:
        text = prose()[:900] + tiles(1500) + prose()[900:1200]
        start, end = find_low_alphabet_block(text)
        self.assertLessEqual(abs(start - 900), 3)
        self.assertLessEqual(abs(end - 2400), 3)

    def test_ordinary_english_still_has_no_block(self) -> None:
        self.assertIsNone(find_low_alphabet_block(prose()[:2000]))


class TestTheFullReading(unittest.TestCase):

    def test_the_block_is_read_with_the_same_key(self) -> None:
        plain = prose()[:937] + tiles(1500) + prose()[937:1300]
        cipher = substitution.encrypt(plain, KEY)
        result = auto.auto_solve(cipher, effort="fast", seed=1)
        best = result.candidates.best()
        self.assertEqual(best.confidence(), "strong")
        self.assertEqual(best.diagnostics.get("full_plaintext"), plain)

    def test_without_a_block_there_is_no_full_reading(self) -> None:
        plain = prose()[:1300]
        cipher = substitution.encrypt(plain, KEY)
        best = auto.auto_solve(cipher, effort="fast", seed=1).candidates.best()
        self.assertEqual(best.plaintext, plain)
        self.assertNotIn("full_plaintext", best.diagnostics)


if __name__ == "__main__":
    unittest.main()
