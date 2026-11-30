"""J and Q are both rare, and the n-gram score cannot tell them apart.

Three archive challenges came back `strong` with the two swapped: 2016 3A
(QAMELIA, EARTHJUAKES, JUESTIONS, 99.3%), 2017 1A and 2017 2A (QODIE for JODIE,
99.8% and 99.7%). In context the scorer preferred the wrong reading in all
three, by 2 to 5 points over the whole message, and the word list cannot help
with names. English can: a Q is followed by a U.
"""

from __future__ import annotations

import string
import unittest

from cipher_tool import substitution
from cipher_tool.scoring import default_scorer

TEXT = (
    "JODIEASKEDTHEQUESTIONTWICEBUTNOBODYINTHEROOMWOULDANSWERHERJAMESSAID"
    "THATTHEQUEENHADLEFTQUICKLYAFTERTHEEARTHQUAKEANDTHATJODIEWASTOWAITFOR"
    "THEREPLYQUIETLYTHEREISNOTHINGMORETOSAYUNTILTHEINQUIRYISOVER"
)


def identity() -> dict[str, str]:
    return {c: c for c in string.ascii_uppercase}


def swapped(mapping: dict[str, str], a: str, b: str) -> dict[str, str]:
    out = dict(mapping)
    for cipher, plain in mapping.items():
        if plain == a:
            out[cipher] = b
        elif plain == b:
            out[cipher] = a
    return out


class TestQNeedsU(unittest.TestCase):

    def setUp(self) -> None:
        self.engine = default_scorer()

    def settle(self, mapping, text=TEXT):
        return substitution.settle_q(mapping, text, self.engine)

    def test_a_j_q_swap_is_undone(self) -> None:
        mapping, partner = self.settle(swapped(identity(), "J", "Q"))
        self.assertEqual(partner, "J")
        self.assertEqual(mapping, identity())

    def test_a_q_z_swap_is_undone(self) -> None:
        # Needs Zs in the message: with none, the swap leaves no bare Q.
        text = TEXT + "THEPRIZEWASAMAZINGANDTHEZEBRAWASLAZY"
        mapping, partner = self.settle(swapped(identity(), "Q", "Z"), text)
        self.assertEqual(partner, "Z")
        self.assertEqual(mapping, identity())

    def test_a_correct_key_is_left_alone(self) -> None:
        mapping, partner = self.settle(identity())
        self.assertIsNone(partner)
        self.assertEqual(mapping, identity())

    def test_a_message_with_no_q_at_all_is_left_alone(self) -> None:
        text = TEXT.replace("Q", "")
        mapping, partner = self.settle(identity(), text)
        self.assertIsNone(partner)

    def test_a_name_read_with_q_and_no_q_words_is_fixed(self) -> None:
        # 2017 1A: the only Qs in the reading are the name, and there is no J.
        text = "".join(c for c in TEXT if c != "Q")
        mapping, partner = self.settle(swapped(identity(), "J", "Q"), text)
        self.assertEqual(partner, "J")

    def test_a_real_q_without_u_is_not_traded_for_worse_words(self) -> None:
        # IRAQ is a word; IRAJ is not. Fewer bare Qs must not cost words.
        text = "THEYFLEWTOIRAQANDTHENBACKTOIRAQAGAINTHENEXTWEEK" * 3
        mapping, partner = self.settle(identity(), text)
        if partner is not None:
            plain = "".join(mapping[c] for c in text)
            self.assertGreaterEqual(self.engine.word_coverage(plain),
                                    self.engine.word_coverage(text))

    def test_the_solver_reports_the_swap(self) -> None:
        # End to end through solve: whatever the climb lands on, the reading
        # it returns never has more bare Qs than the true text.
        cipher = substitution.encrypt(TEXT * 3, "QWERTYUIOPASDFGHJKLZXCVBNM")
        best = substitution.solve(cipher, seed=1, top=1).best()
        bare = sum(1 for i, c in enumerate(best.plaintext)
                   if c == "Q" and best.plaintext[i + 1:i + 2] != "U")
        self.assertEqual(bare, 0)


if __name__ == "__main__":
    unittest.main()
