"""A block permutation over a message written backwards.

2016 challenge 4B reversed its message and then shuffled every block of 25
letters the same way. The length is a multiple of 25, so a key exists that
reads every block FORWARDS -- and the solver found it. Each block was right;
the blocks ran from the end of the letter to its start. The pipeline called
that `strong` and the release runner's answer check passed it, because every
block is fluent English. Graded against the published decrypt it was 3.6%.

Only the 32 joins between blocks are wrong in that reading, so the evidence
is small but it is all on one side: reversing the block order gained 0.071
per letter on 2016 4B, and LOST 0.07 to 0.41 on every correctly ordered
archive decrypt it was tried on.
"""

from __future__ import annotations

import unittest

from cipher_tool import auto, permutation
from cipher_tool.candidates import Candidate, CandidateSet
from cipher_tool.scoring import annotate, default_scorer

PROSE = (
    "THEREPORTARRIVEDONTUESDAYMORNINGANDITWASNOTWHATANYOFUSHADEXPECTED"
    "THESHIPHADLEFTTHEHARBOURTWODAYSEARLYWITHOUTITSCARGOANDTHECAPTAIN"
    "HADTOLDNOBODYWHEREHEWASGOINGTHECLERKATTHEPORTOFFICESAIDTHATHEHAD"
    "SEENTWOMENCARRYINGALONGWOODENBOXONTOTHEDECKLATEONSUNDAYNIGHTBUT"
    "HECOULDNOTSAYWHATWASINSIDEITORWHOTHEMENWEREIASKEDHIMTOWRITEDOWN"
    "EVERYTHINGHECOULDREMEMBERABOUTTHEIRFACESANDTHEIRCLOTHESANDHEDID"
    "SOWITHGREATCAREWHICHISMORETHANICANSAYFORTHEPOLICEINSPECTORWHO"
    "ARRIVEDANHOURLATEANDLEFTAFTERTENMINUTESWITHOUTTAKINGANYNOTESAT"
    "ALLTOMORROWIWILLTRAVELTOTHENEXTTOWNALONGTHECOASTWHERETHESHIPIS"
    "SAIDTOHAVESTOPPEDFORWATERANDIHOPETOFINDSOMEONEWHOSAWITARRIVEIF"
    "THEBOXWASTAKENASHORETHERESOMEBODYWILLHAVENOTICEDITBECAUSETHEQUAY"
    "THEREISSMALLANDEVERYFISHERMANKNOWSEVERYOTHERBOATBYSIGHTWRITETO"
)
TEXT = PROSE[: len(PROSE) // 8 * 8]
KEY = (3, 7, 1, 5, 0, 6, 2, 4)


def reverse_blocks(text: str, size: int) -> str:
    blocks = [text[i:i + size] for i in range(0, len(text), size)]
    return "".join(blocks[::-1])


class TestTheHelper(unittest.TestCase):

    def setUp(self) -> None:
        self.engine = default_scorer()

    def candidate(self, plaintext: str, size: int = 8) -> Candidate:
        diagnostics = {"period": size, "blocks": len(plaintext) // size,
                       "ragged_tail": len(plaintext) % size}
        annotate(diagnostics, plaintext, self.engine)
        return Candidate(method=permutation.METHOD, key="k", plaintext=plaintext,
                         score=self.engine.score(plaintext),
                         diagnostics=diagnostics)

    def test_blocks_running_backwards_are_put_back_in_order(self) -> None:
        found = CandidateSet()
        found.add(self.candidate(reverse_blocks(TEXT, 8)))
        auto._add_block_order_readings(found, self.engine)
        self.assertEqual(found.best().plaintext, TEXT)
        self.assertIn("blocks in reverse order", found.best().method)

    def test_blocks_already_in_order_are_left_alone(self) -> None:
        found = CandidateSet()
        found.add(self.candidate(TEXT))
        auto._add_block_order_readings(found, self.engine)
        self.assertEqual(len(found), 1)
        self.assertEqual(found.best().plaintext, TEXT)

    def test_a_ragged_tail_is_not_reordered(self) -> None:
        # With a short last block the reversed order is not a reading the
        # key could have produced, so it is not offered.
        text = reverse_blocks(TEXT, 8) + "ABC"
        found = CandidateSet()
        found.add(self.candidate(text))
        auto._add_block_order_readings(found, self.engine)
        self.assertEqual(len(found), 1)

    def test_other_methods_are_not_touched(self) -> None:
        found = CandidateSet()
        other = self.candidate(reverse_blocks(TEXT, 8))
        other.method = "Vigenere"
        found.add(other)
        auto._add_block_order_readings(found, self.engine)
        self.assertEqual(len(found), 1)


class TestThePipeline(unittest.TestCase):

    def test_a_reversed_message_under_a_block_permutation_is_read_in_order(self) -> None:
        cipher = permutation.encrypt(TEXT[::-1], KEY)
        best = auto.auto_solve(cipher, effort="fast", seed=1).candidates.best()
        self.assertEqual(best.plaintext, TEXT)
        self.assertEqual(best.confidence(), "strong")

    def test_an_ordinary_block_permutation_is_unchanged(self) -> None:
        cipher = permutation.encrypt(TEXT, KEY)
        best = auto.auto_solve(cipher, effort="fast", seed=1).candidates.best()
        self.assertEqual(best.plaintext, TEXT)
        self.assertNotIn("reverse order", best.method)


if __name__ == "__main__":
    unittest.main()
