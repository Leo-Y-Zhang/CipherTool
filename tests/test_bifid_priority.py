"""An odd-length 25-letter text gets the Bifid square search first.

2016 challenge 7B is a period-4 Bifid with a keyed square: 1,639 letters, no J,
index of coincidence 0.049. The unknown-square search reads it letter perfect
in 90 seconds at the pipeline's own settings, but at deep effort with 270
seconds the pipeline spent its time elsewhere and returned `weak`. Playfair
already gets the same treatment for its signature (even length, no J); an ODD
length rules Playfair and the other digraph ciphers out, which is what makes
this one safe.
"""

from __future__ import annotations

import unittest

from cipher_tool import auto, bifid, foursquare
from cipher_tool.normalize import letters_only, normalize
from cipher_tool.scoring import corpus_files
from cipher_tool.statistics import analyse

PLAIN = (
    "WEHAVEMADEADREADFULMISTAKEANDIHAVEBEENTOOSLOWTOADMITTHATTOMYSELFIHAVE"
    "HADAVISITFROMTHEWOMANFROMTHESYNDICATEANDICONFRONTEDHERABOUTTHESOURCE"
    "OFTHETEMPLATESSHECONFIRMEDMYWORSTFEARSANDNOWIWANTTOCRAWLAWAYANDHIDE"
    "WHATHAVEWEDONEOURSOFTWAREHASLEDTOSOMUCHSUFFERINGWHENITWASDESIGNEDTO"
    "DOTHEOPPOSITE"
)[:283]


def first(text: str) -> str:
    plan = auto.order_stages(auto.build_stages("deep", 5, 1), analyse(normalize(text)))
    return plan[0].name


class TestBifidPriority(unittest.TestCase):

    def cipher(self, text: str = PLAIN) -> str:
        return bifid.encrypt(text, "LOIAGQTRUSBECFDVYWZXHNKPM", period=4)

    def test_an_odd_length_bifid_goes_first(self) -> None:
        text = self.cipher()
        self.assertEqual(len(text) % 2, 1)
        self.assertEqual(len(set(text)), 25)
        self.assertEqual(first(text), "Bifid (unknown square)")

    def test_it_is_given_a_real_share(self) -> None:
        plan = auto.order_stages(auto.build_stages("deep", 5, 1),
                                 analyse(normalize(self.cipher())))
        others = sum(stage.weight for stage in plan[1:])
        self.assertGreater(plan[0].weight, others)

    def test_an_even_length_text_is_left_to_the_playfair_rule(self) -> None:
        self.assertNotEqual(first(self.cipher(PLAIN + "A")),
                            "Bifid (unknown square)")

    def test_english_letter_statistics_are_left_alone(self) -> None:
        # Odd length and 25 letters, but the index of coincidence is
        # English, not fractionated: a substitution would look like this.
        prose = letters_only(corpus_files()[0].read_text(encoding="utf-8"))
        text = prose.replace("J", "")[:5001]
        self.assertEqual(len(set(text)), 25)
        self.assertNotEqual(first(text), "Bifid (unknown square)")



class TestFoursquarePriority(unittest.TestCase):
    """2023 10B (a chapter 10 B) is a Four-square of 4,348 letters. Its share
    of a deep run is about 16 s: enough on an idle laptop, and twice `weak`
    in a regression run beside five other jobs. Its own shape test (even
    length, all 25 letters, a doubled pair, which Playfair never makes) is
    the signature, with a fractionated index of coincidence."""

    def test_a_foursquare_goes_first(self) -> None:
        prose = letters_only(corpus_files()[0].read_text(encoding="utf-8"))
        text = foursquare.encrypt(prose[:4000], "EXAMPLE", "KEYWORD")
        plan = auto.order_stages(auto.build_stages("deep", 5, 1),
                                 analyse(normalize(text)))
        self.assertEqual(plan[0].name, "Four-square")
        others = sum(stage.weight for stage in plan[1:])
        self.assertGreaterEqual(plan[0].weight, others / 2)

    def test_a_playfair_shape_is_not_moved(self) -> None:
        # Even, 25 letters, but no doubled pair: the Playfair rule's case.
        self.assertNotEqual(first(self.playfair_like()), "Four-square")

    def playfair_like(self) -> str:
        prose = letters_only(corpus_files()[0].read_text(encoding="utf-8"))
        text = foursquare.encrypt(prose[:4000], "EXAMPLE", "KEYWORD")
        pairs = [text[i:i + 2] for i in range(0, len(text), 2)]
        return "".join(p for p in pairs if p[0] != p[1])


if __name__ == "__main__":
    unittest.main()
