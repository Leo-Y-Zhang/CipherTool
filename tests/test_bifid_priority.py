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

from cipher_tool import auto, bifid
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


if __name__ == "__main__":
    unittest.main()
