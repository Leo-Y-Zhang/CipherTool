"""A `strong` label needs more evidence than the search had keys.

Nonsense put through the pipeline used to come back `strong`: sixty Es read as
TMENTMENTMENT under a four-letter Vigenere key, and three of four random
eight-letter texts read as things like HEATNOTS. A search with more keys than
the text has evidence always finds something fluent. These tests fix the
measure that stops it, and check that short true answers keep their label.
"""

from __future__ import annotations

import math
import random
import unittest

from cipher_tool import caesar, columnar, vigenere
from cipher_tool.auto import auto_solve
from cipher_tool.candidates import Candidate, render_candidate
from cipher_tool.scoring import (
    annotate,
    default_scorer,
    log10_assignments,
    log10_orders,
)

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

#: Plaintext for the true cases; not taken from the training corpus.
MESSAGE = ("MEETMEBEHINDTHEOLDCHURCHATNINETONIGHTANDBRINGTHELETTERSWITHYOU"
           "DONOTTELLANYONEWHEREYOUAREGOING")


def labelled(plaintext: str, key_space: float, **extra) -> Candidate:
    """A candidate annotated as if a search of 10**key_space keys found it."""
    scorer = default_scorer()
    diagnostics = annotate({"key_space_log10": key_space, **extra},
                           plaintext, scorer)
    return Candidate(method="test", key="test", score=scorer.score(plaintext),
                     plaintext=plaintext, diagnostics=diagnostics)


class TestTheMeasure(unittest.TestCase):
    def test_counts_of_keys(self) -> None:
        self.assertAlmostEqual(log10_orders(8), math.log10(40320))
        self.assertAlmostEqual(log10_assignments(2), math.log10(26 * 25))
        self.assertAlmostEqual(log10_assignments(26), log10_orders(26))
        # More symbols than letters is not a one-to-one key: any letter each.
        self.assertAlmostEqual(log10_assignments(30), 30 * math.log10(26))

    def test_a_short_text_cannot_settle_a_long_key(self) -> None:
        # Eight letters under a four-letter key: 456,976 keys, and a random
        # text of eight letters yields a reading this fluent under some key.
        reading = labelled("HEATNOTS", 4 * math.log10(26))
        self.assertGreater(reading.diagnostics["chance_log10"], -2)
        self.assertEqual(reading.confidence(), "promising")

    def test_the_same_text_with_no_choice_of_key_is_strong(self) -> None:
        self.assertEqual(labelled("HEATNOTS", 0.0).confidence(), "strong")

    def test_repetition_is_not_counted_as_new_evidence(self) -> None:
        # Sixty letters, but only one word of news. Read as sixty letters this
        # beats any four-letter key; read as what it is, it does not.
        reading = labelled("TMEN" * 15, 4 * math.log10(26))
        self.assertEqual(reading.confidence(), "promising")

    def test_a_rearrangement_is_judged_against_its_own_letters(self) -> None:
        # Eight letters in 8! orders make several fluent words. The letters
        # were English before the search began, so they are no evidence.
        reading = labelled("ONESMORE", log10_orders(8), rearranged=True)
        self.assertNotEqual(reading.confidence(), "strong")
        full = labelled(MESSAGE, log10_orders(8), rearranged=True)
        self.assertEqual(full.confidence(), "strong")

    def test_it_only_ever_lowers_a_label(self) -> None:
        gibberish = labelled("XQZJKVWPXQZJKVWPLKJHQWZX", 0.0)
        self.assertEqual(gibberish.confidence(), "unlikely")

    def test_the_report_says_why(self) -> None:
        held = render_candidate(labelled("HEATNOTS", 4 * math.log10(26)))
        self.assertIn("too short", held)
        clear = render_candidate(labelled(MESSAGE, 4 * math.log10(26)))
        self.assertIn("1 in 10^", clear)
        self.assertNotIn("too short", clear)


class TestNonsenseThroughThePipeline(unittest.TestCase):
    def test_nonsense_with_a_pattern_is_not_strong(self) -> None:
        for text in ("E" * 60, "AB" * 30, "ABCDE" * 12, ALPHABET * 3):
            with self.subTest(text=text[:12]):
                result = auto_solve(text, effort="fast", seed=1)
                for candidate in result.candidates.ranked():
                    self.assertNotEqual(
                        candidate.confidence(), "strong",
                        f"{candidate.method} {candidate.key}: "
                        f"{candidate.plaintext[:40]}")

    def test_random_letters_are_not_strong(self) -> None:
        rng = random.Random(1008)
        wrong = []
        for _ in range(12):
            text = "".join(rng.choice(ALPHABET) for _ in range(8))
            best = auto_solve(text, effort="fast", seed=1).candidates.best()
            if best is not None and best.confidence() == "strong":
                wrong.append((text, best.method, best.key, best.plaintext))
        self.assertEqual(wrong, [])


class TestTrueAnswersKeepTheirLabel(unittest.TestCase):
    def assert_strong(self, ciphertext: str, plaintext: str) -> None:
        best = auto_solve(ciphertext, effort="fast", seed=1).candidates.best()
        self.assertIsNotNone(best)
        self.assertEqual(best.plaintext, plaintext)
        self.assertEqual(best.confidence(), "strong")

    def test_twelve_letters_of_caesar(self) -> None:
        self.assert_strong(caesar.encrypt("ATTACKATDAWN", 3), "ATTACKATDAWN")

    def test_a_short_vigenere(self) -> None:
        self.assert_strong(vigenere.encrypt(MESSAGE, "LEMON"), MESSAGE)

    def test_a_short_columnar(self) -> None:
        self.assert_strong(columnar.encrypt(MESSAGE, (2, 0, 1, 4, 3)),
                           MESSAGE)


class TestEverySearchSaysHowManyKeysItHad(unittest.TestCase):
    def test_every_candidate_of_the_pipeline_carries_a_key_space(self) -> None:
        # A new solver that forgets this has no guard against its own freedom.
        silent = set()
        for text in (vigenere.encrypt(MESSAGE * 3, "LEMON"),
                     " ".join(str(11 + (7 * i * i) % 55) for i in range(90))):
            result = auto_solve(text, effort="fast", seed=1)
            for candidate in result.candidates.ranked():
                if candidate.diagnostics.get("not_encryption"):
                    continue
                if "key_space_log10" not in candidate.diagnostics:
                    silent.add(candidate.method)
        self.assertEqual(silent, set())


if __name__ == "__main__":
    unittest.main()
