"""A `strong` label needs more evidence than the search had keys.

Nonsense put through the pipeline used to come back `strong`: sixty Es read as
TMENTMENTMENT under a four-letter Vigenere key, and three of four random
eight-letter texts read as things like HEATNOTS. A search with more keys than
the text has evidence always finds something fluent. These tests fix the
measure that stops it, and check that short true answers keep their label.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from cipher_tool import affine, caesar, columnar, hill, vigenere
from cipher_tool.auto import auto_solve
from cipher_tool.candidates import Candidate, CandidateSet, render_candidate
from cipher_tool.scoring import (
    annotate,
    chance_log10,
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
        twice, often = (chance_log10(default_scorer(), "TMEN" * times, 0.0)
                        for times in (2, 15))
        self.assertGreaterEqual(often, twice)

    def test_one_key_and_random_letters(self) -> None:
        # The bound itself: evidence of 1 in 10 at most once in 10 texts, for
        # both kinds of noise. It rests on the model being a distribution.
        scorer, rng = default_scorer(), random.Random(1008)
        for noise in (None, [10 ** value for value in scorer._log1]):
            texts = ("".join(rng.choices(ALPHABET, noise, k=8))
                     for _ in range(4000))
            reached = sum(chance_log10(scorer, text, 0.0,
                                       rearranged=noise is not None) <= -1
                          for text in texts)
            self.assertLessEqual(reached, 400)
        table = scorer.table()
        for context in range(0, 26 ** 3, 101):
            self.assertLessEqual(sum(
                10 ** value for value in table[context * 26:context * 26 + 26]
            ), 1 + 1e-9)

    def test_what_a_returning_run_costs_the_bound(self) -> None:
        # However a text goes on in noise, the average factor on its evidence
        # is at most 1: that is what makes it a bound at every length. A run
        # that comes back has the factor 1 instead of its own, which can add
        # the chance of the letters that followed these three before, and no
        # more: one in 26 for a letter of the alphabet at random.
        scorer = default_scorer()
        for rearranged in (False, True):
            noise = ([10 ** value for value in scorer._log1] if rearranged
                     else [1 / 26] * 26)
            for start in ("MEETMEBYTHE", "QQQQQQ", "THETHETHE", "XQZJXQZJX"):
                with self.subTest(start=start, rearranged=rearranged):
                    before = chance_log10(scorer, start, 0.0,
                                          rearranged=rearranged)
                    average = sum(
                        chance * 10 ** (before - chance_log10(
                            scorer, start + letter, 0.0,
                            rearranged=rearranged))
                        for letter, chance in zip(ALPHABET, noise))
                    returning = {start[i + 3] for i in range(len(start) - 3)
                                 if start[i:i + 3] == start[-3:]}
                    self.assertLessEqual(average, 1 + 1e-9 + sum(
                        noise[ord(letter) - 65] for letter in returning))

    def test_a_message_sent_four_times_is_still_a_message(self) -> None:
        # Its rare runs come back with its common ones. Held against it every
        # time, they outweighed the evidence for a true reading.
        once, often = (chance_log10(default_scorer(), MESSAGE * times, 0.0)
                       for times in (1, 4))
        self.assertAlmostEqual(once, often, delta=5)
        self.assertLess(often, -20)

    def test_a_rearrangement_is_judged_against_its_own_letters(self) -> None:
        # Eight letters in 8! orders make several fluent words. The letters
        # were English before the search began, so they are no evidence.
        reading = labelled("ONESMORE", log10_orders(8), rearranged=True)
        self.assertNotEqual(reading.confidence(), "strong")
        full = labelled(MESSAGE, log10_orders(8), rearranged=True)
        self.assertEqual(full.confidence(), "strong")

    def test_a_line_of_true_text_settles_a_short_transposition(self) -> None:
        # The letters come with the ciphertext, so what a transposition has
        # to beat is the same letters in no order at all, and forty letters
        # in a real order beat that by many powers of ten.
        for start in (0, 10, 25):
            with self.subTest(start=start):
                reading = labelled(MESSAGE[start:start + 40],
                                   log10_orders(6), rearranged=True)
                self.assertEqual(reading.confidence(), "strong",
                                 reading.diagnostics["chance_log10"])

    def test_shuffled_english_does_not_settle_a_transposition(self) -> None:
        # The hardest noise for a transposition: real English letters, in an
        # order no key can put right. The best of all 120 orders of five
        # columns must stay above the limit.
        rng = random.Random(1008)
        accidents = 0
        for _ in range(200):
            start = rng.randrange(len(MESSAGE) - 12)
            letters = list(MESSAGE[start:start + 12])
            rng.shuffle(letters)
            text = "".join(letters)
            best = max((columnar.decrypt(text, order) for order in
                        itertools.permutations(range(5))),
                       key=default_scorer().score)
            accidents += chance_log10(default_scorer(), best, log10_orders(5),
                                      rearranged=True) <= -2
        self.assertEqual(accidents, 0)

    def test_it_only_ever_lowers_a_label(self) -> None:
        gibberish = labelled("XQZJKVWPXQZJKVWPLKJHQWZX", 0.0)
        self.assertEqual(gibberish.confidence(), "unlikely")

    def test_the_limit_is_one_in_a_thousand(self) -> None:
        for chance, label in ((-2.99, "promising"), (-3.01, "strong")):
            reading = labelled(MESSAGE, 0.0)
            reading.diagnostics["chance_log10"] = chance
            self.assertEqual(reading.confidence(), label, chance)

    def test_the_report_says_why(self) -> None:
        held = render_candidate(labelled("HEATNOTS", 4 * math.log10(26)))
        self.assertIn("in 8 random letters", held)
        clear = render_candidate(labelled(MESSAGE, 4 * math.log10(26)))
        self.assertIn("1 in 10^", clear)
        self.assertNotIn("can find a reading", clear)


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

    def test_shuffled_english_is_not_strong(self) -> None:
        # English letters in no order: 26 of 40 such texts were `strong`.
        rng = random.Random(1008)
        for _ in range(8):
            start = rng.randrange(len(MESSAGE) - 12)
            text = "".join(rng.sample(MESSAGE[start:start + 12], 12))
            for found in auto_solve(text, effort="fast",
                                    seed=1).candidates.ranked():
                self.assertNotEqual(found.confidence(), "strong",
                                    f"{text}: {found.method} {found.key} "
                                    f"{found.plaintext}")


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


class TestKeysAreChargedForInTheRanking(unittest.TestCase):
    """A bigger search must earn its place over a smaller one.

    A substitution climb can swap two rare letters of a Caesar message and
    score a hair better than the message itself, so BLACK came first as BLACJ,
    labelled `strong`, above the true reading.
    """

    def test_a_near_miss_from_a_bigger_search_ranks_below(self) -> None:
        true = Candidate("Caesar shift", "shift=3", -80.78, MESSAGE,
                         {"key_space_log10": math.log10(26),
                          "word_coverage": 0.9})
        near = Candidate("Substitution", "key=...", -80.69,
                         MESSAGE.replace("K", "J").replace("U", "V"),
                         {"key_space_log10": log10_assignments(22),
                          "word_coverage": 0.9})
        found = CandidateSet([near, true])
        self.assertIs(found.best(), true)
        self.assertGreater(found.score_gap(), 0.10)

    def test_the_charge_is_the_number_of_keys(self) -> None:
        # In the units of the score, so that a prior of one key in K is what
        # the ranking applies; a key somebody supplied costs nothing.
        self.assertAlmostEqual(
            Candidate("", "", -30.0, "A" * 20,
                      {"key_space_log10": 10.0}).charged_score, -2.0)
        self.assertAlmostEqual(
            Candidate("", "", -30.0, "A" * 20).charged_score, -1.5)

    def test_a_much_better_reading_still_wins_with_more_keys(self) -> None:
        wrong = Candidate("Caesar shift", "shift=9", -250.0, "Q" + MESSAGE[1:],
                          {"key_space_log10": math.log10(26)})
        right = Candidate("Substitution", "key=...", -80.0, MESSAGE,
                          {"key_space_log10": log10_assignments(22)})
        self.assertIs(CandidateSet([wrong, right]).best(), right)

    def test_a_caesar_message_is_read_letter_for_letter(self) -> None:
        text = (MESSAGE + "THECAPTAINHASALREADYBEGUNTOASKQUESTIONSANDIFEAR"
                "THATOURPLANWILLBEDISCOVEREDBEFORETHESHIPCANLEAVETHEHARBOUR"
                "ONTHURSDAY")
        for message in (text[:200], text[5:205]):
            with self.subTest(start=message[:8]):
                self.assertEqual(len(message), 200)
                best = auto_solve(caesar.encrypt(message, 3), effort="fast",
                                  seed=1).candidates.best()
                self.assertEqual(best.plaintext, message)
                self.assertEqual(best.method, "Caesar shift")


class TestEverySearchSaysHowManyKeysItHad(unittest.TestCase):
    def test_the_counts_are_right_for_every_candidate(self) -> None:
        # For every candidate, not only the last: a count taken from a list
        # that is still growing gave the first keys tried a smaller charge.
        cases = {
            "Caesar": (caesar.solve(MESSAGE), 26),
            "affine": (affine.solve(MESSAGE), 12 * 26),
            "Vigenere": (vigenere.solve(MESSAGE, key_length=5,
                                        brute_force_up_to=0), 26 ** 5),
            "columnar": (columnar.solve(MESSAGE, key_length=6),
                         math.factorial(6)),
            "Hill": (hill.solve(MESSAGE, size=2, sample_blocks=20), 157_248),
        }
        for name, (found, keys) in cases.items():
            with self.subTest(cipher=name):
                self.assertGreater(len(found), 0)
                for candidate in found:
                    self.assertAlmostEqual(
                        candidate.diagnostics["key_space_log10"],
                        math.log10(keys), msg=candidate.key)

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
