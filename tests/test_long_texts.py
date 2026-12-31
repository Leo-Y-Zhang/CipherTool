"""A very long text must not run far past its time limit.

The limit used to be checked between searches, and the slow part was not a
search: counting every repeat and its distances, and comparing every column,
over the whole text. MEASURED on 300,000 letters with a limit of 5 seconds, the
first stage took 38 seconds and the run 59. The counts settle long before that,
so they are taken from the first part of a very long text.
"""

from __future__ import annotations

import time
import unittest
from unittest import mock

from cipher_tool import (autokey_blocks, beaufort, caesar, nihilist,
                         permutation, polybius, seriated, statistics, vigenere)
from cipher_tool.auto import auto_solve
from cipher_tool.candidates import Candidate, CandidateSet, render_candidate
from cipher_tool.scoring import annotate, default_scorer, load_corpus_text

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def long_message(letters: int) -> str:
    corpus = "".join(c for c in load_corpus_text().upper() if c in ALPHABET)
    return (corpus * (letters // len(corpus) + 1))[:letters]


class TestTheCountsAreTakenFromASample(unittest.TestCase):
    def setUp(self) -> None:
        self.text = long_message(3 * statistics.SAMPLE_LETTERS)

    def longest_seen(self, module, name: str, call) -> int:
        """The longest text *name* was given while *call* ran."""
        real, seen = getattr(module, name), [0]

        def spy(text, *args, **kwargs):
            seen.append(len(text))
            return real(text, *args, **kwargs)

        with mock.patch.object(module, name, spy):
            call()
        return max(seen)

    def test_repeats_and_periods_in_the_report(self) -> None:
        for name in ("find_repeats", "ic_by_period"):
            with self.subTest(measurement=name):
                self.assertEqual(
                    self.longest_seen(statistics, name,
                                      lambda: statistics.analyse(self.text)),
                    statistics.SAMPLE_LETTERS)

    def test_the_report_says_so(self) -> None:
        report = statistics.render_report(statistics.analyse(self.text))
        self.assertIn(f"first {statistics.SAMPLE_LETTERS:,} letters", report)
        short = statistics.render_report(statistics.analyse(self.text[:900]))
        self.assertNotIn("letters only", short)

    def test_the_key_length_measurements(self) -> None:
        ciphertext = vigenere.encrypt(self.text, "LEMONADE")
        for name in ("kasiski_analysis", "ic_analysis", "column_fit_analysis"):
            with self.subTest(measurement=name):
                self.assertEqual(
                    self.longest_seen(
                        vigenere, name,
                        lambda: vigenere.estimate_key_lengths(ciphertext)),
                    statistics.SAMPLE_LETTERS)

    def test_the_evidence_for_a_reading(self) -> None:
        # One reading of 300,000 letters took 4 seconds to judge, so with a
        # limit of 5 the first stage (Atbash) used it up and Caesar never ran.
        diagnostics: dict = {}
        self.assertEqual(
            self.longest_seen(
                default_scorer(), "breakdown",
                lambda: annotate(diagnostics, self.text, default_scorer())),
            statistics.SAMPLE_LETTERS)
        self.assertIn(f"first {statistics.SAMPLE_LETTERS:,} letters",
                      diagnostics["evidence_from"])
        self.assertNotIn("evidence_from", annotate(
            {}, self.text[:900], default_scorer()))

    def test_the_key_length_measurements_of_beaufort(self) -> None:
        ciphertext = beaufort.encrypt(self.text, "LEMONADE")
        for name in ("ic_by_period", "kasiski_factor_votes"):
            with self.subTest(measurement=name):
                self.assertEqual(
                    self.longest_seen(
                        beaufort, name,
                        lambda: beaufort.solve(ciphertext, time_budget=0)),
                    statistics.SAMPLE_LETTERS)

    def test_one_line_of_reading_does_not_split_the_whole_text(self) -> None:
        candidate = Candidate("test", "key", -1.0, self.text)
        for full, longest in ((False, statistics.SAMPLE_LETTERS),
                              (True, len(self.text))):
            with self.subTest(full=full):
                self.assertEqual(self.longest_seen(
                    default_scorer(), "segment",
                    lambda: render_candidate(candidate, full_text=full)),
                    longest)

    def test_the_key_is_still_found(self) -> None:
        ciphertext = vigenere.encrypt(self.text, "LEMONADE")
        best = vigenere.solve(ciphertext, brute_force_up_to=0,
                              lengths_to_try=1, top=1).best()
        self.assertIsNotNone(best)
        self.assertEqual(best.key, "key=LEMONADE")
        self.assertEqual(best.plaintext, self.text)


class TestCheapSearchesKeepTheirLimitToo(unittest.TestCase):
    """Work that takes milliseconds on a message takes seconds on 300,000."""

    def test_caesar_judges_the_likeliest_shift_and_stops(self) -> None:
        ciphertext = caesar.encrypt(long_message(400), 7)
        self.assertEqual(len(caesar.solve(ciphertext)), 26)
        cut = caesar.solve(ciphertext, time_budget=0)
        self.assertEqual([c.key for c in cut], ["shift=7"])
        self.assertTrue(cut.best().diagnostics["time_budget_hit"])

    def test_block_lengths_of_an_autokey_are_tried_on_a_sample(self) -> None:
        text = long_message(2 * statistics.SAMPLE_LETTERS)
        values, chain = [ord(c) - 65 for c in text], []
        for i, value in enumerate(values):
            chain.append(chr(65 + (value + (values[i - 1] if i % 9 else 4))
                             % 26))
        real, seen = autokey_blocks._unchain, []

        def spy(values, block, sign):
            seen.append(len(values))
            return real(values, block, sign)

        with mock.patch.object(autokey_blocks, "_unchain", spy):
            found = autokey_blocks.solve("".join(chain), keep=1)
        self.assertEqual(found.best().plaintext, text)
        self.assertEqual(seen.count(len(text)), 1)
        self.assertEqual(set(seen), {statistics.SAMPLE_LETTERS, len(text)})


class TestAMessageOfDigitsKeepsItsLimitToo(unittest.TestCase):
    """24,000 digits over 1 to 5 with a limit of 5 seconds took 95: these two
    searches have a route of their own and were never told of the limit."""

    def test_both_searches_are_given_the_time_that_is_left(self) -> None:
        given = []

        def nothing(digits, **options):
            given.append(options.get("time_budget"))
            time.sleep(0.05)
            return CandidateSet()

        with mock.patch.object(polybius, "solve_unknown_square", nothing), \
                mock.patch.object(seriated, "solve", nothing):
            auto_solve("1524334215" * 50, max_time=5.0)
            limited, given[:] = list(given), []
            auto_solve("1524334215" * 50)
        self.assertEqual(len(limited), 2)
        self.assertTrue(all(t is not None and 0 < t <= 5 for t in limited), limited)
        self.assertLess(limited[1], limited[0])
        self.assertEqual(given, [None, None])

    def test_a_stream_of_numbers_is_given_it_as_well(self) -> None:
        given = []

        def nothing(numbers, **options):
            given.append(options.get("time_budget"))
            return CandidateSet()

        with mock.patch.object(nihilist, "solve", nothing):
            auto_solve("37 84 65 48 77 56 46 95 " * 20, max_time=5.0)
            auto_solve("37 84 65 48 77 56 46 95 " * 20)
        self.assertEqual(len(given), 2)
        self.assertTrue(given[0] is not None and 0 < given[0] <= 5, given)
        self.assertIsNone(given[1])

    def test_a_square_is_still_read_with_a_limit(self) -> None:
        square = "PLAYFIREXMBCDGHKNOQSTUVWZ"
        digits = "".join(f"{square.index(c) // 5 + 1}{square.index(c) % 5 + 1}"
                         for c in long_message(1500).replace("J", "I"))
        best = auto_solve(digits, effort="fast", max_time=20.0).candidates.best()
        self.assertEqual(best.plaintext, long_message(1500).replace("J", "I"))


class TestTheRefinementStopsInsideAPosition(unittest.TestCase):
    def test_the_clock_is_read_before_every_trial(self) -> None:
        # One key position is 25 decryptions of the whole text; on 300,000
        # letters that alone is several seconds.
        scorer = default_scorer()
        ciphertext = vigenere.encrypt(long_message(400), "LEMON")
        ticks = iter(range(10**6))
        calls = []
        real = scorer.score_values

        def counted(values):
            calls.append(1)
            return real(values)

        with mock.patch.object(vigenere.time, "monotonic",
                               lambda: next(ticks)), \
                mock.patch.object(scorer, "score_values", counted):
            result = vigenere.refine_key(ciphertext, "AAAAA", scorer,
                                         deadline=4)
        self.assertTrue(result.stopped_early)
        self.assertLessEqual(len(calls), 6)


class TestABigBlockStopsInsideItsPolish(unittest.TestCase):
    def test_the_clock_is_read_during_the_polish(self) -> None:
        # Fifty letters are two blocks of 25, and one pass over the moves of a
        # 25-letter block tries 2,600 cuts: a limit of 5 seconds took 9.
        ciphertext = permutation.encrypt(
            long_message(50), tuple((7 * i + 3) % 25 for i in range(25)))
        ticks = iter(range(10**6))
        tried = []
        real = permutation._polish_scorer

        def counting(*args):
            score = real(*args)

            def counted(arrangement):
                tried.append(1)
                return score(arrangement)
            return counted

        with mock.patch.object(permutation.time, "monotonic",
                               lambda: next(ticks)), \
                mock.patch.object(permutation, "_polish_scorer", counting):
            found = permutation.solve(ciphertext, period=25, time_budget=4)
        self.assertLess(len(tried), 1500)
        self.assertGreater(len(found), 0)
        for candidate in found:
            self.assertTrue(candidate.diagnostics.get("time_budget_hit"))


if __name__ == "__main__":
    unittest.main()
