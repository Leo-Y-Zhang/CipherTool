"""Three archive challenges the pipeline already had the solvers for.

A 29 Nov 2026 run of the release runner over every archived chapter 1-8 of
2023-2025 graded 44 of 48 parts letter-perfect. The four it missed were all
reported `weak` or `promising`, never `strong`, and in every one the solver
that reads the message was already in the toolkit; the pipeline did not
reach it:

* 2023 6B and 7B are MORSE with a cipher underneath (a period-5 Vigenere and a
  7-column transposition). A symbols-only paste never got past the
  letterless-input exit, so even a PLAIN Morse message came back as a
  fixed-length code cut in threes. Read the Morse first, then solve the
  letters, and both are `strong` and letter-perfect.
* 2024 8B is a split-coordinate Polybius written in digits. The all-digit
  branch tried only the interleaved square and returned. `seriated` reads it
  in three seconds when it is asked.
* 2024 7B is the same construction with the two halves written in DIFFERENT
  labels, a-e for the rows and 1-5 for the columns. Ten distinct symbols
  tripped the eight-symbol limit before the split was ever looked at.
"""

from __future__ import annotations

import random
import unittest

from cipher_tool import auto, encodings, seriated

PLAIN = (
    "MYINVESTIGATIONSOFTHEINCIDENTHAVEBEENMOREFRUITFULTHANICOULDHAVEHOPED"
    "PINKERTONSHAVEPROVIDEDCLEAREVIDENCETHATTHEREWASACONSPIRACYTOSTRIKE"
    "ATTHEHEARTOFGOVERNMENTANDTHATTHEPLOTREACHEDFURTHERTHANWEFEARED"
    "IHAVESETOUTBELOWWHATWEKNOWANDWHATWEONLYSUSPECTSOTHATYOUMAYDECIDE"
    "FORYOURSELFWHETHERTOBRINGTHISBEFORETHECABINETWITHOUTANYDELAY"
    "THELETTERSWEREFOUNDINTHEDESKOFTHESECRETARYANDTHEYSHOWCLEARLY"
    "THATHEKNEWOFTHEPLANFROMTHEBEGINNINGANDSAIDNOTHINGTOANYONE"
) * 3

SQUARE = "ZEROPQSTUVWXYABCDFGHIKLMN"


def vigenere(text: str, key: str) -> str:
    return "".join(chr((ord(c) - 65 + ord(key[i % len(key)]) - 65) % 26 + 65)
                   for i, c in enumerate(text))


def groups_of_five(text: str) -> str:
    return " ".join(text[i:i + 5] for i in range(0, len(text), 5))


def solve(text: str, **options):
    options.setdefault("effort", "fast")
    options.setdefault("seed", 1)
    return auto.auto_solve(text, **options)


class TestMorseIsANotationNotACipher(unittest.TestCase):

    def test_a_plain_morse_message_is_read(self) -> None:
        marks = encodings.encode_morse(groups_of_five(PLAIN[:400]))
        best = solve(marks).candidates.best()
        self.assertIsNotNone(best)
        self.assertEqual(best.plaintext, PLAIN[:400])
        self.assertEqual(best.confidence(), "strong")
        self.assertIn("Morse", best.method)

    def test_a_cipher_under_the_morse_is_solved(self) -> None:
        marks = encodings.encode_morse(groups_of_five(vigenere(PLAIN, "WARNE")))
        best = solve(marks).candidates.best()
        self.assertEqual(best.plaintext, PLAIN)
        self.assertEqual(best.confidence(), "strong")
        self.assertTrue(best.method.startswith("Morse code, then "), best.method)
        self.assertIn("Vigenere", best.method)

    def test_the_outer_layer_is_reported(self) -> None:
        marks = encodings.encode_morse(groups_of_five(vigenere(PLAIN, "WARNE")))
        result = solve(marks)
        first = result.stages[0]
        self.assertEqual(first.name, "Morse code (outer layer)")
        self.assertIn(f"{len(PLAIN)} letters", first.note)

    def test_morse_over_noise_is_not_strong(self) -> None:
        # The control: the layer must not make a reading out of nothing.
        rng = random.Random(7)
        noise = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(700))
        marks = encodings.encode_morse(groups_of_five(noise))
        best = solve(marks, max_time=20).candidates.best()
        if best is not None:
            self.assertNotEqual(best.confidence(), "strong")

    def test_a_stray_letter_means_it_is_not_morse(self) -> None:
        marks = encodings.encode_morse(groups_of_five(PLAIN[:400])) + " Q"
        result = solve(marks, max_time=10)
        self.assertNotEqual(result.stages[0].name, "Morse code (outer layer)")


class TestSplitCoordinatesOnTheDigitPath(unittest.TestCase):

    def test_an_all_digit_split_square_is_solved(self) -> None:
        digits = seriated.encipher(PLAIN, SQUARE)
        self.assertTrue(digits.isdigit())
        best = solve(groups_of_five(digits)).candidates.best()
        self.assertEqual(best.plaintext, PLAIN)
        self.assertEqual(best.confidence(), "strong")
        self.assertEqual(best.method, seriated.METHOD)

    def test_an_interleaved_digit_square_still_solves_the_old_way(self) -> None:
        stream = "".join(f"{SQUARE.index(c) // 5 + 1}{SQUARE.index(c) % 5 + 1}"
                         for c in PLAIN)
        best = solve(groups_of_five(stream)).candidates.best()
        self.assertEqual(best.plaintext, PLAIN)
        self.assertNotEqual(best.method, seriated.METHOD)


class TestSplitCoordinatesInTwoAlphabets(unittest.TestCase):

    def mixed(self, text: str = PLAIN) -> str:
        return seriated.encipher(text, SQUARE, rows="abcde", columns="12345")

    def test_the_two_halves_use_different_labels(self) -> None:
        stream = self.mixed()
        half = len(stream) // 2
        self.assertLessEqual(set(stream[:half]), set("abcde"))
        self.assertLessEqual(set(stream[half:]), set("12345"))

    def test_the_detector_finds_the_split(self) -> None:
        stream = self.mixed()
        found = seriated.detect(stream)
        self.assertIsNotNone(found)
        self.assertEqual(found.split, len(stream) // 2)

    def test_a_shuffle_of_each_half_is_refused(self) -> None:
        stream = self.mixed()
        half = len(stream) // 2
        rng = random.Random(3)
        rows, columns = list(stream[:half]), list(stream[half:])
        rng.shuffle(rows)
        rng.shuffle(columns)
        self.assertIsNone(seriated.detect("".join(rows) + "".join(columns)))

    def test_overlapping_alphabets_over_the_limit_are_refused(self) -> None:
        rng = random.Random(5)
        stream = "".join(rng.choice("abcde12345") for _ in range(2000))
        self.assertIsNone(seriated.detect(stream))

    def test_the_round_trip_holds_with_labels(self) -> None:
        stream = self.mixed()
        self.assertEqual(
            seriated.decipher(stream, SQUARE, rows="abcde", columns="12345"),
            PLAIN)

    def test_the_pipeline_reads_it(self) -> None:
        best = solve(groups_of_five(self.mixed())).candidates.best()
        self.assertEqual(best.plaintext, PLAIN)
        self.assertEqual(best.confidence(), "strong")
        self.assertEqual(best.method, seriated.METHOD)


if __name__ == "__main__":
    unittest.main()
