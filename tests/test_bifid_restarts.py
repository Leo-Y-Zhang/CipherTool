"""With time left, the best-screened period keeps restarting until it reads.

2016 7B (a period-4 Bifid, 1,639 letters) was screened to period 4 in every
run, but four restarts of the square climb sometimes ended on a square that
was only partly right: 80% of the letters, `promising`, with most of the
clock unspent on that period. When the pipeline has given the stage a
budget, the top period now restarts until a reading is `strong` or the clock
runs out; the fixed restart count still applies to the others, and to runs
with no clock at all.
"""

from __future__ import annotations

import unittest
from unittest import mock

from cipher_tool import bifid

SQUARE = "LOIAGQTRUSBECFDVYWZXHNKPM"
PLAIN = (
    "WEHAVEMADEADREADFULMISTAKEANDIHAVEBEENTOOSLOWTOADMITTHATTOMYSELFIHAVE"
    "HADAVISITFROMTHEWOMANFROMTHESYNDICATEANDICONFRONTEDHERABOUTTHESOURCE"
    "OFTHETEMPLATESSHECONFIRMEDMYWORSTFEARSANDNOWIWANTTOCRAWLAWAYANDHIDE"
)


class TestRestarts(unittest.TestCase):

    def run_with_climbs(self, good_after: int, **options):
        cipher = bifid.encrypt(PLAIN, SQUARE, period=4)
        calls = {"n": 0}
        wrong = SQUARE[1:] + SQUARE[0]

        def climb(letters, period, engine, generator, iterations, deadline):
            calls["n"] += 1
            cells = SQUARE if calls["n"] > good_after else wrong
            return (0.0 if cells == SQUARE else -1e9), cells

        with mock.patch.object(bifid, "_climb_square", climb):
            found = bifid.solve_unknown_square(cipher, period=4, restarts=2,
                                               **options)
        return found.best(), calls["n"]

    def test_with_a_clock_the_top_period_restarts_until_it_reads(self) -> None:
        best, calls = self.run_with_climbs(5, time_budget=30.0)
        self.assertEqual(best.confidence(), "strong")
        self.assertEqual(calls, 6)

    def test_without_a_clock_the_restart_count_holds(self) -> None:
        best, calls = self.run_with_climbs(5)
        self.assertEqual(calls, 2)
        self.assertNotEqual(best.confidence(), "strong")

    def test_a_strong_reading_needs_no_extra_restarts(self) -> None:
        best, calls = self.run_with_climbs(0, time_budget=30.0)
        self.assertEqual(best.confidence(), "strong")
        self.assertEqual(calls, 2)


if __name__ == "__main__":
    unittest.main()
