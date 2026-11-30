"""The cross-solver pipeline behind ``cipher_tool auto``.

What it does
------------
Runs the cheap diagnostics first, then the cheap attacks, then the expensive
searches, collecting every candidate into one ranked list. It reports what it
tried, what it found, and -- just as importantly -- what it did not get round
to.

Two design decisions worth knowing about
----------------------------------------
**Statistics choose the ORDER, not the shortlist.** It is tempting to read
the Index of Coincidence, conclude "this is polyalphabetic", and skip the
substitution solver entirely. We do not do that. The heuristics in
``statistics.py`` are frequently wrong, especially on short texts, and a
pipeline that acts on a wrong guess produces confident nonsense. Instead the
statistics move the most plausible families to the front of the queue, so
that when a time budget runs out the work that got done is the work most
likely to matter. Everything appropriate to the effort level is still tried
if there is time.

**Nothing is hidden.** Every stage appears in the report with its outcome:
solved-looking, nothing found, skipped for effort level, or cut short by the
clock. A stage that never ran is stated, not omitted -- otherwise the report
reads as "we tried everything" when it did not.

Effort levels
-------------
``fast``   -- seconds. Cheap ciphers plus a shallow substitution and Vigenere
              pass. Use this first, always.
``normal`` -- tens of seconds. Adds Beaufort, autokey, the full transposition
              family, Bifid, Polybius and keyword recovery.
``deep``   -- minutes. Adds Playfair hill climbing and the Hill 2x2 brute
              force, and multiplies the search effort of everything else.

``max_time`` overrides all of it: stages run in order until the clock runs
out, and the rest are reported as skipped.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from . import (
    adfgvx,
    affine,
    aligned,
    atbash,
    autokey,
    autokey_blocks,
    beaufort,
    bifid,
    bitplanes,
    caesar,
    columnar,
    crossed,
    encodings,
    fixed_codes,
    foursquare,
    hill,
    homophonic,
    keyword_cipher,
    nihilist,
    paired,
    permutation,
    playfair,
    polybius,
    rail_fence,
    seriated,
    shuffled_units,
    stacked,
    substitution,
    transposition,
    trifid,
    unscramble,
    vigenere,
)
from .candidates import Candidate, CandidateSet, render_candidates
from .normalize import ALPHABET, Inventory, NormalizedText, group_text, normalize
from .scoring import EnglishScorer, annotate, default_scorer
from .statistics import TextStatistics, analyse, find_low_alphabet_block, summarise

EFFORT_LEVELS = ("fast", "normal", "deep")

#: When digits are this much of the alphanumeric stream, AND there are at
#: least :data:`MATERIAL_DIGIT_COUNT` of them, the letters-only view is not a
#: fair reading of the input.
#:
#: MEASURED 2026-08-18 across all 40 official archive ciphertexts: digit
#: fraction 0.0000 on every one, and at most 26 distinct alphanumeric symbols.
#: No positive threshold can move that scoreboard, so these two numbers only
#: decide how tolerant to be of a date or a page number inside a real message.
MATERIAL_DIGIT_FRACTION = 0.05
MATERIAL_DIGIT_COUNT = 10


def _inventory_is_material(inventory: Inventory) -> bool:
    """The threshold itself, written once.

    False for a zeroed inventory, which is what NOT MEASURED looks like, so
    the predicate fails closed onto the toolkit's older behaviour.
    """
    return (
        inventory.digits >= MATERIAL_DIGIT_COUNT
        and inventory.digit_fraction >= MATERIAL_DIGIT_FRACTION
    )


def non_letters_are_material(normalized: NormalizedText) -> bool:
    """True when the letters-only view is not a fair reading of the input.

    Returns False for a zeroed (hand-built) inventory, so the legacy case --
    anything that constructed a :class:`NormalizedText` without going through
    ``normalize()`` -- behaves exactly as the toolkit did before this existed.
    That is the case that reaches production, and it fails closed.

    Lives here rather than in ``cli.py`` because ``auto_solve`` needs it too,
    and ``cli`` imports ``auto`` and not the other way round.
    """
    return _inventory_is_material(normalized.inventory)


@dataclass
class StageReport:
    """What one solver in the pipeline did."""

    name: str
    family: str
    ran: bool
    seconds: float = 0.0
    candidates: int = 0
    best_score: float | None = None
    best_confidence: str | None = None
    note: str = ""

    def describe(self) -> str:
        """One line for the pipeline summary table."""
        if not self.ran:
            return f"  {self.name:<26} skipped   {self.note}"
        outcome = (
            f"{self.candidates} candidate(s), best {self.best_confidence}"
            if self.candidates
            else "nothing found"
        )
        note = f"  {self.note}" if self.note else ""
        return f"  {self.name:<26} {self.seconds:6.2f}s  {outcome}{note}"


@dataclass
class AutoResult:
    """Everything the pipeline produced."""

    normalized: NormalizedText
    stats: TextStatistics
    candidates: CandidateSet
    stages: list[StageReport] = field(default_factory=list)
    effort: str = "normal"
    seconds: float = 0.0
    time_budget: float | None = None
    budget_exhausted: bool = False
    #: Span of a stretch that was not prose and was set aside before
    #: searching, as (start, end) over the original letters, or None.
    non_prose_block: tuple[int, int] | None = None
    #: What the paired-symbol recogniser made of the symbol stream, or None
    #: when the stream was too short to ask. Descriptive only -- nothing in
    #: the pipeline acts on it.
    structure: "paired.PairedReport | None" = None

    def render(self, *, top: int = 10, full_text: bool = False,
               show_stats: bool = False) -> str:
        """Format the full report for the terminal."""
        from .statistics import render_report

        lines: list[str] = []
        lines.append("=" * 72)
        lines.append("AUTOMATIC ANALYSIS")
        lines.append("=" * 72)
        lines.append(f"Effort level : {self.effort}")
        lines.append(f"Ciphertext   : {summarise(self.stats)}")
        lines.append(f"Elapsed      : {self.seconds:.2f}s")
        if self.time_budget is not None:
            lines.append(f"Time budget  : {self.time_budget:.0f}s"
                         + ("  (EXHAUSTED)" if self.budget_exhausted else ""))
        lines.append("")

        # Printed before the stage table, because it changes what the stage
        # table means: a letters-only reading of a paired-symbol stream is a
        # reading of half a message, however well it scored.
        if self.structure is not None and self.structure.detected:
            lines.append("STRUCTURE FOUND IN THE SYMBOL STREAM")
            lines.append("-" * 52)
            lines.append(self.structure.description)
            lines.append("")

        if show_stats:
            lines.append(render_report(self.stats))
            lines.append("")

        lines.append("What the statistics suggest (HEURISTIC, often wrong)")
        lines.append("-" * 52)
        for number, hypothesis in enumerate(self.stats.hypotheses[:4], start=1):
            lines.append(f"  [{number}] {hypothesis.family} "
                         f"({hypothesis.confidence})")
        lines.append("")

        lines.append("Stages")
        lines.append("-" * 52)
        for stage in self.stages:
            lines.append(stage.describe())
        lines.append("")

        skipped = [stage for stage in self.stages if not stage.ran]
        if skipped:
            lines.append(
                f"NOT TRIED: {', '.join(stage.name for stage in skipped)}."
            )
            lines.append(
                "  Raise the effort level or the time budget to include them."
            )
            lines.append("")

        lines.append(render_candidates(
            self.candidates.ranked(), top=top, full_text=full_text,
            title="Ranked candidates",
        ))

        if self.candidates.looks_unencrypted():
            lines.append("")
            lines.append("=" * 72)
            lines.append("THIS TEXT DOES NOT APPEAR TO BE ENCRYPTED")
            lines.append("=" * 72)
            lines.append(
                "The best-scoring result handed the input straight back. "
                "Every cipher family here has a key that does nothing -- "
                "Caesar shift 0, Vigenere key AAA, affine a=1 b=0 -- and on "
                "readable English each solver finds its own. That is not a "
                "solve, and the keys below should not be reported as one."
            )
            lines.append(
                "Either this is already the plaintext, or only part of the "
                "message was pasted in."
            )

        agreeing = self.candidates.corroborations()
        if len(agreeing) > 1:
            lines.append("")
            lines.append(
                "CORROBORATION: " + ", ".join(agreeing)
                + " independently produced the same plaintext. Agreement "
                "between unrelated attacks is strong evidence."
            )

        gap = self.candidates.score_gap()
        if gap is not None:
            lines.append("")
            if gap < 0.10:
                lines.append(
                    f"WARNING: the best candidate leads the best COMPETING "
                    f"reading by only {gap:.3f} per letter. The search has "
                    "NOT singled one out; read them both."
                )
            else:
                lines.append(
                    f"The best candidate leads the best competing reading by "
                    f"{gap:.3f} per letter."
                )

        best = self.candidates.best()
        if best is not None and best.confidence() in {"weak", "unlikely"}:
            lines.append("")
            lines.append(
                "Nothing scored well. That usually means the cipher is not in "
                "the set tried, the key is longer than the search allowed, or "
                "there is not enough ciphertext. Try --deep, supply a crib, or "
                "add story context."
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------

#: Each stage: name, family it belongs to, minimum effort level, relative cost
#: weight (for dividing a time budget), and the call itself.
@dataclass(frozen=True)
class Stage:
    """One solver invocation in the pipeline."""

    name: str
    family: str
    minimum_effort: str
    weight: float
    run: Callable[..., CandidateSet]
    options: dict[str, Any] = field(default_factory=dict)
    #: Which view of the input this stage reads: ``"letters"`` or
    #: ``"symbols"``. This is what makes the confidence cap correct -- a stage
    #: that read the digits must not be capped for discarding them.
    reads: str = "letters"

    def allowed(self, effort: str) -> bool:
        """True if this stage runs at the given effort level."""
        return EFFORT_LEVELS.index(effort) >= EFFORT_LEVELS.index(
            self.minimum_effort
        )


def build_stages(effort: str, top: int, seed: int | None) -> list[Stage]:
    """The stage list for an effort level, in default (cheapest-first) order.

    Search sizes scale with effort. The numbers are deliberately explicit
    rather than hidden inside the solvers, so that what ``--fast`` actually
    means is readable here.
    """
    scale = {"fast": 0, "normal": 1, "deep": 2}[effort]

    restarts = (6, 25, 80)[scale]
    max_key_length = (12, 20, 26)[scale]
    brute_force = (2, 3, 3)[scale]
    max_primer = (3, 5, 8)[scale]
    max_period = (8, 15, 20)[scale]
    playfair_restarts = (0, 0, 8)[scale]
    # Every key length up to 9 is searched even at --fast. Columnar keys of
    # seven to nine letters are ordinary in this competition, and since
    # columnar.DEFAULT_MAX_EXHAUSTIVE enumerates up to 9 the cost is small.
    # MEASURED on 300-letter messages with keys of 6, 7, 8 and 9 columns: a
    # ceiling of 6 solved one of the four in 0.34s, a ceiling of 9 solved all
    # four in 1.74s. Roughly a third of a second per message to stop missing
    # three quarters of real columnar keys is not a trade worth making.
    # Beyond 9 the search falls back to the greedy chain, which is markedly
    # weaker, so only --deep goes there and its candidates say so.
    columnar_max = (9, 9, 12)[scale]
    # The ADFGVX sweep enumerates every column order, so its cost is the
    # factorial of this: 6! is 720 orders, 8! is 40,320. Six covers the
    # commonest keyword lengths cheaply; deep goes to eight.
    adfgvx_max = (6, 7, 8)[scale]
    # MEASURED on 2,000 letters: fast 1.2s, normal 7.9s, deep 44.7s;
    # on 3,500 letters, fast 1.3s. Rechecked with a fixed random 24-letter
    # key: 0.86/7.04/34.42s on 2,000 letters, fast 1.30s on 3,500.
    # These are permutation-stage timings: sizes through 8 enumerate every
    # arrangement against the adjacency matrices; larger sizes use restarts
    # and full-score segment/swap polish. On 2,112 letters the full deep
    # pipeline recovered the exact 24-letter key at rank 1, strong, in a
    # 37.80s stage with a 45.86s share of 270s. The larger weight below is
    # needed as well as the ceiling; the old share never reached size 24.
    permutation_max = (8, 20, 30)[scale]

    stages: list[Stage] = [
        Stage("encodings", "encoding", "fast", 0.2, encodings.solve,
              {"top": top}, reads="symbols"),
        Stage("Caesar", "monoalphabetic", "fast", 0.2, caesar.solve,
              {"top": top}),
        Stage("Atbash", "monoalphabetic", "fast", 0.1, atbash.solve,
              {"top": 1}),
        Stage("affine", "monoalphabetic", "fast", 0.3, affine.solve,
              {"top": top}),
        Stage("rail fence", "transposition", "fast", 0.3, rail_fence.solve,
              {"top": top}),
        Stage("substitution", "monoalphabetic", "fast", 8.0,
              substitution.solve,
              {"top": top, "restarts": restarts, "seed": seed}),
        Stage("Vigenere", "polyalphabetic", "fast", 4.0, vigenere.solve,
              {"top": top, "max_key_length": max_key_length,
               "brute_force_up_to": brute_force}),
        Stage("columnar", "transposition", "fast", 3.0, columnar.solve,
              {"top": top, "max_key_length": columnar_max, "seed": seed}),
        # A whole transposition family that nothing else here can express: a
        # fixed shuffle applied inside every block, so no letter ever leaves
        # its own block. MEASURED on the 2,142 letters of the 2018 challenge
        # 6B, which is exactly this cipher: columnar reached `weak` searching
        # widths up to 63, route/grid reached `weak`, and this stage solves it
        # at `strong` in under a second. It runs from --fast because it is
        # cheap and because a transposition is the first thing to suspect when
        # the letter frequencies are English and the text is not.
        # MEASURED: weight 2 gave this stage only 3.57s of a 270s deep
        # run. It stopped at size 22, leaving a period-12 partial ahead of
        # a period-24 answer it never tried. Long blocks need a larger share
        # as well as a higher ceiling; fast and normal keep their old share.
        Stage("block permutation", "transposition", "fast",
              (2.0, 2.0, 30.0)[scale],
              permutation.solve,
              {"top": top, "max_period": permutation_max, "seed": seed}),
        # Runs from --fast despite being a two-stage cipher, because it costs
        # nothing when it does not apply: an ADFGVX message is written in
        # five or six specific letters and has an even length, so anything
        # else is rejected before a single permutation is tried. Waiting for
        # --deep would mean the paste screen escalating twice, and taking
        # minutes, to reach a cipher it can recognise instantly.
        Stage("ADFGVX", "fractionating", "fast", 6.0, adfgvx.solve,
              {"top": top, "max_key_length": adfgvx_max, "seed": seed}),
        # Cheap for the same reason ADFGVX is: it refuses anything that is
        # not an even-length symbol stream before doing any work, and when
        # it does apply it is one substitution climb rather than a search
        # over squares. About a second.
        Stage("Polybius (unknown square)", "fractionating", "fast", 1.5,
              polybius.solve_unknown_square, {"top": top, "seed": seed},
              reads="symbols"),
        # More symbols than there are letters: a homophonic key. Runs from
        # --fast for the same reason ADFGVX does -- it refuses in microseconds
        # on anything with 26 or fewer distinct symbols, which is every
        # ordinary ciphertext -- and because the paste screen has to be able
        # to reach it without escalating, since escalating is how a card
        # cipher once spent three minutes arriving at a confident wrong
        # answer.
        Stage("homophonic", "homophonic", "fast", 8.0, homophonic.solve,
              {"top": top, "restarts": (2, 6, 12)[scale], "seed": seed},
              reads="symbols"),
        # A paired-cell digraph cipher. Registered at `fast` for the same
        # reason as the two above: recognition costs nothing. MEASURED on
        # three ordinary ciphertexts of 2,000 to 2,800 symbols it refuses in
        # 0.00-0.01s, because the two cell alphabets have to be disjoint and
        # on ordinary text they are not.
        #
        # Restarts are NOT taken from the effort ladder. It recovers the key
        # on the first restart at every length where it recovers it at all, so
        # twelve restarts at `deep` would be minutes buying nothing, and a
        # stage that runs long without being able to reach anything new reads
        # as coverage without being it.
        # Weight 12, not 6: two restarts take about 17 s on 2025 10B and a
        # share of 10 s cut slow ones off. Other texts are refused at once.
        Stage("crossed-coordinate digraph", "digraphic", "fast", 12.0,
              crossed.solve, {"top": top, "restarts": min(scale + 1, 2),
                              "seed": seed},
              reads="symbols"),
        # A Polybius square whose two coordinates are written as two
        # blocks rather than interleaved. Recognition looks at thirteen
        # split positions and nothing else -- a true split fractionation has
        # two halves of equal length by construction -- so it costs
        # microseconds on anything that is not this cipher.
        Stage("Polybius (split coordinates)", "fractionating", "fast", 1.5,
              seriated.solve, {"top": top, "seed": seed}, reads="symbols"),

        Stage("keyword substitution", "monoalphabetic", "normal", 2.0,
              keyword_cipher.solve, {"top": top, "seed": seed}),
        Stage("Beaufort", "polyalphabetic", "normal", 4.0, beaufort.solve,
              {"top": top, "max_key_length": max_key_length}),
        Stage("autokey", "polyalphabetic", "normal", 5.0, autokey.solve,
              {"top": top, "max_primer": max_primer, "seed": seed}),
        # Autokey chains restarted every few letters, words as written or
        # reversed (2017 8B: block 12, primer A, each word backwards). About
        # a second on 4,300 letters, because the primer drops out of the
        # search; see autokey_blocks.
        Stage("autokey (restarted blocks)", "polyalphabetic", "normal", 1.0,
              autokey_blocks.solve, {"top": top}),
        # Primers of 9 to 20 letters (2024 10A used 11). Only the two best
        # lengths are climbed, and the family is its own, so it runs after the
        # main families rather than taking their time.
        Stage("autokey (long primers)", "autokey-long", "deep", 3.0,
              autokey.solve,
              {"top": top, "min_primer": 9, "max_primer": 20,
               "climb_top": 2, "restarts": 0, "seed": seed}),
        Stage("route/grid transposition", "transposition", "normal", 3.0,
              transposition.solve_all,
              {"top": top, "max_key_length": columnar_max, "seed": seed}),
        Stage("Polybius", "fractionating", "normal", 1.0, polybius.solve,
              {"top": top}),
        Stage("Bifid", "fractionating", "normal", 3.0, bifid.solve,
              {"top": top, "max_period": max_period}),
        # Two ciphers piled up: a periodic polyalphabetic with a columnar
        # transposition laid over it, which is the 2017 challenge 7B
        # construction. Held back from --fast not because it is slow -- it
        # refuses in microseconds when it does not apply -- but because it
        # cannot recognise its own cipher for free the way ADFGVX can, and
        # a stack is rarer than either half alone. It answers only for text
        # that is long, still polyalphabetic-looking, and carries a periodic
        # signal inside contiguous blocks; everything else gets nothing.
        Stage("stacked (polyalphabetic + transposition)", "polyalphabetic",
              "normal", 4.0, stacked.solve, {"top": top, "seed": seed}),
        # A substitution under a periodic shift (2017 6B: an affine alphabet
        # at period 15). Line the columns up by their letter counts and one
        # substitution is left. Refuses in milliseconds when no period's
        # columns read as English, or when the text is already one alphabet.
        Stage("substitution under a periodic shift", "polyalphabetic",
              "normal", 4.0, aligned.solve, {"top": top, "seed": seed}),

        # The OTHER stacking order, and the one the stage above cannot see: a
        # MONOALPHABETIC substitution with a block permutation over it. That is
        # 2025 challenge 6A, which survived the substitution solver at every
        # effort level for five minutes and was correctly reported `weak` the
        # whole time -- honest, and useless to the person holding it.
        #
        # `stacked` cannot cover it BY CONSTRUCTION: it exits early when the
        # index of coincidence looks English, and a substitution under a
        # transposition has an IC of exactly English (6A measured 0.0666). The
        # letters were never flattened, only moved.
        #
        # It earns a place on --fast because it refuses in about a second: the
        # detector scores letter ORDER with a statistic that ignores letter
        # NAMES, so it strips the permutation without touching the key, and
        # every width is scored against a shuffle of the same letters before
        # anything is reported.
        Stage("unscramble (substitution + block permutation)", "substitution",
              "fast", 3.0, unscramble.solve, {"top": top, "seed": seed}),

        # Double columnar carries its own time_budget rather than trusting
        # the caller to set max_time, because without one it is unbounded in
        # a way no other stage is: the shapes grow as the SQUARE of the key
        # ceiling and each one is a randomised climb, so an ordinary --deep
        # run would sit there for hours. When the caller does set max_time,
        # the loop below overwrites this with that stage's fair share, which
        # is the right way round -- an explicit budget should beat a
        # defensive default.
        #
        # The settings are deliberately weaker than the module's own
        # defaults. This is a chance for a double transposition to fall out
        # of a general search, not a full attack on one; somebody who
        # suspects it should pin the key lengths and let the solver run
        # properly. Candidates report shapes_screened and
        # shapes_fully_searched against shapes_available, so a partial sweep
        # is visible rather than quietly implied.
        # The ceiling is 8, not 6, and that was measured rather than chosen.
        # A 7-letter keyword is ordinary in this competition, and with the
        # ceiling at 6 the paste screen escalated all the way to deep on a
        # 7x6 message and still reported `weak` -- honest, and useless. The
        # screen-then-refine search covers all 49 shapes of a ceiling of 8 in
        # about thirty seconds on 400 letters, because screening is cheap and
        # only the shortlist is searched properly. The budget is set well
        # above that so an awkward length has room, not because it is
        # expected to be needed.
        # The budget is 120 seconds, not 60, and the reason is a CI failure
        # rather than a preference. MEASURED on the 400-letter, 7x2 message
        # this stage is tested against: the search finishes its restarts and
        # returns the right key in 34 seconds here, but a Windows runner
        # roughly 1.7 times slower did not finish inside 60 and the stage
        # returned NO CANDIDATE -- by design, since a cut-short randomised
        # search must not offer its best guess. Sixty seconds was therefore a
        # bet on the machine, and on a slow one this stage ran, spent its
        # whole budget and could not arrive. Raising the ceiling costs
        # nothing where it already finishes early, because it stops as soon
        # as its restarts are done; it only buys room where there was none.
        Stage("double columnar", "transposition", "deep", 25.0,
              columnar.solve_double,
              {"top": top, "max_key_length": 8, "seed": seed,
               "restarts": 6, "iterations": 15_000, "time_budget": 120.0}),
        # Bifid against a square nobody supplied. Held to --deep because,
        # unlike ADFGVX, there is no cheap way to recognise it: a Bifid
        # ciphertext looks like any other letter salad, so the cost is paid
        # on every message that gets this far rather than only the ones this
        # can help. Budgeted for the same reason.
        # Runs at the module's OWN default effort, not a trimmed-down
        # version of it. MEASURED on a 400-letter keyed message at period 7:
        # three restarts of 6,000 steps failed inside a 45 second budget and
        # reported `weak`, while four of 8,000 solved it at `strong` in 42.7
        # seconds. A stage that runs, spends half a minute and cannot reach
        # the answer is worse than no stage at all, because its presence
        # reads as coverage -- the same mistake the double columnar stage
        # made with a key-length ceiling of six.
        Stage("Bifid (unknown square)", "fractionating", "deep", 15.0,
              bifid.solve_unknown_square,
              {"top": top, "seed": seed, "max_period": 12,
               "restarts": bifid.DEFAULT_CLIMB_RESTARTS,
               "iterations": bifid.DEFAULT_CLIMB_ITERATIONS,
               "time_budget": 90.0}),
        Stage("Four-square", "digraphic", "normal", 10.0, foursquare.solve,
              {"top": top, "restarts": (1, 3, 5)[scale], "seed": seed,
               "require_shape": True}),
        Stage("Trifid (unknown cube)", "fractionating", "deep", 15.0,
              trifid.solve, {"top": top, "seed": seed, "raw": False,
                             "time_budget": 60.0}),
        Stage("Playfair", "digraphic", "deep", 10.0, playfair.solve,
              {"top": top, "restarts": playfair_restarts, "seed": seed}),
        Stage("Hill 2x2", "digraphic", "deep", 10.0, hill.solve,
              {"top": top, "size": 2}),
    ]
    return [stage for stage in stages if stage.allowed(effort)]


def order_stages(stages: Sequence[Stage], stats: TextStatistics) -> list[Stage]:
    """Move the families the statistics favour to the front.

    This changes only the ORDER. Nothing is dropped, because the heuristics
    are not reliable enough to justify dropping anything. The point is that
    if the clock runs out, the work that got done is the work most likely to
    have been worth doing.
    """
    preferred: list[str] = []
    for hypothesis in stats.hypotheses:
        family = hypothesis.family.lower()
        if "transposition" in family:
            preferred.append("transposition")
        elif "monoalphabetic" in family:
            preferred.append("monoalphabetic")
        elif "polyalphabetic" in family or "repeating key" in family:
            preferred.append("polyalphabetic")
        elif ("digraphic" in family or "playfair" in family
              or "four-square" in family):
            preferred.append("digraphic")
        elif "fractionating" in family or "polybius" in family:
            preferred.append("fractionating")
        elif "encoding" in family or "numeric" in family:
            preferred.append("encoding")

    def rank(stage: Stage) -> tuple[int, float]:
        try:
            priority = preferred.index(stage.family)
        except ValueError:
            priority = len(preferred) + 1
        # Within a priority band, cheap stages still go first.
        return (priority, stage.weight)

    ordered = sorted(stages, key=rank)
    # Even length, no J and no doubled pair is Playfair's own signature. Its
    # climb needs about half a minute on a competition-length text, which an
    # ordinary share of a deep budget does not give it (2025 9B). It stops as
    # soon as it is strong, so the extra share costs little when it is wrong.
    if any(h.family == "Playfair" and h.confidence == "possible"
           for h in stats.hypotheses):
        for index, stage in enumerate(ordered):
            if stage.name == "Playfair":
                others = sum(s.weight for s in ordered) - stage.weight
                boosted = replace(stage, weight=max(stage.weight, others / 2))
                ordered = [boosted] + ordered[:index] + ordered[index + 1:]
                break
    # Twenty-five letters and an ODD length: a 5x5 square that Playfair and
    # the other digraph ciphers cannot have produced, since they need pairs.
    # With a fractionated index of coincidence that leaves Bifid. 2016 7B
    # (1,639 letters, no J, 0.049) is a period-4 Bifid that the square search
    # reads letter perfect in 90 s, but a deep run's ordinary share never
    # reached it and it came back `weak`. Given a third of a 270 s run it was
    # strong only as its clock ran out, so it gets more than half: the
    # signature is close to unique, and the rest still run after it.
    elif (stats.unique_letters == 25 and stats.length % 2 == 1
          and stats.ic < BIFID_PRIORITY_MAX_IC):
        for index, stage in enumerate(ordered):
            if stage.name == "Bifid (unknown square)":
                others = sum(s.weight for s in ordered) - stage.weight
                boosted = replace(stage, weight=max(stage.weight, others * 1.25))
                ordered = [boosted] + ordered[:index] + ordered[index + 1:]
                break
    # Even length, all 25 letters and a doubled pair (Playfair never makes
    # one) is the Four-square's own shape test. 2023 10B, a chapter 10 B of
    # 4,348 letters, needs more than the ~16 s an ordinary deep share gives
    # it: it was `strong` on an idle laptop and twice `weak` beside five
    # other jobs. With a fractionated index of coincidence it goes first.
    elif (stats.ic < BIFID_PRIORITY_MAX_IC
          and foursquare.recognises(stats.letters)):
        for index, stage in enumerate(ordered):
            if stage.name == "Four-square":
                others = sum(s.weight for s in ordered) - stage.weight
                boosted = replace(stage, weight=max(stage.weight, others / 2))
                ordered = [boosted] + ordered[:index] + ordered[index + 1:]
                break
    return ordered


#: Below this index of coincidence an odd-length 25-letter text is treated as
#: fractionated. English sits near 0.066 under any substitution; 2016 7B's
#: Bifid is 0.049.
BIFID_PRIORITY_MAX_IC = 0.056


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


#: Fewest decoded letters before a Morse paste is solved as a ciphertext.
#: Below it no solver here can say anything, and the plain reading is all
#: there is.
MORSE_LAYER_MINIMUM_LETTERS = 40


def _solve_under_morse(normalized: NormalizedText, *, scorer: EnglishScorer,
                       effort: str, top: int, seed: int | None,
                       max_time: float | None,
                       stages: Sequence[Stage] | None) -> "AutoResult | None":
    """Decode a Morse paste and run the whole pipeline on the letters.

    Returns None when the decoded message is too short to solve, so the
    caller carries on as before. When the plain reading is already English
    it is the answer and nothing else is searched. Otherwise it is NOT
    offered: measured against the decoded letters it is the identity, and a
    best candidate that is the identity is reported as "does not appear to be
    encrypted", which is false of a message that arrived as Morse.
    """
    started = time.monotonic()
    decoded = encodings.decode_morse(normalized.original)
    letters = "".join(c for c in decoded.upper() if c.isalpha())
    if len(letters) < MORSE_LAYER_MINIMUM_LETTERS:
        return None
    marks = sum(1 for c in normalized.original if c in ".-")
    note = (f"{marks} marks read as {len(letters)} letters, then solved as a "
            "ciphertext")

    plain = Candidate(method="Morse code", key="international Morse",
                      score=scorer.score(letters), plaintext=letters,
                      diagnostics=annotate({}, letters, scorer))
    if plain.confidence() == "strong":
        # No identity guard: against the decoded letters the plain reading
        # IS the identity, but the input was the marks, and reading them is
        # the decryption.
        result = _empty_result(decoded, identity_guard=False)
        result.candidates.add(plain)
        result.stages.append(StageReport(
            "Morse code (outer layer)", "encoding", ran=True,
            seconds=time.monotonic() - started, candidates=1,
            best_score=plain.score, best_confidence="strong",
            note=f"{marks} marks read as {len(letters)} letters of English"))
        result.seconds = time.monotonic() - started
        return result

    remaining = (None if max_time is None
                 else max(max_time - (time.monotonic() - started), 0.05))
    inner = auto_solve(decoded, scorer=scorer, effort=effort, top=top,
                       seed=seed, max_time=remaining, stages=stages)
    result = _empty_result(decoded, like=inner)
    for candidate in inner.candidates.ranked():
        result.candidates.add(replace(
            candidate, method=f"Morse code, then {candidate.method}",
            diagnostics={**candidate.diagnostics, "outer_layer": "Morse"}))
    best = result.candidates.best()
    result.stages = [StageReport(
        "Morse code (outer layer)", "encoding", ran=True,
        seconds=time.monotonic() - started, candidates=len(result.candidates),
        best_score=best.score if best else None,
        best_confidence=best.confidence() if best else None,
        note=note)] + list(inner.stages)
    result.seconds = time.monotonic() - started
    return result


def _empty_result(text: str, *, like: "AutoResult | None" = None,
                  identity_guard: bool = True) -> "AutoResult":
    """An empty result over *text*, copying the bookkeeping of *like*."""
    normalized = normalize(text)
    result = AutoResult(
        normalized=normalized,
        stats=like.stats if like is not None else analyse(normalized),
        candidates=CandidateSet(
            source_letters=normalized.letters if identity_guard else None),
        effort=like.effort if like is not None else "normal",
        time_budget=like.time_budget if like is not None else None,
        budget_exhausted=like.budget_exhausted if like is not None else False,
    )
    if like is not None:
        result.non_prose_block = like.non_prose_block
        result.structure = like.structure
    return result


def auto_solve(
    source: str | NormalizedText,
    *,
    scorer: EnglishScorer | None = None,
    effort: str = "normal",
    top: int = 10,
    seed: int | None = None,
    max_time: float | None = None,
    stages: Sequence[Stage] | None = None,
) -> AutoResult:
    """Run the whole pipeline and return every candidate it found.

    Parameters
    ----------
    effort:
        ``"fast"``, ``"normal"`` or ``"deep"``. See the module docstring.
    max_time:
        Overall wall-clock budget in seconds. Stages run in order until it is
        spent; the remainder are reported as skipped. ``None`` means no limit
        beyond what the effort level implies.
    seed:
        Makes every randomised search reproducible.
    """
    if effort not in EFFORT_LEVELS:
        raise ValueError(
            f"Unknown effort level {effort!r}. "
            f"Choose one of: {', '.join(EFFORT_LEVELS)}."
        )

    engine = scorer or default_scorer()
    normalized = normalize(source) if isinstance(source, str) else source
    stats = analyse(normalized)

    # Taken from the input as it arrived. A non-prose block can be cut out
    # below, and the cut re-normalises the LETTERS alone -- which would leave
    # a digit-bearing message looking as though it never had a digit in it,
    # and switch the confidence cap off on the exact input it exists for.
    pasted = normalized.inventory
    symbol_stream = normalized.symbols

    result = AutoResult(
        normalized=normalized,
        stats=stats,
        # Telling the candidate set what the ciphertext was lets it recognise
        # a "decryption" that handed the input straight back.
        candidates=CandidateSet(source_letters=normalized.letters),
        effort=effort,
        time_budget=max_time,
    )

    spent = 0.0
    if encodings.is_morse(normalized.original):
        # Morse is a NOTATION, and setters put a cipher underneath it. 2023
        # 6B (6,816 marks, a period-5 Vigenere) and 7B (1,515 marks, a
        # 7-column transposition) were read below as a fixed-length code cut
        # in threes and came back `weak` and `promising`; even a PLAIN Morse
        # message did, because the encodings stage sits behind the
        # letterless-input exit and never ran. Read the marks first, then
        # solve the letters as a ciphertext in their own right.
        layered = _solve_under_morse(
            normalized, scorer=engine, effort=effort, top=top, seed=seed,
            max_time=max_time, stages=stages)
        if layered is not None:
            return layered

    if bitplanes.detect(normalized) is not None:
        # Exact recognition (every plane of a word the same length), and a
        # three-mark stream that would otherwise go to Trifid: 2016 8B did.
        started = time.monotonic()
        found = bitplanes.solve(
            normalized, scorer=engine, top=top, seed=seed,
            time_budget=max_time / 2 if max_time is not None else 60.0)
        ranked = found.ranked()[:top]
        result.candidates.extend(ranked)
        best = result.candidates.best()
        spent = time.monotonic() - started
        result.stages.append(StageReport(
            "Bit-plane word code", "substitution", ran=True,
            seconds=spent, candidates=len(ranked),
            best_score=best.score if best else None,
            best_confidence=best.confidence() if best else None,
            note="each word written one bit position at a time",
        ))
        if best is not None and best.confidence() == "strong":
            return result

    if fixed_codes.readings(normalized):
        # Checked before Trifid: a code of six marks read in threes looks
        # like a ternary stream (2024 9B went there and failed).
        started = time.monotonic()
        found = fixed_codes.solve(
            normalized, scorer=engine, top=top, seed=seed,
            time_budget=max_time / 2 if max_time is not None else 60.0)
        ranked = found.ranked()[:top]
        result.candidates.extend(ranked)
        best = result.candidates.best()
        spent = time.monotonic() - started
        result.stages.append(StageReport(
            "Fixed-length code", "substitution", ran=True,
            seconds=spent, candidates=len(ranked),
            best_score=best.score if best else None,
            best_confidence=best.confidence() if best else None,
            note="equal-length mark codes read as letters",
        ))
        if best is not None and best.confidence() == "strong":
            return result

    shuffle = shuffled_units.detect(normalized)
    if shuffle is not None:
        # Units of three marks shuffled in fixed blocks also pass for a
        # ternary stream (2024 10B), so this too goes before Trifid.
        started = time.monotonic()
        found = shuffled_units.solve(
            normalized, scorer=engine, top=top, seed=seed,
            time_budget=max_time / 2 if max_time is not None else 60.0)
        ranked = found.ranked()[:top]
        result.candidates.extend(ranked)
        best = result.candidates.best()
        took = time.monotonic() - started
        spent += took
        result.stages.append(StageReport(
            "Shuffled mark code", "substitution", ran=True,
            seconds=took, candidates=len(ranked),
            best_score=best.score if best else None,
            best_confidence=best.confidence() if best else None,
            note=f"blocks of {shuffle.period} marks, {len(shuffle.groups)} units each",
        ))
        if best is not None and best.confidence() == "strong":
            return result

    if trifid.recognise(normalized):
        started = time.monotonic()
        found = trifid.solve(normalized, scorer=engine, top=top, seed=seed,
                             time_budget=(max(max_time - spent, 0.05)
                                          if max_time is not None else 60.0))
        ranked = found.ranked()[:top]
        result.candidates.extend(ranked)
        best = result.candidates.best()
        result.stages.append(StageReport(
            "Trifid (ternary stream)", "fractionating", ran=True,
            seconds=time.monotonic() - started, candidates=len(ranked),
            best_score=best.score if best else None,
            best_confidence=best.confidence() if best else None,
            note="three-symbol stream; all six trit mappings considered",
        ))
        return result

    if normalized.is_empty:
        # NOTE: A LETTERLESS PASTE IS NOT AN EMPTY PASTE. A Polybius, Nihilist or
        # straddling-checkerboard ciphertext is ALL DIGITS -- the digits are
        # the message, not decoration around it. This early exit used to end
        # the solve before a single stage ran, and 2023 challenge 8B was
        # "refused" in 0.0 seconds because of it: 2,714 digits over five
        # symbols, a plain 5x5 square, which `polybius.solve_unknown_square`
        # cracks in seven seconds at `strong` when it is simply handed the
        # stream. The capability was already here; nothing reached it.
        #
        # Same family as the digits-stripped defect fixed on 18 Aug. That one
        # threw digits away when letters were present; this one threw the
        # whole message away when they were not.
        digits = "".join(c for c in symbol_stream if c.isdigit())
        distinct = set(digits)
        # NOTE: An ODD count must not refuse the message. Requiring an even length
        # looked obviously right and threw away two more real challenges:
        # 2024 7B (2,315 digits) and 8B (3,025), both plain five-symbol
        # squares. Hand-copied competition material loses or gains a symbol
        # routinely, and the last digit of an odd stream is simply an
        # incomplete pair -- dropping THAT one is safe, where dropping a
        # leading one would misalign every pair after it. The oddity is
        # reported in the stage note rather than hidden.
        odd = len(digits) % 2
        usable = digits[:len(digits) - odd]
        if len(usable) >= 100 and 2 <= len(distinct) <= 6:
            started = time.monotonic()
            found = polybius.solve_unknown_square(usable, top=top, seed=seed)
            ranked = found.ranked()[:top]
            for candidate in ranked:
                result.candidates.add(candidate)
            best = result.candidates.best()
            result.stages.append(StageReport(
                "Polybius (digit stream)", "fractionating", ran=True,
                seconds=time.monotonic() - started, candidates=len(ranked),
                best_score=best.score if best else None,
                best_confidence=best.confidence() if best else None,
                note=(f"{len(digits)} digits over {len(distinct)} symbols; "
                      "read as coordinate pairs"
                      + (" (odd count: the final unpaired digit was left out)"
                         if odd else "")),
            ))
            if best is None or best.confidence() != "strong":
                # The same digits with the coordinates written as two blocks
                # rather than interleaved. 2024 8B (3,026 digits) came back
                # `weak` from the square above in five seconds and the branch
                # returned; `seriated` reads it at `strong` in three. Its
                # detector looks at thirteen split positions, so asking costs
                # nothing on an interleaved square. It is handed every digit:
                # it allows for a stray symbol itself.
                started = time.monotonic()
                found = seriated.solve(digits, scorer=engine, top=top,
                                       seed=seed)
                ranked = found.ranked()[:top]
                for candidate in ranked:
                    result.candidates.add(candidate)
                best = result.candidates.best()
                result.stages.append(StageReport(
                    "Polybius (split coordinates)", "fractionating", ran=True,
                    seconds=time.monotonic() - started,
                    candidates=len(ranked),
                    best_score=best.score if best else None,
                    best_confidence=best.confidence() if best else None,
                    note=("first coordinates written as one block, then the "
                          "second" if ranked else
                          "no split near the middle pairs the digits as "
                          "letters"),
                ))
            return result
        # The other all-digit family named above. A Nihilist message is sums
        # running up to 110, so its digit stream uses all ten digits and
        # never reaches the branch above, and only the token boundaries make
        # it readable -- which is why the solver is handed the paste itself
        # rather than the digits. It refuses anything that is not a Nihilist
        # stream, so trying it on other numbers costs almost nothing.
        numbers = nihilist.parse(normalized.original)
        if len(numbers) >= nihilist.MINIMUM_TOKENS:
            started = time.monotonic()
            found = nihilist.solve(
                normalized, top=top, seed=seed,
                **({"time_budget": max_time} if max_time else {}))
            ranked = found.ranked()[:top]
            for candidate in ranked:
                result.candidates.add(candidate)
            best = result.candidates.best()
            result.stages.append(StageReport(
                "Nihilist (number stream)", "fractionating", ran=True,
                seconds=time.monotonic() - started, candidates=len(ranked),
                best_score=best.score if best else None,
                best_confidence=best.confidence() if best else None,
                note=(f"{len(numbers)} numbers; the period and the additive "
                      "key were deduced, not searched" if ranked else
                      f"{len(numbers)} numbers, but no period and key "
                      "decode all of them as a Nihilist cipher"),
            ))
            return result
        result.stages.append(StageReport(
            "input check", "none", ran=False,
            note="the input contains no letters, so nothing was attempted",
        ))
        return result

    # A stretch that was never prose has to come out before anything is
    # searched, not merely be excused afterwards. MEASURED on the 2017
    # challenge 5A: with its 1,500-letter enciphered tile frieze still in
    # place, a key that was wrong everywhere scored -1.52 per letter against
    # the CORRECT key's -2.07, because the correct one had to carry the
    # tiles. No number of restarts could reach the right answer; taking the
    # block out found it immediately.
    block = find_low_alphabet_block(normalized.letters)
    full_letters = normalized.letters
    if block is not None:
        start, end = block
        prose = normalized.letters[:start] + normalized.letters[end:]
        if len(prose) >= 200:
            normalized = normalize(prose)
            stats = analyse(normalized)
            result.normalized = normalized
            result.stats = stats
            result.candidates = CandidateSet(source_letters=normalized.letters)
            result.non_prose_block = (start, end)

    plan = list(stages) if stages is not None else build_stages(effort, top, seed)
    plan = order_stages(plan, stats)

    started = time.monotonic()
    deadline = started + max_time if max_time is not None else None
    total_weight = sum(stage.weight for stage in plan) or 1.0
    #: Each stage's report beside the candidate its headline describes, so the
    #: table can be brought back into step if a cap is applied afterwards.
    reported: list[tuple[StageReport, Candidate]] = []

    for index, stage in enumerate(plan):
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            result.budget_exhausted = True
            result.stages.append(StageReport(
                stage.name, stage.family, ran=False,
                note="time budget exhausted before this stage",
            ))
            continue

        options = dict(stage.options)
        if deadline is not None:
            # Share what is left in proportion to the remaining stages'
            # weights, so one expensive search cannot eat the whole budget.
            remaining_weight = sum(s.weight for s in plan[index:]) or 1.0
            share = (deadline - now) * (stage.weight / remaining_weight)
            options["time_budget"] = max(0.05, share)

        stage_started = time.monotonic()
        try:
            found = stage.run(normalized, scorer=engine, **options)
        except TypeError as error:
            # A solver that does not accept time_budget is not a failure --
            # retry without it rather than losing the stage.
            if "time_budget" in options and "time_budget" in str(error):
                options.pop("time_budget")
                found = stage.run(normalized, scorer=engine, **options)
            else:
                result.stages.append(StageReport(
                    stage.name, stage.family, ran=False,
                    note=f"error: {error}",
                ))
                continue
        except Exception as error:  # a broken solver must not kill the run
            result.stages.append(StageReport(
                stage.name, stage.family, ran=False,
                note=f"error: {type(error).__name__}: {error}",
            ))
            continue

        elapsed = time.monotonic() - stage_started
        produced = list(found.ranked()) if found else []
        # Stamped here rather than inside every solver: the pipeline knows
        # which view it handed the stage, and the solvers should not have to
        # agree about a convention none of them owns.
        for candidate in produced:
            candidate.diagnostics["reads"] = stage.reads
            if "time_budget" in options:
                candidate.diagnostics["stage_time_budget"] = options["time_budget"]
        result.candidates.extend(produced)

        note = ""
        for candidate in produced[:1]:
            if candidate.diagnostics.get("time_budget_hit"):
                note = "search cut short by the clock"
        extra_notes = getattr(found, "notes", ())
        if extra_notes:
            note = (note + "  " if note else "") + "; ".join(extra_notes)

        best = produced[0] if produced else None
        report = StageReport(
            stage.name, stage.family, ran=True, seconds=elapsed,
            candidates=len(produced),
            best_score=best.score if best else None,
            best_confidence=best.confidence() if best else None,
            note=note,
        )
        result.stages.append(report)
        if best is not None:
            reported.append((report, best))

    if result.non_prose_block is not None:
        start, end = result.non_prose_block
        for candidate in result.candidates.ranked():
            candidate.diagnostics["non_prose_block"] = (
                f"letters {start}-{end} of the message use too few distinct "
                "letters to be prose and were set aside before searching; "
                "they are probably a key, a number run, or steganography, "
                "and the reading above covers the rest"
            )
        _restore_block(result.candidates, full_letters, start, end)

    # A letters-only reading of a stream that is mostly not letters is a
    # reading of half a message, and no score can know that. The stage that
    # read the letters view is the only place that does, so this is where the
    # label is weakened -- for the library and the `auto` command as well as
    # for the paste screen, which is the point: one screen's routing fix is
    # not a guard.
    if _inventory_is_material(pasted):
        discarded = (
            f"{pasted.digits} of {pasted.symbols} symbols in this message are "
            "digits and were not part of this reading"
        )
        for candidate in result.candidates.ranked():
            if candidate.diagnostics.get("reads") != "symbols":
                candidate.diagnostics["confidence_cap"] = "weak"
                candidate.diagnostics["discarded_symbols"] = discarded
        # The stage table is written inside the loop, before the cap exists.
        # Left alone it says `promising` directly above a ranked candidate
        # that reads `weak`, and one screen must not say two things.
        for report, best in reported:
            report.best_confidence = best.confidence()

    _add_block_order_readings(result.candidates, engine)
    _add_reversed_readings(result.candidates, engine)

    if len(symbol_stream) >= paired.MINIMUM_SYMBOLS:
        result.structure = paired.recognise(symbol_stream)

    result.seconds = time.monotonic() - started
    if deadline is not None and time.monotonic() >= deadline:
        result.budget_exhausted = True
    return result


#: How much better, per letter, a backwards reading must score before it is
#: offered. Generous, because the difference is not subtle when it is real:
#: measured on the case that prompted this, -1.999 forwards against -1.176
#: backwards, a gap of 0.82.
REVERSAL_MARGIN = 0.25

#: Candidates checked for a backwards reading. The check is one extra score
#: each, which is nothing beside the searches that produced them, but there
#: is no point running it over a long tail of readings nobody will look at.
REVERSAL_DEPTH = 10


def _restore_block(candidates: CandidateSet, full_letters: str,
                   start: int, end: int) -> None:
    """Read the set-aside block with each substitution key, and record it.

    The block is cut out so the search can find the key, but it is part of
    the message: 2017 5A's published decrypt includes its 1,500 letters of
    tiles, read with the same key, and a reading that leaves them out graded
    63%. A monoalphabetic key applies letter by letter, so the whole message
    can be read once the key is known. The full reading goes in
    ``diagnostics["full_plaintext"]``; the plaintext and its score stay those
    of the prose, which is what the key was judged on. Other methods are left
    alone, since a transposition or a periodic key cannot be carried across a
    cut.
    """
    for candidate in candidates.ranked():
        if not candidate.method.startswith(substitution.METHOD):
            continue
        key = str(candidate.key)
        if not key.startswith("key=") or len(key) != 30:
            continue
        mapping = dict(zip(ALPHABET, key[4:]))
        prose = full_letters[:start] + full_letters[end:]
        if "".join(mapping.get(c, c) for c in prose) != candidate.plaintext:
            continue
        candidate.diagnostics["full_plaintext"] = "".join(
            mapping.get(c, c) for c in full_letters)


#: How much better, per letter, a block permutation's reading must score with
#: its blocks in reverse order before that order is offered. Only the joins
#: between blocks change, so the signal is small: +0.071 on 2016 4B (period
#: 25), against -0.07 to -0.41 on correctly ordered archive decrypts at
#: periods 5 to 24.
BLOCK_ORDER_MARGIN = 0.02


def _add_block_order_readings(
    candidates: CandidateSet, engine: EnglishScorer
) -> None:
    """Offer a block permutation's reading with its blocks the other way round.

    2016 challenge 4B wrote its message backwards and then shuffled every
    block of 25 letters the same way. Its length is a multiple of 25, so a
    key exists that reads every block FORWARDS, and the solver found it: each
    block was right and the blocks ran from the end of the letter to its
    start. That came back `strong`, and the release runner's answer check
    passed it, because every block is fluent. Against the published decrypt
    it was 3.6%. Reading the whole text backwards does not help (that undoes
    the order inside each block as well), so the block order is tried on its
    own.

    Only full blocks are reordered. With a ragged tail no single key gives
    this reading, so it is not offered. Like the reversal check, the reading
    is ADDED and the ranking decides.
    """
    for candidate in candidates.top(REVERSAL_DEPTH):
        if not candidate.method.startswith(permutation.METHOD):
            continue
        size = candidate.diagnostics.get("period")
        if not isinstance(size, int) or size < 2:
            continue
        text = candidate.plaintext
        if len(text) % size or len(text) // size < 3:
            continue
        blocks = [text[i:i + size] for i in range(0, len(text), size)]
        reordered = "".join(blocks[::-1])
        gain = engine.normalised(reordered) - engine.normalised(text)
        if gain < BLOCK_ORDER_MARGIN:
            continue
        diagnostics = dict(candidate.diagnostics)
        annotate(diagnostics, reordered, engine)
        diagnostics["block_order_reversed"] = True
        diagnostics["block_order_gain_per_letter"] = round(gain, 3)
        diagnostics["note"] = (
            "every block read forwards but the blocks ran from the end; the "
            "message was written backwards before it was enciphered"
        )
        candidates.add(Candidate(
            method=f"{candidate.method} (blocks in reverse order)",
            key=candidate.key,
            score=engine.score(reordered),
            plaintext=reordered,
            diagnostics=diagnostics,
            display=group_text(reordered) if candidate.display else None,
        ))


def _add_reversed_readings(
    candidates: CandidateSet, engine: EnglishScorer
) -> None:
    """Offer the backwards reading of a candidate when it is the better one.

    Writing the message backwards is a real competition trick, and it was
    found here by running the tool against the published National Cipher
    Challenge archive rather than against anything invented for a test. The
    2018 challenge 8A ciphertext decrypted correctly and then read

        MQYRAMNIAGAREHTEGOTKROWOTOTINUTROPPOEHTEVAHEWEPOHYUO

    at -1.999 per letter with 31 per cent word coverage, so the pipeline
    called it `weak` and moved on. Backwards it is -1.176 with 73 per cent:
    OUY HOPE WE HAVE THE OPPORTUNIT[Y] TO WORK TOGETHER AGAIN MARY. The
    decryption was correct and the answer was already on the screen; nothing
    thought to read it the other way round.

    The reversed reading is ADDED rather than substituted, so both are in
    the ranking and the ranking decides. A margin keeps it quiet: English read
    backwards still scores far worse than English, so a real reversal shows
    up as a large gap rather than a close call.
    """
    for candidate in candidates.top(REVERSAL_DEPTH):
        if candidate.diagnostics.get("plaintext_reversed"):
            continue
        backwards = candidate.plaintext[::-1]
        if len(backwards) < 20:
            continue
        gain = engine.normalised(backwards) - engine.normalised(
            candidate.plaintext
        )
        if gain < REVERSAL_MARGIN:
            continue
        # Re-derive the evidence for the text we are actually offering. The
        # first version of this copied the forward candidate's diagnostics
        # and kept its word_coverage, so a perfect reading of the 2018 8A
        # message was judged on the gibberish it came from -- 0.214 coverage
        # against its real 0.9 -- and came back `weak`. Confidence reads
        # these fields, so stale ones are not cosmetic.
        diagnostics = dict(candidate.diagnostics)
        annotate(diagnostics, backwards, engine)
        diagnostics["plaintext_reversed"] = True
        diagnostics["reversal_gain_per_letter"] = round(gain, 3)
        diagnostics["note"] = (
            "the decryption read backwards; the message was written in "
            "reverse before it was enciphered"
        )
        candidates.add(Candidate(
            method=f"{candidate.method} (plaintext reversed)",
            key=candidate.key,
            score=engine.score(backwards),
            plaintext=backwards,
            diagnostics=diagnostics,
        ))


def quick_triage(source: str | NormalizedText) -> str:
    """A few seconds of cheap checks, for deciding what to do next.

    Runs the statistics and the trivially cheap ciphers only. Useful when a
    new ciphertext arrives and you want to know whether it is a five-minute
    problem or a two-hour one.
    """
    result = auto_solve(source, effort="fast", top=3, max_time=10.0)
    lines = [summarise(result.stats), ""]
    for hypothesis in result.stats.hypotheses[:3]:
        lines.append(f"  {hypothesis.confidence:<9} {hypothesis.family}")
    best = result.candidates.best()
    lines.append("")
    if best is not None and best.confidence() in {"strong", "promising"}:
        lines.append(f"A cheap attack already looks {best.confidence()}: "
                     f"{best.method} {best.key}")
        lines.append(f"  {best.preview()}")
    else:
        lines.append("No cheap attack worked. Run the full pipeline.")
    return "\n".join(lines)
