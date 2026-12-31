# cipher_tool

[![tests](https://github.com/Leo-Y-Zhang/CipherTool/actions/workflows/ci.yml/badge.svg)](https://github.com/Leo-Y-Zhang/CipherTool/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)](pyproject.toml)
[![licence](https://img.shields.io/badge/licence-proprietary%20source--available-lightgrey)](LICENSE)

An offline classical cryptanalysis toolkit in pure Python, written from scratch
for a team entering the National Cipher Challenge.

We wrote every cipher and attack here. The toolkit has no
runtime dependencies, uses no third-party cryptanalysis code and never touches
the network. See [RULES_COMPLIANCE.md](RULES_COMPLIANCE.md).
What it promises and what could go wrong: [PRINCIPLES.md](PRINCIPLES.md).

---

# Getting it running on a new laptop

Three steps. There is nothing to install and no dependencies to fetch.

### Step 1 -- get Python (once per computer)

Check whether you already have it. Open a terminal and type:

```
python --version
```

If it prints `3.10` or higher, skip to step 2. If it says "not found" or
prints an older version, install it from
**<https://www.python.org/downloads/>**.

> **Windows users:** on the very first installer screen, tick
> **"Add python.exe to PATH"** before clicking Install. If you miss it, the
> launcher will not find Python and you will have to run the installer again.

### Step 2 -- download this repository

Either download the ZIP from the green **Code** button on GitHub and unzip
it, or, if you have git:

```
git clone https://github.com/Leo-Y-Zhang/CipherTool.git
```

### Step 3 -- double-click the launcher

Windows: press the Windows key, type Cipher Tool, press Enter, paste, then press Enter on a blank line; the answer is copied for you.

For that Windows shortcut, create a shortcut to `cipher_tool.bat`, name it
`Cipher Tool`, and place it in the Start menu folder (press Win+R and enter
`shell:programs`) once. You can also double-click the launcher directly:

| Your computer | Double-click this file |
|---|---|
| **Windows** | `cipher_tool.bat` |
| **Mac** | `cipher_tool.command` |
| **Linux** | `cipher_tool.sh` |

It asks you to paste the ciphertext. Paste it in -- **any layout, any
number of lines** -- then press **Enter on a blank line**. It solves it and
prints the plaintext:

```
  Paste your ciphertext below, then press Enter on a BLANK line.

WKHUH LVQRW KLQJV RIDWD OWRFK
DUDFW HUDVK DOIIL QLVKH GWDVN

  Read 50 symbols: 50 letters. Working...

========================================================================
BEST ANSWER  (scores as clear English)
========================================================================

  THEREISNOTHINGSOFATALTOCHARACTERASHALFFINISHEDTASK

------------------------------------------------------------------------
  Cipher      : Caesar shift
  Key         : shift=3
  Confidence  : strong  (a heuristic, not a verdict)
  Words found : THERE, NOTHING, THINGS, FINISHED
  Agreed by   : Caesar shift, Affine, Vigenere

  READ IT BEFORE YOU SUBMIT IT. This is the best-scoring guess, not a
  proven answer.
```

The exact decrypted letters are copied to your system clipboard, without
line breaks or guessed spacing. A status line says whether copying worked.
Use `paste --no-copy` to opt out; if no clipboard tool is installed or the
clipboard is unavailable, the answer still prints normally. Windows uses
`clip`, macOS uses `pbcopy`, and Linux tries `wl-copy` then
`xclip -selection clipboard`.

Paste the next message directly, or press Enter on a blank line to quit:

```
Paste the next message (or press Enter on a blank line to quit)
[c] copy the answer    [n] new message    [q] quit
```

**You do not have to ask it to try harder.** If the first pass does not read
as clear English the paste screen climbs `fast` to `normal` to `deep` on its
own, announcing each step, and stops only when a reading scores `strong` or
the search is exhausted or its overall time budget runs out (120 seconds
per message by default; `paste --max-time 30` changes it). Above the answer,
one summary line shows elapsed time, cipher family and key. Type `harder`
to push it further within the remaining budget, or `s` for the command shell.
The typed commands `a` (all candidates), `w` (statistics), and `f` (save)
also remain available.

**Paste another ciphertext straight at that prompt** and it is taken as a
new message rather than a menu key -- you do not have to press `n` first.
Anything else it does not recognise it says so, instead of quietly doing
something you did not ask for.

**If it cannot solve your message it says so**, rather than dressing up its
best guess as an answer:

```
BEST ANSWER  (WEAK -- this is probably NOT the plaintext)
  ...
  ... showing the first 240 letters only. Press [a] for the full text of
  every candidate.
  ...
  This did not score like English, and the search is now exhausted. Check
  the transcription, or use [s] and a crib from the story -- 'crib THE' --
  which is worth more than more searching.
```

A reading it does not believe is shown as a preview, not poured out in full:
a screenful of gibberish under the word ANSWER reads like an answer, and
buries the line that tells you what to do next.

**If your message is numbers rather than letters** -- a Polybius square, or
Morse, hex, binary or Base64 -- paste it anyway. The screen runs the solvers
that read a symbol stream and gives you the plaintext, including recovering a
keyed Polybius square nobody supplied. Only when nothing can read it does it
explain what it saw and name the commands to try. It never tells you that you
pasted nothing.

**If your message MIXES letters and digits**, the screen says so before it
starts:

```
  Read 1251 symbols: 891 letters and 360 digits. Working...
```

and it takes that same symbol-reading path instead of throwing the digits
away. This is not a nicety. A message of 1,251 symbols, 891 of them letters,
used to print `Read 891 letters`, lose its digits in silence, and come back as
a monoalphabetic substitution labelled `promising` -- an answer to half a
message, with nothing on the screen saying so. When the symbol path cannot
read it either, the screen refuses and names what it recognised: two
alternating alphabets, 13 ranks and 4 suits, a 52-card deck, every pair of
symbols one card, and where the alternation breaks. The letters-only reading
is still there behind `[l]`, labelled as not an answer.

**On a Mac**, the very first time, macOS will refuse to open a downloaded
script. Right-click `cipher_tool.command`, choose **Open**, then click
**Open** in the dialog. After that, double-clicking works normally. If Finder
says it is not executable, run this once in Terminal:

```
chmod +x cipher_tool.command
```

The launcher also takes commands directly, if you prefer a terminal:

```
cipher_tool.bat analyse message.txt          (Windows)
./cipher_tool.command analyse message.txt    (Mac)
```

### Optional -- install it as a proper command

Only if you want to type `cipher_tool` from anywhere:

```
python -m pip install -e .
cipher_tool analyse message.txt
```

### Check it works

```
python run_tests.py
```

You should see 1,766 tests pass, plus roughly 3,000 subtests.
Budget half an hour on a laptop: measured at 33 minutes 19 seconds on a
machine that was busy with something else at the time, and 27 minutes 34
seconds earlier the same evening. Nearly all of it is the randomised
climbs, which are slow on purpose -- an earlier version of this line said
two minutes and had been wrong for several releases, and the line after
that said 15 minutes 42 seconds and went stale the same way. Re-measure
it rather than trusting it.

The count above was taken from the loader rather than from a run
(`defaultTestLoader.discover(...).countTestCases()`), and the timings are
the older ones: the machine was running a sixteen-worker job at the time
and any figure measured against that would have been a description of the
load, not of the suite.

---

## Contents

- [Getting it running on a new laptop](#getting-it-running-on-a-new-laptop)
- [Five-minute tour](#five-minute-tour)
- [The competition workflow](#the-competition-workflow)
- [Commands](#commands)
- [What is implemented](#what-is-implemented)
- [How the cryptanalysis works](#how-the-cryptanalysis-works)
- [What we wrote ourselves](#what-we-wrote-ourselves)
- [Reading the output honestly](#reading-the-output-honestly)
- [Limitations](#limitations)
- [Testing](#testing)
- [Project layout](#project-layout)

---

## Five-minute tour

Put a ciphertext in a file, five-letter groups and all:

```
$ cat message.txt
WKHUH LVQRW KLQJV RIDWD OWRFK DUDFW HUDVK DOIIL QLVKH GWDVN
```

**Look at it first.** `analyse` measures the text and suggests what to try.
It never claims to have identified the cipher.

```
$ cipher_tool analyse message.txt
```

**Then let the pipeline try everything cheap:**

```
$ cipher_tool auto message.txt --fast
```

**Or attack one family directly:**

```
$ cipher_tool caesar message.txt --all
$ cipher_tool vigenere message.txt --evidence
$ cipher_tool substitution message.txt --restarts 40 --seed 1
```

**Work interactively when you are exploring:**

```
$ cipher_tool shell message.txt
cipher> analyse
cipher> vigenere --key-length 7
cipher> crib THE
cipher> top 10
cipher> auto deep
```

## The competition workflow

This is the order we actually use when a round opens.

**1. Save the ciphertext and write down the story.**

```bash
cipher_tool context message.txt --add people="Admiral Tarrow"
cipher_tool context message.txt --add places="Portsmouth"
cipher_tool context message.txt --add phrases="MEET AT MIDNIGHT"
```

Names and places from the story are the best cribs and the best key guesses
you will get. The toolkit cannot find them; you can.

**2. Measure before you attack.**

```bash
cipher_tool analyse message.txt
```

Read the Index of Coincidence and the chi-squared figure. Those two numbers
usually tell you which half of the toolkit you need. Read the heuristics, but
treat them as suggestions.

**3. Spend thirty seconds on the cheap stuff.**

```bash
cipher_tool auto message.txt --fast
```

Part A of a round is frequently a Caesar, Atbash or affine cipher, and this
finishes in seconds.

**4. Attack the indicated family properly.**

```bash
cipher_tool substitution message.txt --restarts 60 --seed 1 --full
cipher_tool vigenere message.txt --max-key-length 24 --full
cipher_tool transposition message.txt --full
```

**5. Bring in what you know.**

```bash
cipher_tool crib message.txt "TARROW"
cipher_tool substitution message.txt --map Q=E --map X=T --restarts 60
```

A crib from the story is worth more than an hour of extra search.

**6. When you are stuck, go deep and go away.**

```bash
cipher_tool auto message.txt --deep --max-time 600 --top 20 --output run.txt
```

**7. Read the plaintext before you submit it.** The toolkit ranks guesses. A
human decides. Nothing here submits anything to anyone.

## Commands

Every command except `model` and `paste` takes a file, or `--text "..."`, or
`-` for standard input.

### Inspection

| Command | What it does |
|---|---|
| `show FILE` | print the original input and the normalised letters side by side |
| `analyse FILE` | full statistical report and heuristic family suggestions |
| `model` | describe the English scoring model and where it came from |

### Monoalphabetic

| Command | Notes |
|---|---|
| `caesar FILE [--shift N] [--all] [--encrypt]` | `--all` ranks every one of the 26 shifts |
| `atbash FILE [--encrypt]` | fixed key, nothing to search |
| `affine FILE [-a A -b B] [--encrypt]` | brute-forces all 312 valid keys |
| `substitution FILE [--restarts N] [--map C=P] [--key KEY] [--words LIST]` | hill climbing with restarts |
| `keyword FILE [--key WORD] [--words LIST] [--reverse]` | keyword alphabets |

### Polyalphabetic

| Command | Notes |
|---|---|
| `vigenere FILE [--key K] [--key-length N] [--max-key-length N] [--evidence]` | `--evidence` shows the key-length reasoning only |
| `beaufort FILE [--key K] [--variant]` | Beaufort and variant Beaufort |
| `autokey FILE [--primer P] [--mode plaintext\|ciphertext]` | both autokey kinds |

### Transposition

| Command | Notes |
|---|---|
| `railfence FILE [--rails N] [--offset N]` | exhaustive over rail counts up to 20 |
| `columnar FILE [--key WORD] [--max-key-length N] [--complete]` | |
| `permutation FILE [--key WORD] [--period N]` | one fixed shuffle inside every block |
| `stacked FILE [--width N] [--period N]` | a polyalphabetic with a transposition laid over it |
| `transposition FILE [--routes]` | every family at once; `--routes` lists the routes, and needs no file |

### Digraphic and fractionating

| Command | Notes |
|---|---|
| `polybius FILE [--key WORD] [--square LETTERS]` | 5x5 and 6x6; the search reads the labels from the ciphertext |
| `homophonic FILE [--slots uniform] [--unit 2]` | more symbols than letters; refuses below 6 units per symbol |
| `bifid FILE [--key WORD] [--period N]` | period variant supported |
| `playfair FILE [--key WORD] [--check]` | `--check` validates formatting only |
| `hill FILE [--matrix 3,3,2,5] [--key HILL] [--crib TEXT]` | 2x2 and 3x3 |
| `adfgvx FILE [--key WORD --transposition WORD] [--adfgx]` | ADFGVX and ADFGX; both keys given means decrypt |

### Everything else

| Command | Notes |
|---|---|
| `encodings FILE` | hex, binary, decimal ASCII, Base64, Morse -- labelled NOT encryption |
| `crib FILE "THE"` | where a guessed plaintext could sit, under each family |
| `context FILE [--add FIELD=VALUE]` | the team's story notes |
| `auto FILE [--fast\|--normal\|--deep]` | the whole pipeline; `solve` is an alias |
| `shell [FILE]` | interactive session |
| `paste` | the paste-and-solve screen the launchers open |

### Options shared by most commands

| Option | Meaning |
|---|---|
| `--top N` | how many candidates to show (default 5) |
| `--full` | print whole plaintexts rather than a preview |
| `--output FILE` | write the report to a file |
| `--seed N` | make a randomised search reproducible |
| `--max-time S` | stop searching after S seconds |
| `--quiet` | suppress the closing disclaimer |

**Supplying a key means "do this". Omitting it means "search".** Add
`--encrypt` to run a cipher forwards.

## What is implemented

**Monoalphabetic** -- Caesar, Atbash, affine, keyword alphabet, general
substitution.
**Homophonic substitution** -- more symbols than letters, such as a deck of
cards; refuses below six ciphertext units per symbol.
**Polyalphabetic** -- Vigenere, Beaufort, variant Beaufort, plaintext
autokey, ciphertext autokey.
**Transposition** -- rail fence (with offset), columnar (simple, complete and
double), **block permutation** (a fixed shuffle applied inside every block,
so no letter ever leaves its own block -- a family no columnar key can
express), route and grid transpositions including boustrophedon, spirals from
each corner, and diagonal reads.
**Digraphic and fractionating** -- Polybius (5x5 with I/J merged or Q
dropped, 6x6 alphanumeric, arbitrary labels including ADFGX), Bifid with
period, **Trifid** (keyed 3x3x3 cubes, letter ciphertext or raw
three-symbol streams, with period and cube recovery by simulated annealing),
**fixed-length mark codes** (every letter written as the same number of
marks, such as six of `|` `/` `\`, cut at the right length and read as a
substitution), **shuffled mark codes** (three-mark units shuffled in fixed
blocks, found from the marks that never repeat inside a unit),
**four-square** (two keyed 5x5 ciphertext squares, I/J merged, with
a ciphertext-only simulated annealing attack), Playfair (including the variant whose same-column pairs move along the row rather than down the column -- two thirds of a message reads the same either way, so the wrong rule produces fluent, wrong English that no amount of extra search would fix), Hill 2x2 and 3x3, **ADFGVX and ADFGX** (fractionation
through a keyed square followed by a columnar transposition -- the attack
recovers the transposition key AND rebuilds the square, so the answer can be
checked by hand), **Nihilist** (a Polybius square plus a repeating additive
key: the period and the key are DEDUCED rather than searched, because a sum of
two carry-free coordinates can never end in 1, and a wrong period leaves a
class of values that no single key can decode), and a **crossed-coordinate
digraph cipher** (a unit of two cells carrying one plaintext pair, each cell
holding one coordinate of each letter -- 576 cells that are really two
24-letter squares, which is why 48 unknowns can be recovered where 576 could
not), and a **split-coordinate Polybius** (every row coordinate written first
and every column coordinate after, rather than interleaved -- found by
splitting at the middle, because a true split fractionation has two halves of
equal length by construction).
**Stacked ciphers** -- **a periodic polyalphabetic with a columnar
transposition laid over it**, which is what "piling up ciphers" means in this
competition. Every other solver here attacks one cipher, and against a stack
each of them fails in the most misleading way available: the correct
intermediate answer is not English, so the scorer meant to recognise success
rejects it. This finds the shape from the index of coincidence taken INSIDE
each contiguous block -- a statistic the outer transposition cannot disturb
-- strips the polyalphabetic, and hands what is left to the columnar solver.
**Encodings** (not ciphers) -- hexadecimal, binary, decimal ASCII, Base64,
Morse.

Each has encryption, decryption and an attack, except stacked ciphers, which
have an attack only. Each attack returns ranked candidates with evidence.

## How the cryptanalysis works

Full detail with the mathematics is in [ALGORITHMS.md](ALGORITHMS.md). The
short version:

### English scoring is the engine

Every automatic attack works by proposing decryptions and asking "does this
look like English?". We answer that two ways at once:

1. **An order-3 interpolated Markov model** over letters, built at runtime
   from about 24,000 words of English prose we wrote ourselves and shipped in
   `src/cipher_tool/data/`. Each letter is scored by how likely it is given
   the three before it, backing off to shorter contexts so that ordinary
   English quadgrams our modest corpus never happened to contain are not
   scored as impossible.
2. **Word coverage** -- what fraction of the candidate can be cut into real
   words, computed by dynamic programming over every possible segmentation.

Two signals, because either alone can be fooled. Letter statistics cannot
tell true English from a near-miss key; word coverage cannot tell English
from a text stuffed with short accidental words. A candidate is only labelled
`strong` when both agree. Candidates are listed by that label first and then
by score per letter, so a reading that is shorter because the cipher packs two
symbols into each letter cannot win on its smaller total.

A third check asks whether the text is long enough for the search. Try enough
keys and any few letters turn into words: 73 of 300 random texts of 5 to 9
letters used to come back `strong`. Every solver now states how many keys it
had, and a reading that so many keys could find in random letters is held at
`promising`.
The same number is charged to each score before readings are ranked, so a
substitution with 26! keys cannot edge out a Caesar shift with 26 by getting one
rare letter wrong. `ALGORITHMS.md`, "Evidence against the number of keys", has
the reasoning and the measured false alarms and lost labels.

### Diagnosis before attack

Two measurements do most of the work:

- **Index of Coincidence** -- the chance two random letters from the text
  match. A cipher that only *relabels* letters leaves it unchanged (English
  ~0.067); a cipher that uses *several alphabets* flattens it towards random
  (0.0385).
- **Chi-squared against English letter frequencies** -- a cipher that only
  *moves* letters leaves it small; one that *changes* them makes it large.

| IC | chi-squared | Suggests |
|---|---|---|
| ~0.067 | small | transposition |
| ~0.067 | large | monoalphabetic substitution |
| ~0.040 | large | polyalphabetic, or digraphic/fractionating |

### Key lengths

For repeating-key ciphers we run three independent tests and show all three:
Kasiski examination on repeated ciphertext runs, mean Index of Coincidence of
the columns at each period, and how well each column fits a single Caesar
shift by chi-squared. When they agree, `analyse` reports that as one finding
with two supports -- not as two findings, which would overstate the evidence.

### Searches

Substitution and Playfair use hill climbing from many random restarts, and
report how many restarts converged on the same answer. Columnar uses
exhaustive permutation search where feasible and a greedy column-pairing
chain beyond that. Block permutation enumerates every permutation of block
sizes up to eight, which is affordable because the factorial is paid against
an eight-by-eight matrix of letter-pair statistics rather than against the
message; larger blocks are searched by restarts and hill climbing instead.
Caesar, Atbash, affine and rail fence (up to 20 rails) are searched
exhaustively, because their key spaces are tiny.

## What we wrote ourselves

All of it. In particular, the parts that would have been easy to import:

- the extended Euclidean algorithm and modular inverses (`affine.py`,
  `hill.py`)
- matrix determinant, adjugate and inverse modulo 26 (`hill.py`)
- Index of Coincidence, chi-squared fitting, Kasiski (`statistics.py`)
- the n-gram language model and its smoothing (`scoring.py`)
- word-segmentation dynamic programming (`scoring.py`)
- hill climbing with restarts (`substitution.py`, `playfair.py`)
- pattern-signature word matching (`patterns.py`)
- the English prose corpus itself (`data/corpus_*.txt`)

The only standard-library routine doing real work is `base64`, used to decode
Base64 -- a text encoding, not a cipher. `RULES_COMPLIANCE.md` explains why we
judged that acceptable and how to remove it if your reading of the rules
differs.

## Reading the output honestly

Every solve prints candidates like this one, from
`cipher_tool vigenere examples/02_vigenere.txt` with some evidence lines left
out:

```
Candidate 1
  Method:      Vigenere
  Key/config:  key=ORCHID
  Score:       -521.36 (-0.745 per letter)
  Confidence:  strong  [heuristic]
  Evidence:
    - chance: under 1 in 10^403 that one of 10^8.5 keys makes random letters read this well
    - kasiski_votes: 69
    - mean_column_ic: 0.0672
    - word_coverage: 0.9371
    - words_seen: MESSAGE, FOURTEENTH, REGRET, POSITION, ASSURANCE, REQUIRE
  Plaintext:   OYOUR MESSA GEOFT HEFOU RTEEN THIRE GRETT HATIA MNOTY ETINA POSIT IONTO G...
  Reading:     O your message of the fourteenth I regret that I am not yet in a position...
```

**Things to know about that output:**

- `Plaintext` is the decryption: every letter the attack produced, in the
  ciphertext's own five-letter grouping. **This is the line you submit.**
- `Reading` is the same letters with the spacing and the capitals put back, so
  a person can read them. It is the toolkit's opinion, not part of the
  decryption, and it only appears when the split is worth trusting. Names the
  lexicon does not know get split wrongly and stay lower case -- deliberately,
  because guessing which words are names was measured and produced **1,197
  wrong capitals for 172 right ones**. Sentence boundaries are not guessed at
  all: with no punctuation to go on, the best model tried scored 0.06-0.21
  precision at 0.02-0.09 recall. `readable.py` records both experiments.
- `Confidence` is a heuristic derived from measurements, never a verdict. The
  strongest label is `strong`. There is deliberately no `solved`.
- `Score` is a log probability. Compare it only between candidates over the
  *same* text. The per-letter figure is the comparable one: about `-0.90` for
  real English, about `-2.75` for random letters, and in between for a near
  miss or a wrong transposition.
- If the top two candidates are close, the report says so explicitly. That is
  the case where the number tells you nothing and you must read the text.
- `auto` lists every stage it ran **and every stage it skipped**, so the
  report never reads as "we tried everything" when it did not.

**A candidate is solved when a human reads it and it makes sense.** Not
before.

## Limitations

Stated plainly, because a tool that hides its weaknesses wastes your time.

- **Short texts defeat statistics.** Below roughly 100 letters, IC and
  chi-squared are noise. `analyse` says so and downgrades its own confidence,
  but it cannot fix it.
- **Playfair hill climbing is the weakest solver here, and needs a lot of
  ciphertext.** Measured, five samples per length, eight restarts each:

  | Ciphertext | Solved | Mean time |
  |---|---|---|
  | 300 letters | 1 / 5 | 19s |
  | 500 letters | 1 / 5 | 26s |
  | 800 letters | 5 / 5 | 8s |
  | 1200 letters | 3 / 5 | 27s |
  | 1800 letters | 3 / 5 | 29s |

  Below about 800 letters treat a Playfair result as a lead, not an answer.
  Even above it, expect to re-run with a different `--seed`. Raising
  `--restarts` helps more than adding ciphertext does.

  **Correction.** This section used to claim that in none of those 25 runs
  did a *wrong* answer come back labelled `strong`. That was wrong, and a
  later sweep found counterexamples at 200, 300 and 400 letters -- at 300 it
  returned `...UNDERSZCOMYMAND...` for a true `...UNDERMYCOMXMAND...`,
  fluent English with 81 per cent word coverage, and called it `strong`. The
  earlier runs simply had not hit one. **The tool now enforces the advice
  this paragraph was already giving**: below 800 letters the label is capped
  at `promising`, whatever the score says, and the search no longer stops
  early on a `strong` reading it is too short to trust. Measured across five
  different texts per length, the cap removes every wrong-and-`strong`
  result. A caveat only the documentation knows is not a caveat.

  Note also that a Playfair plaintext is never character-identical to the
  original: doubled letters were split with a filler during encryption, and
  decryption cannot tell an inserted `X` from a written one. Expect to read
  `THE X END` and mentally delete the filler.
- **Bifid with an unknown keyed square is a search, not a certainty.**
  `bifid` tries the standard square and any keywords you supply with
  `--words`, and solves in a fifth of a second when the keyword is right.
  Without one, `bifid --search-square` hill-climbs the grid itself -- measured,
  it recovers a keyed square from 400 letters in about seven seconds and from
  800 in seventeen. But there are 25! squares, so this is a randomised climb
  that is never exhaustive: finding nothing is not proof there is nothing to
  find. If the story offers candidate keywords, feeding them in via `context`
  is still faster and surer than searching.
- **A ciphertext-autokey primer cannot be recovered from the message.**
  Because the key is primer + ciphertext, everything after the primer's own
  length is forced by the ciphertext alone -- so every primer yields the same
  plaintext from that point on. The solver recovers the message but its
  primer is only the English model's preferred reading of the first few
  letters, and it says so in its diagnostics.
- **Hill 3x3 cannot be brute-forced.** The key space is 26^9. Only a supplied
  matrix or the known-plaintext attack will work, and the module says so
  rather than pretending to search.
- **Autokey attacks are weaker than Vigenere attacks** and often fail on
  short texts. The solver says so in its diagnostics.
- **Long Vigenere keys are hard.** A key as long as the message is a one-time
  pad and is not breakable this way. Keys beyond about 20 letters need much
  more ciphertext than a competition round usually provides.
- **Columnar with more than about 9 columns** falls back from exhaustive
  search to a greedy heuristic, which can miss.
- **Block permutations above eight positions are searched, not enumerated**,
  and a block larger than the ceiling is not tried at all: 12 for
  `permutation` (raise it with `--max-period`), and 8, 20 and 30 for the
  `fast`, `normal` and `deep` pipeline.
- **Our language model is modest.** 102,000 letters of training text, against
  the hundreds of millions behind published frequency tables. It separates
  English from noise decisively, which is what search needs, but it is
  weaker at ranking two near-miss candidates against each other. This was a
  deliberate trade for provenance we can defend.
- **The heuristics are often wrong**, especially about digraphic ciphers,
  which look statistically similar to polyalphabetic ones.
- **Double transposition is a randomised search, not an exhaustive one.**
  `columnar --double` (and the `--deep` pipeline) can break two passes, but
  two permutations of eight columns are 40,320 squared, so nothing is
  enumerated: finding nothing is not proof there is nothing to find. Pinning
  the key lengths with `--first-length` and `--second-length` is what makes
  a hard pair reliable, and a crib or the story usually gives them.
- **Nulls and unusual variants are not implemented.** If the
  setter has done something clever, this toolkit will not find it and you
  will have to think.

## Measured against real challenges

Forty ciphertexts from the published National Cipher Challenge archive -- the
2016, 2017, 2018, 2023 and 2024 seasons, whose challenge pages are public --
run exactly as the paste screen ran them at the time: start at `fast`, climb
while the reading is not `strong`, stop at `deep`, and set no overall time
limit, because the paste screen then set none. It now stops after 120
seconds per message by default, so the slowest of these runs would need a
larger `paste --max-time`.

Twenty-two of the forty have their plaintext published underneath them, so
they can be **graded** rather than eyeballed:

| Outcome | Count |
|---|---|
| Graded against the published answer, solved | 22 |
| Graded, not solved | 0 |
| No published answer, read as coherent English | 18 |
| **Labelled `strong` without being solved** | **0** |

Every one of the twenty-two matched its published answer on 100% of letters.
Thirty-three of the forty finished at `fast`, three at `normal` and four at
`deep`; the median run was 13.6 seconds and the slowest 300.

The eighteen without a published answer are the 2023 and 2024 seasons, which
do not print their solutions. All eighteen came back `strong` and all read as
coherent period English -- "MR CHARLES BABBAGE, DORSET STREET, MARYLEBONE,
LONDON", "MY DEAR ADA, I AM SORRY FOR THE DELAY IN MY REPLY" -- with word
coverage between 0.84 and 0.90 against 0.90 to 0.97 for a verified solve, the
gap being proper nouns the lexicon does not carry. **They are recorded as
unverified, not as solved.** Nothing here counts a reading the toolkit
graded for itself.

### What that number is worth, and what it cost to get right

It is worth contrasting with the figure this project could have quoted
instead. Encrypting messages with its own code and asking itself to solve
them gave thirteen families out of thirteen. The same build managed **two of
seventeen** against real competition material the first time it was pointed
at it. **A capability map built from your own encryptions measures a tool
against itself.**

Almost everything between those two figures came from the archive and from
nowhere else: reversed plaintext, messages that are only partly prose, a
stage silently dropped for refusing a time budget, a solver labelling wrong
answers `strong`, and two whole cipher families that were missing -- a fixed
shuffle inside every block, which turns out to be used in six of these forty,
and a polyalphabetic with a transposition laid over it.

The harness itself was wrong four times, which is worth saying plainly
because a measuring stick is the last thing anyone checks:

- A regex glued challenge 5's two parts into one file, and the toolkit was
  blamed for failing on a message that was two ciphers.
- The same regex later **split one challenge into five**, because the 2017
  challenge 7B text contains four underscores marking letters too damaged to
  read. All five fragments came back `weak` and were recorded as five
  unsolved challenges. They are one message, and it now solves exactly.
- Answers were paired with ciphertexts by their position on the page, then by
  their length. Both are wrong -- the pages publish answers for parts whose
  ciphertext is an image -- and the first graded a perfect reading at 7.9%.
  Answers are now identified by content.
- The harness passed a whole-pipeline time limit the paste screen then did
  not set, which starved one search of nine tenths of its budget and cost a
  challenge that the real tool solves in ninety seconds.

**Check your own measuring stick before you file a defect against the thing
it is measuring.**

## Testing

```bash
python run_tests.py              # standard library only, no dependencies
python run_tests.py -v           # verbose
python run_tests.py test_caesar  # one module
python -m pytest -q              # if you prefer pytest
```

Every cipher is tested against hand-computed known plaintext/key/ciphertext
triples, round trips, awkward input (lowercase, punctuation, five-letter
grouping, empty input), invalid keys, and a solve that recovers a known
plaintext. There are also tests that observe failure modes -- things that
*should not* solve, asserting the toolkit says so honestly rather than
returning junk confidently.

`tests/test_compliance.py` is the competition audit: it fails the build on any
third-party import, any networking module, any URL in the source, any dynamic
code execution, any non-ASCII source, or a missing docstring. It also patches
out `socket` entirely and runs a full solve, proving dynamically that no code
path reaches the network.

## Project layout

```
CipherTool/
    cipher_tool.bat           double-click launcher, Windows
    cipher_tool.command       double-click launcher, Mac
    cipher_tool.sh            launcher, Linux
    README.md                 this file
    RULES_COMPLIANCE.md       the competition audit, and what to re-check
    ALGORITHMS.md             the mathematics
    CHANGELOG.md              our development record
    LICENSE                   proprietary source-available
    pyproject.toml            no runtime dependencies, deliberately
    run_tests.py              stdlib-only test runner
    .github/workflows/ci.yml  tests on Windows, Mac and Linux, on pushes to
                              main and on pull requests
    src/cipher_tool/
        cli.py                the command line and interactive shell
        auto.py               the cross-solver pipeline
        normalize.py          input handling; original text never destroyed
        scoring.py            the English language model
        statistics.py         IC, chi-squared, Kasiski, the analyse report
        reference.py          hand-entered English reference tables
        patterns.py           word pattern signatures
        candidates.py         ranked candidates and confidence labelling
        context.py            the team's story notes
        cribs.py              crib placement under each family
        caesar.py atbash.py affine.py keyword_cipher.py substitution.py
        vigenere.py beaufort.py autokey.py
        rail_fence.py columnar.py transposition.py permutation.py
        polybius.py bifid.py trifid.py playfair.py foursquare.py hill.py
        homophonic.py adfgvx.py nihilist.py crossed.py seriated.py
        stacked.py            a polyalphabetic under a transposition
        unscramble.py         a substitution under a block permutation
        readable.py           spacing and capitals put back, for reading
        paired.py             recognises a paired-symbol alphabet
        clipboard.py          copies the paste screen's answer
        encodings.py
        data/corpus_*.txt     our own English prose, the scoring corpus
    tests/                    a test module for most source modules
```

---

*Read [RULES_COMPLIANCE.md](RULES_COMPLIANCE.md) before using this in a live
competition round.*
