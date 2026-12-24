# Principles
Checked: 2026-12-24

One page for the next person who changes this code, and for anyone asked to explain it.

## Product principles
- It reads classical ciphers and prints ranked guesses. It never says "solved": the best label is `strong`,
  and a person reads the text before anyone relies on it.
- It works with the network unplugged. Nothing you paste leaves the computer, and nothing is handed in for you.
- It says what it did not try. A stage that ran out of time, or a message whose digits it could not use, is named in the
  report.
- Python alone is enough. There is nothing to install and no outside cipher code to trust.
- It will not promise a solve. Short texts and long keys beat it, and the README lists where, with numbers.

## Design principles
- The text as typed is never changed. Everything else is worked out from it, `src/cipher_tool/normalize.py`.
- Two measures must agree before a guess is `strong`: letter patterns and real words. A solver that knows its text is too
  short can only lower the label, `src/cipher_tool/candidates.py`.
- Every solver takes the same scorer and returns the same kind of list, so the pipeline can compare them and one broken
  solver cannot stop the rest, `src/cipher_tool/auto.py`.
- One module per cipher, with the attack beside the cipher and the reasoning in the docstring, for example
  `src/cipher_tool/hill.py`.
- Starting another program is allowed in one file only, for the clipboard, and never through a shell,
  `src/cipher_tool/clipboard.py`.

## Threat model
Worth protecting: the trust placed in an answer, and the message itself. The likeliest harm has no attacker: a fluent
text that is not the plaintext. Input files count as hostile, because ciphertexts are downloaded and passed around.
Left out on purpose: someone who already controls the computer, and modern ciphers.

| What could go wrong | What stops it | Proof |
| :-- | :-- | :-- |
| A fluent but wrong text is labelled `strong` | Two measures must agree, and Playfair under 800 letters is capped at `promising` | `tests/test_candidates.py::test_good_ngrams_but_poor_coverage_is_not_strong`, `tests/test_playfair.py::test_a_short_climb_is_capped_below_strong` |
| A cipher is wrong the same way in both directions, so it undoes itself but reads no real message | Worked examples published by others, for ADFGX, ADFGVX, Nihilist and Bifid | `tests/test_published_vectors.py::test_adfgvx` |
| Digits are dropped and half a message is solved with confidence | A solver that reads only letters is capped, and says why, when the rest matters | `tests/test_auto.py::test_a_letters_stage_is_capped_and_says_why` |
| The message is sent somewhere | No network code: imports are checked, and a full solve runs with sockets that raise | `tests/test_compliance.py::test_no_networking_module_is_imported`, `tests/test_compliance.py::test_a_full_solve_never_opens_a_socket` |
| A package or a build action is swapped for a bad one | No runtime packages, checked after a real install; actions are pinned to a commit | `tests/test_compliance.py::test_pyproject_declares_no_runtime_dependencies`, `.github/workflows/ci.yml` |
| A ciphertext file holds terminal control codes, and `show` prints them raw, so it can clear the screen or fake a line | Nothing yet | OPEN: strip control characters other than line breaks and tabs before printing the original |
| `--output` names the ciphertext file itself, and the only copy is overwritten without a word | Nothing yet | OPEN: refuse an output path that is the input file |
| A very long text runs far past `--max-time` (300,000 letters with a limit of 5 seconds: 38 seconds in the first stage, 59 in all) | The clock is checked between stages and inside most searches, not often enough inside Vigenere | OPEN: check the deadline inside the Vigenere search, and test it with a long text |
