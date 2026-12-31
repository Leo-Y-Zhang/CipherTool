# Principles
Checked: 2026-12-31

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
- Two measures must agree before a guess is `strong`: letter patterns and real words. The text must also hold more
  evidence than the search had keys. That check, and a solver that knows its text is too short, can only lower the label,
  `src/cipher_tool/candidates.py`.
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
| Nonsense is labelled `strong`, because a search with many keys finds words in any short or repetitive text | Every search states its number of keys, and a reading it could find in random letters more than once in a thousand tries is capped at `promising` | `tests/test_chance.py::test_random_letters_are_not_strong`, `tests/test_chance.py::test_nonsense_with_a_pattern_is_not_strong` |
| The report calls a cipher family `likely` on the scatter of a short text | The limit is what one random text in a thousand of that length passes, and a key length must gain on the text as a whole | `tests/test_statistics.py::test_random_letters_of_any_length_are_not_likely_anything`, `tests/test_statistics.py::test_one_alphabet_has_no_likely_key_length` |
| A message in another language is read as if it were English | The label: of eight messages (German, French, Spanish and Latin, 166 to 183 letters, Caesar and Vigenere, tried once by hand) none was `strong`. Five were read right; for the German, Spanish and Latin Caesar a wrong text came first, marked `promising` | OPEN: the program knows English only |
| A big search beats the true answer of a small one by swapping two rare letters | Readings pay for the number of keys searched before they are ranked | `tests/test_chance.py::test_a_caesar_message_is_read_letter_for_letter` |
| A cipher is wrong the same way in both directions, so it undoes itself but reads no real message | Worked examples published by others, for ADFGX, ADFGVX, Nihilist and Bifid | `tests/test_published_vectors.py::test_adfgvx` |
| Digits are dropped and half a message is solved with confidence | A solver that reads only letters is capped, and says why, when the rest matters | `tests/test_auto.py::test_a_letters_stage_is_capped_and_says_why` |
| The message is sent somewhere | No network code: imports are checked, and a full solve runs with sockets that raise | `tests/test_compliance.py::test_no_networking_module_is_imported`, `tests/test_compliance.py::test_a_full_solve_never_opens_a_socket` |
| A package or a build action is swapped for a bad one | No runtime packages, checked after a real install; actions are pinned to a commit | `tests/test_compliance.py::test_pyproject_declares_no_runtime_dependencies`, `.github/workflows/ci.yml` |
| A ciphertext file holds terminal control codes, so a report can clear the screen or fake a line | Everything is printed through one function, which spells control codes and direction marks out (`\x1b`) | `tests/test_hostile_files.py::test_every_command_that_shows_the_original_layout`, `tests/test_hostile_files.py::test_there_is_one_way_to_print` |
| `--output` names the ciphertext file itself, and the only copy is overwritten without a word | The same file by any name (another path or letter case, a link, a redirect) is refused before the search starts, in the shell too | `tests/test_hostile_files.py::test_the_same_path_is_refused`, `tests/test_hostile_files.py::test_a_second_name_for_the_same_file_is_refused`, `tests/test_hostile_files.py::test_a_message_redirected_from_the_file_is_refused` |
| A very long text runs far past `--max-time` | Repeats, periods and the evidence for a reading are measured on the first 20,000 letters, and the slow steps read the clock. With a limit of 5 seconds 300,000 letters took 9 to 19 seconds on a busy laptop (100 and 176 before), and 24,000 digits of a Polybius square 6 (95 before); each step under way is finished | `tests/test_long_texts.py::test_both_searches_are_given_the_time_that_is_left`, `tests/test_long_texts.py::test_the_key_length_measurements`, `tests/test_long_texts.py::test_the_evidence_for_a_reading`, `tests/test_long_texts.py::test_caesar_judges_the_likeliest_shift_and_stops` |
