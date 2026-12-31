"""Ciphertext files are downloaded and passed around, so they are not trusted.

Two harms a file or a mistyped command could do: send control codes to the
terminal that shows it, and be overwritten by its own report.
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cipher_tool import cli

CIPHERTEXT = "WKHUH LVQRW KLQJV RIDWD OWRFK DUDFW HUDVK DOIIL QLVKH GWDVN"

#: Clear the screen, set the window title, a bare carriage return, a one-byte
#: C1 introducer, a right-to-left override and mark, and a line separator.
HOSTILE = ("WKHUH\x1b[2J LVQRW\x1b]0;SOLVED\x07 KLQJV\rRIDWD OWRFK\x9b1A "
           "\u202eDUDFW\u200f HUDVK\u2028 DOIIL QLVKH GWDVN")


def run(*argv: str, typed: tuple[str, ...] = ()) -> tuple[int, str, str]:
    """Run one command line and return its exit code, stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    answers = iter(typed)

    def answer(prompt: str = "") -> str:
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            mock.patch("builtins.input", answer):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class InAFolder(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.message = self.folder / "message.txt"


class TestControlCodesStayOffTheTerminal(InAFolder):
    def assert_clean(self, text: str) -> None:
        bad = sorted({character for character in text
                      if character in "\x1b\x07\r\x9b\u202e\u200f\u2028"})
        self.assertEqual(bad, [], ascii(text[:400]))

    def test_every_command_that_shows_the_original_layout(self) -> None:
        self.message.write_bytes(HOSTILE.encode("utf-8"))
        name = str(self.message)
        for argv in (("show", name), ("analyse", name),
                     ("caesar", name, "--shift", "3"),
                     ("caesar", name, "--all"), ("atbash", name),
                     ("vigenere", name, "--key", "D"),
                     ("auto", name, "--fast", "--full")):
            with self.subTest(command=argv[0]):
                code, out, err = run(*argv)
                self.assertEqual(code, 0, err)
                self.assert_clean(out + err)

    def test_show_makes_the_codes_visible(self) -> None:
        # Shown, not dropped: a file that carries them is worth knowing about.
        _, out, _ = run("show", "--text", HOSTILE)
        self.assertIn(r"WKHUH\x1b[2J LVQRW", out)
        self.assertIn(r"\u202eDUDFW", out)

    def test_ordinary_text_is_printed_as_it_is(self) -> None:
        text = "Caf\u00e9 WKHUH,\tLVQRW\nKLQJV"
        _, out, _ = run("show", "--text", text)
        self.assertIn(text, out)

    def test_a_report_written_to_a_file_is_clean_too(self) -> None:
        report = self.folder / "report.txt"
        code, _, err = run("show", "--text", HOSTILE + "\udcff",
                           "--output", str(report))
        self.assertEqual(code, 0, err)
        written = report.read_text(encoding="utf-8")
        self.assert_clean(written)
        self.assertIn(r"\udcff", written)

    def test_the_paste_screen(self) -> None:
        # Escapes only: the other codes carry letters, which change the message.
        pasted = CIPHERTEXT.replace(" ", " \x1b\x9b")
        lines = (pasted, "", "a", "q")
        _, out, err = run("paste", "--no-copy", typed=lines)
        self.assertIn("THEREISNOTHINGS", out.replace(" ", "").upper())
        self.assert_clean(out + err)

    def test_an_error_that_quotes_the_input(self) -> None:
        _, out, err = run("caesar", "no\x1b[2Jsuch.txt", "--shift", "3")
        self.assertIn("No such file", err)
        self.assert_clean(out + err)

    def test_a_file_name_the_parser_complains_about(self) -> None:
        # `show *.txt` in a folder somebody else filled: the second name is
        # quoted back by argparse, which prints it by itself.
        for line in (("show", "a.txt", "b\x1b[2J\u202e.txt"),
                     ("sh\x1b[2J",)):
            with self.subTest(line=line):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), \
                        self.assertRaises(SystemExit):
                    cli.main(list(line))
                self.assertIn(r"\x1b[2J", err.getvalue())
                self.assert_clean(err.getvalue())

    def test_a_character_the_screen_cannot_show_is_spelled_out(self) -> None:
        # Redirected on Windows, standard output takes 256 characters only:
        # one Cyrillic letter in the file and `show` printed nothing but an
        # error. A name that is not valid text (Linux) failed on every screen.
        for encoding, text, shown in (
                ("cp1252", "\u041f\u0440 WKHUH", rb"\u041f\u0440 WKHUH"),
                ("utf-8", "\udcff WKHUH", rb"\udcff WKHUH")):
            with self.subTest(encoding=encoding):
                screen = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
                with contextlib.redirect_stdout(screen):
                    code = cli.main(["show", "--text", text])
                    screen.flush()
                self.assertEqual(code, 0)
                self.assertIn(shown, screen.buffer.getvalue())

    def test_there_is_one_way_to_print(self) -> None:
        # Every line goes through `say`, so a new command cannot forget.
        tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
        direct = [node.lineno for node in ast.walk(tree)
                  if isinstance(node, ast.Call)
                  and getattr(node.func, "id", "") == "print"]
        self.assertEqual(len(direct), 1, f"print called at lines {direct}")


class TestTheOutputIsNeverTheInput(InAFolder):
    def setUp(self) -> None:
        super().setUp()
        self.message.write_text(CIPHERTEXT, encoding="utf-8")

    def assert_refused(self, *argv: str) -> None:
        code, _, err = run(*argv)
        self.assertEqual(self.message.read_text(encoding="utf-8"), CIPHERTEXT)
        self.assertEqual(code, 2)
        self.assertIn("overwrite", err)

    def test_the_same_path_is_refused(self) -> None:
        self.assert_refused("caesar", str(self.message), "--shift", "3",
                            "--output", str(self.message))

    def test_the_same_file_by_another_name_is_refused(self) -> None:
        other = self.folder / "sub" / ".." / "message.txt"
        (self.folder / "sub").mkdir()
        self.assert_refused("show", str(self.message), "--output", str(other))

    def test_a_second_name_for_the_same_file_is_refused(self) -> None:
        link = self.folder / "link.txt"
        try:
            os.link(self.message, link)
        except OSError as error:  # pragma: no cover - depends on the disk
            self.skipTest(f"no hard links here: {error}")
        self.assert_refused("show", str(self.message), "--output", str(link))

    def test_a_symbolic_link_to_the_file_is_refused(self) -> None:
        link = self.folder / "symbolic.txt"
        try:
            link.symlink_to(self.message)
        except OSError as error:  # Windows without developer mode
            self.skipTest(f"no symbolic links here: {error}")
        self.assert_refused("show", str(self.message), "--output", str(link))
        self.assert_refused("show", str(link), "--output", str(self.message))

    def test_another_letter_case_is_refused_where_it_is_the_same_file(
            self) -> None:
        other = self.folder / "MESSAGE.TXT"
        if not other.exists():
            self.skipTest("this disk tells the two names apart")
        self.assert_refused("show", str(self.message), "--output", str(other))

    def test_a_message_redirected_from_the_file_is_refused(self) -> None:
        # `show - --output message.txt < message.txt`, without a second program.
        terminal = os.dup(0)
        self.addCleanup(os.close, terminal)
        self.addCleanup(os.dup2, terminal, 0)
        with self.message.open("rb") as redirected:
            os.dup2(redirected.fileno(), 0)
        with mock.patch("sys.stdin", io.StringIO(CIPHERTEXT)):
            self.assert_refused("show", "-", "--output", str(self.message))

    def test_it_is_refused_before_the_search_not_after(self) -> None:
        with mock.patch.object(cli.auto_module, "auto_solve") as search:
            self.assert_refused("auto", str(self.message), "--fast",
                                "--output", str(self.message))
        search.assert_not_called()

    def test_a_different_file_is_still_written(self) -> None:
        answer = self.folder / "answer.txt"
        answer.write_text("an older answer", encoding="utf-8")
        code, _, err = run("caesar", str(self.message), "--shift", "3",
                           "--output", str(answer))
        self.assertEqual(code, 0, err)
        self.assertIn("THERE ISNOT", answer.read_text(encoding="utf-8"))
        self.assertEqual(self.message.read_text(encoding="utf-8"), CIPHERTEXT)

    def test_the_shell_does_not_overwrite_the_file_it_loaded(self) -> None:
        _, out, err = run("shell", str(self.message), typed=(
            f'caesar --shift 3 --output "{self.message.as_posix()}"', "quit"))
        self.assertEqual(self.message.read_text(encoding="utf-8"), CIPHERTEXT)
        self.assertIn("overwrite", out + err)


if __name__ == "__main__":
    unittest.main()
