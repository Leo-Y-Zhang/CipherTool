"""Ciphertexts worked out by other people, for ciphers a round trip cannot check.

A round trip proves that decrypt undoes encrypt. It says nothing about whether
either of them is the cipher in the books: read the square down instead of
across in both directions and every round trip still passes, while every real
message comes out wrong. The expected values below are the worked examples of
the public encyclopedia articles on each cipher, not output of this toolkit.
"""

from __future__ import annotations

import unittest

from cipher_tool import adfgvx, bifid, nihilist, polybius


class TestPublishedVectors(unittest.TestCase):
    """Encrypt and decrypt must both agree with an outside answer."""

    def test_nihilist(self) -> None:
        square = "ZEBRASCDFGHIKLMNOPQTUVWXY"
        plain = "DYNAMITEWINTERPALACE"
        cipher = [37, 106, 62, 36, 67, 47, 86, 26, 104, 53,
                  62, 77, 27, 55, 57, 66, 55, 36, 54, 27]
        self.assertEqual(nihilist.encrypt(plain, square, "RUSSIAN"), cipher)
        self.assertEqual(nihilist.decrypt(cipher, square, "RUSSIAN"), plain)

    def test_adfgx(self) -> None:
        square, labels = "BTALPDHOZKQFVSNGICUXMREWY", polybius.ADFGX_LABELS
        cipher = "FAXDFADDDGDGFFFAFAXAFAFX"
        self.assertEqual(
            adfgvx.encrypt("ATTACKATONCE", square, "CARGO", labels=labels),
            cipher)
        self.assertEqual(
            adfgvx.decrypt(cipher, square, "CARGO", labels=labels),
            "ATTACKATONCE")

    def test_adfgvx(self) -> None:
        square = "NA1C3H8TB2OME5WRPD4F6G7I9J0KLQSUVXYZ"
        cipher = "DGDDDAGDDGAFADDFDADVDVFAADVX"
        self.assertEqual(
            adfgvx.encrypt("ATTACKAT1200AM", square, "PRIVACY"), cipher)
        self.assertEqual(
            adfgvx.decrypt(cipher, square, "PRIVACY"), "ATTACKAT1200AM")

    def test_bifid_with_a_mixed_square(self) -> None:
        square = "BGWKZQPNDSIOAXEFCLUMTHYVR"
        self.assertEqual(bifid.encrypt("FLEEATONCE", square), "UAEOLWRINS")
        self.assertEqual(bifid.decrypt("UAEOLWRINS", square), "FLEEATONCE")


if __name__ == "__main__":
    unittest.main()
