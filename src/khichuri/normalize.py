"""Bangla Unicode normalization.

Real-world Bangla text mixes several encodings of the same visible string: precomposed and
decomposed nukta letters, old-style khanda ta, stray zero-width characters, and ASCII
look-alikes typed in place of Bangla punctuation. :func:`normalize_bangla` maps all of these to
one canonical, NFC-stable form so that identical-looking words compare equal.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

HASANTA = "্"
NUKTA = "়"
CHANDRABINDU = "ঁ"
ZWNJ = "‌"
ZWJ = "‍"

# Dependent vowel signs: া ি ী ু ূ ৃ ৄ ে ৈ ো ৌ ৗ ৢ ৣ
_VOWEL_SIGNS = "া-ৄেৈোৌৗৢৣ"
# Bangla block without the digits ০-৯ (U+09E6-U+09EF).
_BN_NON_DIGIT = "ঀ-৥ৰ-৿"
_BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_ASCII_DIGITS = "0123456789"

_HORIZONTAL_SPACE = re.compile(r"[ \t  -   　]+")
_INVISIBLE = re.compile("[​﻿­]")
# A joiner is meaningful only next to a hasanta (e.g. ক্‌ষ, র‍্য); anywhere else it is noise.
_STRAY_JOINER = re.compile(f"(?<!{HASANTA})[{ZWNJ}{ZWJ}](?!{HASANTA})")
_CHANDRABINDU_BEFORE_VOWEL = re.compile(f"{CHANDRABINDU}([{_VOWEL_SIGNS}])")
_VOWEL_BEFORE_NUKTA = re.compile(f"([{_VOWEL_SIGNS}]){NUKTA}")
_REPEATED_SIGN = re.compile(f"([{_VOWEL_SIGNS}{HASANTA}{NUKTA}ঁ-ঃ])\\1+")
# দু:খ -> দুঃখ: an ASCII colon inside a Bangla word is a mistyped visarga.
_COLON_AS_VISARGA = re.compile(f"(?<=[{_BN_NON_DIGIT}]):(?=[{_BN_NON_DIGIT}])")
# "খাই |" -> "খাই।": a pipe after Bangla text, ending a sentence, is a mistyped danda.
_PIPE_AS_DANDA = re.compile(f"(?<=[{_BN_NON_DIGIT}]) ?\\|(?= |\n|$)")

_TO_ASCII_DIGITS = str.maketrans(_BN_DIGITS, _ASCII_DIGITS)
_TO_BN_DIGITS = str.maketrans(_ASCII_DIGITS, _BN_DIGITS)


def normalize_bangla(text: str, *, digits: Literal["keep", "ascii", "bangla"] = "keep") -> str:
    """Return ``text`` with Bangla script in one canonical form.

    Latin-script text is left alone apart from whitespace cleanup. The result is idempotent and
    stable under Unicode NFC, so ``য়`` (U+09DF) and ``য়`` (U+09AF U+09BC) both become the
    latter, matching what ``unicodedata.normalize("NFC", ...)`` produces.

    Args:
        text: Input text, which may mix Bangla, Banglish and English.
        digits: ``"ascii"`` converts ০-৯ to 0-9, ``"bangla"`` converts 0-9 to ০-৯,
            ``"keep"`` leaves digits unchanged.
    """
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE.sub("", text)
    text = _HORIZONTAL_SPACE.sub(" ", text).strip()

    text = text.replace(f"ত{HASANTA}{ZWJ}", "ৎ")  # pre-Unicode-4.1 khanda ta
    text = _STRAY_JOINER.sub("", text)
    text = text.replace("অা", "আ")  # অ + া typed instead of আ

    text = _CHANDRABINDU_BEFORE_VOWEL.sub(rf"\1{CHANDRABINDU}", text)
    text = _VOWEL_BEFORE_NUKTA.sub(rf"{NUKTA}\1", text)
    text = _REPEATED_SIGN.sub(r"\1", text)

    text = _COLON_AS_VISARGA.sub("ঃ", text)
    text = _PIPE_AS_DANDA.sub("।", text)

    if digits == "ascii":
        text = text.translate(_TO_ASCII_DIGITS)
    elif digits == "bangla":
        text = text.translate(_TO_BN_DIGITS)
    elif digits != "keep":
        raise ValueError(f"digits must be 'keep', 'ascii' or 'bangla', not {digits!r}")

    return unicodedata.normalize("NFC", text)
