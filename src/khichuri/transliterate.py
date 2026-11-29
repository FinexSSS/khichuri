"""Banglish (romanized Bangla) to Bangla script.

A noisy-channel transliterator: for a romanized word ``s`` it picks the Bangla word ``w`` that
maximizes P(w) x P(s | w).

* **Candidates** come from a vocabulary of frequent Bangla words indexed by a coarse phonetic key
  in which vowels vanish and letters Banglish writers confuse share a symbol
  (``valobashi`` and ভালোবাসি both become ``BLBS``).
* **P(w)** is the word's frequency; **P(s | w)** compares ``s`` with the spellings
  :func:`khichuri.romanize.romanize` predicts for ``w``, allowing for small edit differences.
* Words with no candidate fall back to phonetic rules written for informal Banglish rather than
  the Avro keyboard convention: a final ``o`` is ো (``valo`` -> ভালো), and consonant runs are
  usually not conjuncts (``korchi`` -> করছি, not কর্চি) except nasal + stop and s + stop
  (``bondhu`` -> বন্ধু, ``rasta`` -> রাস্তা).
"""

from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache
from importlib import resources

from khichuri.lid import LanguageIdentifier, analyze
from khichuri.normalize import normalize_bangla
from khichuri.romanize import romanize, spellings
from khichuri.tokenize import tokenize

HASANTA = "্"
NUKTA = "়"

# ---------------------------------------------------------------------------------------------
# Phonetic rules (fallback)

# Longest patterns first.
_CONSONANTS = [
    ("chh", "ছ"),
    ("kh", "খ"),
    ("gh", "ঘ"),
    ("ch", "চ"),
    ("jh", "ঝ"),
    ("th", "থ"),
    ("dh", "ধ"),
    ("ph", "ফ"),
    ("bh", "ভ"),
    ("sh", "শ"),
    ("rh", "ঢ়"),
    ("ng", "ং"),
    ("k", "ক"),
    ("g", "গ"),
    ("c", "চ"),
    ("j", "জ"),
    ("t", "ত"),
    ("d", "দ"),
    ("n", "ন"),
    ("p", "প"),
    ("f", "ফ"),
    ("b", "ব"),
    ("v", "ভ"),
    ("m", "ম"),
    ("z", "জ"),
    ("r", "র"),
    ("l", "ল"),
    ("s", "স"),
    ("h", "হ"),
    ("x", "ক্স"),
    ("q", "ক"),
    ("y", "য়"),
    ("w", "ও"),
    ("6", "ছ"),
]
_CONSONANT_MAP = dict(_CONSONANTS)
_VOWELS = ["aa", "ee", "oo", "ou", "a", "i", "u", "e", "o"]
_INDEPENDENT = {
    "aa": "আ",
    "ee": "ঈ",
    "oo": "উ",
    "ou": "ঔ",
    "a": "আ",
    "i": "ই",
    "u": "উ",
    "e": "এ",
    "o": "অ",
}
_SIGN = {"aa": "া", "ee": "ী", "oo": "ু", "ou": "ৌ", "a": "া", "i": "ি", "u": "ু", "e": "ে", "o": ""}
# Consonant pairs written as conjuncts (joined by hasanta) rather than with a deleted vowel.
_CONJUNCTS = (
    {("ন", c) for c in ("দ", "ধ", "ত", "থ", "ক", "গ", "চ", "জ", "ট", "ড")}
    | {("ম", c) for c in ("প", "ব", "ভ")}
    | {("স", c) for c in ("ত", "ক", "প", "থ")}
)


def _segments(word: str) -> list[tuple[str, str]]:
    """Split a lowercase Latin word into ("C"|"V"|"?", latin) segments, longest match first."""
    out = []
    i = 0
    while i < len(word):
        for latin, _ in _CONSONANTS:
            if word.startswith(latin, i):
                out.append(("C", latin))
                i += len(latin)
                break
        else:
            for latin in _VOWELS:
                if word.startswith(latin, i):
                    out.append(("V", latin))
                    i += len(latin)
                    break
            else:
                out.append(("?", word[i]))
                i += 1
    return out


def phonetic(word: str) -> str:
    """Rule-based Banglish -> Bangla for one word, without the vocabulary."""
    segs = _segments(word.lower())
    out: list[str] = []
    prev = "start"  # "start", "C" or "V"
    prev_bangla = ""
    for idx, (kind, latin) in enumerate(segs):
        nxt = segs[idx + 1][0] if idx + 1 < len(segs) else "end"
        if kind == "C":
            bangla = _CONSONANT_MAP[latin]
            if latin == "ng" and nxt == "V":
                bangla = "ঙ"
            if prev == "C":
                if latin == "y":
                    bangla = HASANTA + "য"  # ya-phala: byapar -> ব্যাপার
                elif latin == "w":
                    bangla = HASANTA + "ব"  # ba-phala: swami -> স্বামী
                elif latin == "r":
                    bangla = HASANTA + "র"  # ra-phala: prem -> প্রেম
                elif bangla == prev_bangla or (prev_bangla, bangla) in _CONJUNCTS:
                    bangla = HASANTA + bangla
            elif prev == "V" and latin == "w":
                bangla = "ওয়"  # khawa -> খাওয়া
            out.append(bangla)
            prev, prev_bangla = "C", bangla.lstrip(HASANTA)
        elif kind == "V":
            if prev == "C":
                sign = _SIGN[latin]
                if latin == "o" and nxt == "end":
                    sign = "ো"  # valo -> ভালো
                out.append(sign)
            else:
                out.append("ও" if latin == "o" and prev == "V" else _INDEPENDENT[latin])
            prev, prev_bangla = "V", ""
        else:
            out.append(latin)
            prev, prev_bangla = "start", ""
    return "".join(out)


# ---------------------------------------------------------------------------------------------
# Phonetic keys

_BANGLA_CLASS = {
    **dict.fromkeys("কখ", "K"),
    **dict.fromkeys("গঘ", "G"),
    **dict.fromkeys("চছ", "C"),
    **dict.fromkeys("জঝয", "J"),
    **dict.fromkeys("টঠতথৎ", "T"),
    **dict.fromkeys("ডঢদধ", "D"),
    **dict.fromkeys("ঙঞণনং", "N"),
    "প": "P",
    "ফ": "F",
    **dict.fromkeys("বভ", "B"),
    "ম": "M",
    **dict.fromkeys("রঋৃ", "R"),
    "ল": "L",
    **dict.fromkeys("শষস", "S"),
    "হ": "H",
}
_BANGLA_VOWELS = set("অআইঈউঊএঐওঔ")
_ROMAN_CLASS = [
    ("chh", "C"),
    ("ksh", "K"),
    ("kkh", "K"),
    ("kh", "K"),
    ("gh", "G"),
    ("ch", "C"),
    ("jh", "J"),
    ("th", "T"),
    ("dh", "D"),
    ("ph", "F"),
    ("bh", "B"),
    ("sh", "S"),
    ("rh", "R"),
    ("ng", "N"),
    ("k", "K"),
    ("g", "G"),
    ("c", "C"),
    ("j", "J"),
    ("z", "J"),
    ("t", "T"),
    ("d", "D"),
    ("n", "N"),
    ("p", "P"),
    ("f", "F"),
    ("b", "B"),
    ("v", "B"),
    ("m", "M"),
    ("r", "R"),
    ("l", "L"),
    ("s", "S"),
    ("h", "H"),
    ("x", "KS"),
    ("q", "K"),
    ("6", "C"),
    ("2", "T"),
]


def _append(out: list[str], cls: str) -> None:
    for c in cls:
        if not out or out[-1] != c:  # doubled letters and conjuncts of one sound collapse
            out.append(c)


def bangla_key(word: str) -> str:
    """Coarse phonetic key of a (normalized) Bangla word: ভালোবাসি -> ``BLBS``."""
    out: list[str] = []
    i = 0
    while i < len(word):
        ch = word[i]
        step, cls = 1, _BANGLA_CLASS.get(ch, "")
        if i + 1 < len(word) and word[i + 1] == NUKTA:
            step, cls = 2, "R" if ch in "ডঢ" else ""  # ড় ঢ় sound like r; য় is a glide
        elif word.startswith("ক্ষ", i):
            step, cls = 3, "K"
        elif word.startswith("জ্ঞ", i):
            step, cls = 3, "G"
        elif i > 0 and word[i - 1] == HASANTA and ch in "যব":
            if ch == "য" or (i < 2 or word[i - 2] not in "মব"):
                cls = ""  # ya-phala and ba-phala are not written as separate consonants
        elif ch in _BANGLA_VOWELS:
            cls = "V" if i == 0 else ""
        _append(out, cls)
        i += step
    return "".join(out)


def roman_key(word: str) -> str:
    """Coarse phonetic key of a romanized word: ``valobashi`` -> ``BLBS``."""
    word = word.lower()
    out: list[str] = []
    i = 0
    while i < len(word):
        for latin, cls in _ROMAN_CLASS:
            if word.startswith(latin, i):
                _append(out, cls)
                i += len(latin)
                break
        else:
            if i == 0 and word[i] in "aeiouyw":
                _append(out, "V")
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------------------------
# Noisy-channel transliteration


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@lru_cache(maxsize=1)
def _vocabulary() -> dict:
    path = resources.files("khichuri").joinpath("data/translit.json.gz")
    with path.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=50_000)
def _spellings(word: str, k: int) -> tuple[tuple[str, float], ...]:
    return tuple((text, math.log(p)) for text, p in spellings(word, k=k))


def candidates(roman: str, vocab: dict | None = None) -> list[tuple[str, float]]:
    """Bangla candidates for a romanized word with their log scores, best first."""
    vocab = vocab or _vocabulary()
    params = vocab["params"]
    roman = roman.lower()
    scored = []
    for word, zipf in vocab["keys"].get(roman_key(roman), []):
        channel = max(
            logp - params["edit_penalty"] * _edit_distance(roman, text)
            for text, logp in _spellings(word, params["variants"])
        )
        scored.append((word, params["prior_weight"] * zipf + channel))
    scored.sort(key=lambda item: -item[1])
    return scored


def transliterate_word(word: str) -> str:
    """Bangla script for one romanized-Bangla word."""
    best = candidates(word)
    return best[0][0] if best else phonetic(word)


def transliterate(text: str, identifier: LanguageIdentifier | None = None) -> str:
    """Convert the romanized-Bangla words in ``text`` to Bangla script.

    English words, Bangla script, numbers, URLs, mentions, emoji and punctuation are kept as they
    are, and so is the original spacing. Language is decided per word, with sentence context, by
    ``identifier`` (default: the packaged model).
    """
    out, pos = [], 0
    for token in analyze(text, identifier):
        if token.lang == "bn-Latn":
            out.append(text[pos : token.start])
            out.append(transliterate_word(token.text))
            pos = token.end
    out.append(text[pos:])
    return "".join(out)


def to_banglish(text: str) -> str:
    """Replace each Bangla-script word with its most likely Banglish spelling."""
    out, pos = [], 0
    for token in tokenize(text):
        if token.kind == "bangla" and (best := romanize(normalize_bangla(token.text), k=1)):
            out.append(text[pos : token.start])
            out.append(best[0][0])
            pos = token.end
    out.append(text[pos:])
    return "".join(out)
