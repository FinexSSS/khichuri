"""Generate the Banglish spellings people actually type for a Bangla-script word.

``ভালো`` becomes weighted variants such as ``valo``, ``bhalo`` and ``balo``. Weights encode how
common each spelling choice is in informal Bangladeshi/West Bengali writing, including
inherent-vowel deletion (``করছি`` -> ``korchi``, not ``korochi``) and SMS-style vowel dropping
(``tomar`` -> ``tmr``).

Used to generate training data for the language identifier, to rank transliteration
candidates, and directly for Bangla-to-Banglish conversion (e.g. search keys).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import product
from math import prod

NUKTA = "়"
HASANTA = "্"

Options = list[tuple[str, float]]

CONSONANTS: dict[str, Options] = {
    "ক": [("k", 1.0)],
    "খ": [("kh", 0.9), ("k", 0.1)],
    "গ": [("g", 1.0)],
    "ঘ": [("gh", 0.8), ("g", 0.2)],
    "ঙ": [("ng", 1.0)],
    "চ": [("ch", 0.85), ("c", 0.15)],
    "ছ": [("ch", 0.6), ("chh", 0.15), ("s", 0.15), ("6", 0.1)],
    "জ": [("j", 0.85), ("z", 0.15)],
    "ঝ": [("jh", 0.7), ("j", 0.3)],
    "ঞ": [("n", 1.0)],
    "ট": [("t", 1.0)],
    "ঠ": [("th", 0.7), ("t", 0.3)],
    "ড": [("d", 1.0)],
    "ঢ": [("dh", 0.7), ("d", 0.3)],
    "ণ": [("n", 1.0)],
    "ত": [("t", 1.0)],
    "থ": [("th", 0.9), ("t", 0.1)],
    "দ": [("d", 1.0)],
    "ধ": [("dh", 0.8), ("d", 0.2)],
    "ন": [("n", 1.0)],
    "প": [("p", 1.0)],
    "ফ": [("f", 0.7), ("ph", 0.3)],
    "ব": [("b", 1.0)],
    "ভ": [("v", 0.5), ("bh", 0.45), ("b", 0.05)],
    "ম": [("m", 1.0)],
    "য": [("j", 0.6), ("z", 0.3), ("y", 0.1)],
    "র": [("r", 1.0)],
    "ল": [("l", 1.0)],
    "শ": [("sh", 0.6), ("s", 0.4)],
    "ষ": [("sh", 0.6), ("s", 0.4)],
    "স": [("s", 0.6), ("sh", 0.4)],
    "হ": [("h", 1.0)],
    "ড" + NUKTA: [("r", 0.9), ("rh", 0.1)],
    "ঢ" + NUKTA: [("r", 0.7), ("rh", 0.3)],
    "য" + NUKTA: [("y", 0.6), ("w", 0.2), ("", 0.2)],
    "ৎ": [("t", 1.0)],
}

VOWEL_SIGNS: dict[str, Options] = {
    "া": [("a", 0.9), ("aa", 0.1)],
    "ি": [("i", 0.92), ("ee", 0.04), ("e", 0.04)],
    "ী": [("i", 0.85), ("ee", 0.15)],
    "ু": [("u", 0.92), ("oo", 0.08)],
    "ূ": [("u", 0.85), ("oo", 0.15)],
    "ৃ": [("ri", 1.0)],
    "ে": [("e", 0.8), ("a", 0.15), ("ae", 0.05)],
    "ৈ": [("oi", 0.9), ("oy", 0.1)],
    "ো": [("o", 0.9), ("oo", 0.05), ("u", 0.05)],
    "ৌ": [("ou", 0.6), ("ow", 0.3), ("au", 0.1)],
}

INDEPENDENT_VOWELS: dict[str, Options] = {
    "অ": [("o", 0.75), ("a", 0.25)],
    "আ": [("a", 0.9), ("aa", 0.1)],
    "ই": [("i", 1.0)],
    "ঈ": [("i", 0.8), ("ee", 0.2)],
    "উ": [("u", 1.0)],
    "ঊ": [("u", 0.8), ("oo", 0.2)],
    "ঋ": [("ri", 1.0)],
    "এ": [("e", 0.7), ("a", 0.2), ("ae", 0.1)],
    "ঐ": [("oi", 1.0)],
    "ও": [("o", 0.9), ("w", 0.1)],
    "ঔ": [("ou", 0.6), ("ow", 0.4)],
}

MODIFIERS: dict[str, Options] = {
    "ং": [("ng", 1.0)],
    "ঃ": [("h", 0.5), ("", 0.5)],
    "ঁ": [("", 0.85), ("n", 0.15)],
}

SPECIAL_CLUSTERS: dict[tuple[str, ...], Options] = {
    ("ক", "ষ"): [("kkh", 0.35), ("kh", 0.35), ("ksh", 0.2), ("kk", 0.1)],
    ("জ", "ঞ"): [("gg", 0.4), ("gy", 0.4), ("gn", 0.2)],
}

_DOUBLE = "\0"  # placeholder: repeat the first letter of the preceding consonant


@dataclass
class _Cluster:
    kind: str  # "C" consonant cluster, "V" independent vowel, "M" modifier
    chars: tuple[str, ...]
    vowel: str | None = None  # vowel sign; None = inherent vowel; "" = explicit hasanta


def _parse(word: str) -> list[_Cluster] | None:
    clusters: list[_Cluster] = []
    i = 0

    def consonant_at(j: int) -> str | None:
        if j + 1 < len(word) and word[j + 1] == NUKTA and word[j] + NUKTA in CONSONANTS:
            return word[j] + NUKTA
        return word[j] if j < len(word) and word[j] in CONSONANTS else None

    while i < len(word):
        ch = word[i]
        if ch in INDEPENDENT_VOWELS:
            clusters.append(_Cluster("V", (ch,)))
            i += 1
        elif ch in MODIFIERS:
            clusters.append(_Cluster("M", (ch,)))
            i += 1
        elif (cons := consonant_at(i)) is not None:
            chars = [cons]
            i += len(cons)
            while i + 1 < len(word) and word[i] == HASANTA and consonant_at(i + 1):
                nxt = consonant_at(i + 1)
                assert nxt is not None
                chars.append(nxt)
                i += 1 + len(nxt)
            vowel: str | None = None
            if cons == "ৎ":
                vowel = ""
            elif i < len(word) and word[i] == HASANTA:
                vowel, i = "", i + 1
            elif i < len(word) and word[i] in VOWEL_SIGNS:
                vowel, i = word[i], i + 1
            clusters.append(_Cluster("C", tuple(chars), vowel))
        else:
            return None  # digits, joiners or anything else: not a plain word
    return clusters


def _consonant_options(chars: tuple[str, ...], initial: bool) -> Options:
    if chars in SPECIAL_CLUSTERS:
        return SPECIAL_CLUSTERS[chars]
    parts: list[Options] = []
    for k, ch in enumerate(chars):
        if k > 0 and ch == "য":  # ya-phala: সত্য -> sotto / sottyo, ব্যাপার -> byapar / bapar
            parts.append(
                [("y", 0.55), ("", 0.45)]
                if initial
                else [("y", 0.35), ("", 0.25), (_DOUBLE, 0.25), (_DOUBLE + "y", 0.15)]
            )
        elif k > 0 and ch == "ব" and chars[k - 1] not in ("ম", "ব"):  # ba-phala
            parts.append(
                [("w", 0.5), ("", 0.5)]
                if initial
                else [("w", 0.3), ("b", 0.2), ("", 0.3), (_DOUBLE, 0.2)]
            )
        elif k > 0 and ch == chars[k - 1]:  # doubled consonant: ক্ক, ত্ত
            parts.append([(_DOUBLE, 0.6), ("", 0.4)])
        else:
            parts.append(CONSONANTS[ch])
    merged: dict[str, float] = {}
    for combo in product(*parts):
        pieces = [piece for piece, _ in combo]
        for k, piece in enumerate(pieces):
            if piece.startswith(_DOUBLE):  # bisshash: repeat the first letter of the previous sound
                prev = pieces[k - 1]
                pieces[k - 1] = prev[:1] + prev
                pieces[k] = piece[1:]
        text = "".join(pieces)
        merged[text] = merged.get(text, 0.0) + prod(q for _, q in combo)
    return heapq.nlargest(6, merged.items(), key=lambda item: item[1])


def _inherent_vowel_options(clusters: list[_Cluster], idx: int) -> Options:
    following = [c for c in clusters[idx + 1 :] if c.kind != "M"]
    nxt_mod = clusters[idx + 1] if idx + 1 < len(clusters) else None
    if nxt_mod is not None and nxt_mod.kind == "M" and nxt_mod.chars[0] in "ংঃ":
        return [("o", 0.8), ("a", 0.2)]  # রং -> rong
    if not following:  # word-final
        if len(clusters[idx].chars) > 1:
            return [("o", 0.7), ("", 0.3)]  # ছন্দ -> chondo
        return [("", 0.85), ("o", 0.15)]  # ভাত -> bhat
    if idx == 0:
        return [("o", 0.8), ("a", 0.1), ("", 0.1)]  # কথা -> kotha
    nxt = following[0]
    if nxt.kind == "V" or (nxt.kind == "C" and nxt.vowel):
        return [("", 0.75), ("o", 0.2), ("a", 0.05)]  # করছি -> korchi
    if nxt.kind == "C" and (len(nxt.chars) > 1 or len(following) == 1):
        return [("o", 0.7), ("", 0.25), ("a", 0.05)]  # কেমন -> kemon
    return [("", 0.5), ("o", 0.45), ("a", 0.05)]


def _beam(parts: list[Options], k: int) -> Options:
    beam: Options = [("", 1.0)]
    for options in parts:
        candidates = [(text + piece, p * q) for text, p in beam for piece, q in options]
        merged: dict[str, float] = {}
        for text, p in candidates:
            merged[text] = merged.get(text, 0.0) + p
        beam = heapq.nlargest(k, merged.items(), key=lambda item: item[1])
    return beam


def sms_variants(spelling: str) -> list[str]:
    """SMS-style shortenings: ``tumi`` -> ``2mi``, ``korte`` -> ``krte``, ``kemon`` -> ``kmn``."""
    out = []
    if spelling[:2] in ("tu", "to") and len(spelling) > 2:
        out.append("2" + spelling[2:])
    if len(spelling) >= 4:
        head, mid, tail = spelling[0], spelling[1:-1], spelling[-1]
        out.append(head + "".join(c for c in mid if c not in "ao") + tail)  # drop medial a/o
        out.append(head + "".join(c for c in mid if c not in "aeiou") + tail)  # all medial vowels
    return list(dict.fromkeys(v for v in out if v != spelling))


def spellings(word: str, k: int = 10) -> Options:
    """:func:`romanize` plus SMS shortenings of the top spelling (``kmn``, ``2mi``), each given
    5% of the top spelling's probability."""
    variants = romanize(word, k=k)
    if not variants:
        return []
    top, p = variants[0]
    seen = {text for text, _ in variants}
    return variants + [(s, 0.05 * p) for s in sms_variants(top) if s not in seen]


def romanize(word: str, k: int = 10, min_prob: float = 0.01) -> Options:
    """Return up to ``k`` Banglish spellings of ``word`` with probabilities summing to 1.

    Returns an empty list for words containing anything other than Bangla letters and signs.
    """
    clusters = _parse(word)
    if not clusters:
        return []
    parts: list[Options] = []
    for idx, cluster in enumerate(clusters):
        if cluster.kind == "V":
            parts.append(INDEPENDENT_VOWELS[cluster.chars[0]])
        elif cluster.kind == "M":
            parts.append(MODIFIERS[cluster.chars[0]])
        else:
            parts.append(_consonant_options(cluster.chars, initial=idx == 0))
            if cluster.vowel is None:
                parts.append(_inherent_vowel_options(clusters, idx))
            elif cluster.vowel == "ে" and idx > 0:
                parts.append(
                    [("e", 1.0)]
                )  # the /æ/ reading (dekha -> dakha) is first-syllable only
            elif cluster.vowel:
                parts.append(VOWEL_SIGNS[cluster.vowel])
    variants = [(t, p) for t, p in _beam(parts, k) if t and p >= min_prob]
    total = sum(p for _, p in variants)
    return [(t, p / total) for t, p in variants] if total else []
