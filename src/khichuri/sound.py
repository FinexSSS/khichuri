"""Read Bangla by sound: Dhwanilipi, one sound alphabet for Bangla script and Banglish.

Bangla and Banglish share almost no letters but are spoken the same way. Dhwanilipi
(ধ্বনিলিপি, "sound-writing") writes a word from either script as a sequence of sound symbols, so a
Bangla-script word and the ways people type it in Banglish end in the same symbols::

    >>> sound("ভালো"), sound("valo"), sound("bhalo")
    ('v a l o', 'v a l o', 'v a l o')

The alphabet comes from my thesis *Ekotan: Reading Bangla by Sound and Spelling for Bi-Script
Hate Speech Detection* (BRAC University, 2026; with Rajesh Saha Shawon and Adnan Jaidy). It was
measured rather than chosen by ear: from 212,574 aligned word pairs, two Bangla sounds share a
symbol when Banglish writers do not mark the difference between them (they write both স and শ as
*s* often enough, but almost always tell প from ফ). That leaves 29 symbols. The rules are data, in
``data/dhwanilipi.tsv``, the same file the thesis model uses; this module is khichuri's reading of
them.

How a word is read:

* **Bangla script**: letters and vowel signs become sounds, ক্ষ and জ্ঞ are read as খ and গ, য-,
  ব- and ম-phala are silent except after the letters the rules list, and the inherent vowel
  that Bangla leaves unwritten is kept or dropped by its position (কর is *k o r*, করছি is
  *k o r ch i*).
* **Banglish**: deliberate misspellings are folded first (``@`` is *a*, ``0`` is *o*; khichuri
  also reads the SMS digits ``2`` and ``6`` as *tu* and *ch*), then letter groups are matched
  longest first (*chh* before *ch* before *c*).
* In both, a doubled sound is written once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from khichuri.normalize import normalize_bangla
from khichuri.tokenize import tokenize

HASANTA = "্"
_BANGLA_LETTER = range(0x0980, 0x0A00)

# Two-letter symbols as one character each, for keys and edit distance.
_COMPACT = {"ch": "C", "dh": "D", "gh": "G", "jh": "J", "kh": "K", "ng": "N", "sh": "S", "th": "T"}
_EXPANDED = {v: k for k, v in _COMPACT.items()}

# Symbols for things that are not words.
NUMBER, LINK, MENTION, EMOJI = "<num>", "<link>", "<mention>", "<emoji>"

# khichuri's addition to the folds: digits used as letters in SMS Banglish ("2mi", "a6e").
_SMS_FOLDS = {"2": "tu", "6": "ch"}


@dataclass(frozen=True)
class _Rules:
    symbols: tuple[str, ...]
    units: dict[str, tuple[str, ...]]
    latin: tuple[tuple[str, tuple[str, ...]], ...]  # longest group first
    inherent: dict[str, bool]  # position -> keep the inherent vowel
    clusters: dict[str, str]
    phala: dict[str, str]  # phala letter -> letters after which it is pronounced
    folds: dict[str, str]
    removed: frozenset[str]
    emoji: frozenset[str]


@lru_cache(maxsize=1)
def _rules() -> _Rules:
    text = resources.files("khichuri").joinpath("data/dhwanilipi.tsv").read_text(encoding="utf-8")
    symbols, units, latin, inherent = [], {}, [], {}
    clusters, phala, folds, removed, emoji = {}, {}, {}, set(), set()
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        kind, key, value = (line.split("\t") + ["", ""])[:3]
        key = normalize_bangla(key) if kind in ("unit", "cluster", "phala") else key
        if kind == "symbol":
            symbols.append(key)
        elif kind == "unit":
            units[key] = tuple(value.split())
        elif kind == "latin":
            latin.append((key, tuple(value.split())))
        elif kind == "inherent":
            inherent[key] = value == "keep"
        elif kind == "cluster":
            clusters[key] = normalize_bangla(value)
        elif kind == "phala":
            phala[key] = normalize_bangla(value)
        elif kind == "fold":
            folds[key] = value
        elif kind == "remove":
            removed.add(key)
        elif kind == "emoji":
            emoji.add(key)
    latin.sort(key=lambda item: -len(item[0]))
    return _Rules(
        tuple(symbols),
        units,
        tuple(latin),
        inherent,
        clusters,
        phala,
        folds,
        frozenset(removed),
        frozenset(emoji),
    )


def _collapse(symbols: list[str]) -> tuple[str, ...]:
    """Write doubled sounds once: আল্লাহ is *a l a h*, sotto is *s o t o*."""
    out: list[str] = []
    for s in symbols:
        if not out or out[-1] != s:
            out.append(s)
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# Bangla script


@dataclass
class _Node:
    kind: str  # "C" consonant, "V" vowel, "X" coda (ং, ৎ) with no inherent vowel
    sounds: tuple[str, ...]
    letter: str = ""
    vowel: tuple[str, ...] | None = None  # the vowel sign written after a consonant
    joined: bool = False  # followed by hasanta: part of a cluster with the next consonant


def _units_longest_first(rules: _Rules) -> list[str]:
    return sorted(rules.units, key=len, reverse=True)


@lru_cache(maxsize=1)
def _unit_keys() -> tuple[str, ...]:
    return tuple(_units_longest_first(_rules()))


_VOWEL_SIGNS = set("ািীুূৃেৈোৌ")
_CODAS = {"ং", "ৎ"}


def _bangla_nodes(word: str) -> list[_Node]:
    rules = _rules()
    for cluster, reading in rules.clusters.items():
        word = word.replace(cluster, reading)
    nodes: list[_Node] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch == HASANTA:
            nxt = word[i + 1] if i + 1 < len(word) else ""
            prev = nodes[-1] if nodes and nodes[-1].kind == "C" else None
            if prev is not None and nxt in rules.phala and prev.letter not in rules.phala[nxt]:
                i += 2  # a silent phala: the next vowel sign belongs to the letter before it
                continue
            if prev is not None:
                prev.joined = True
            i += 1
            continue
        key = next((k for k in _unit_keys() if word.startswith(k, i)), None)
        if key is None:
            i += 1  # chandrabindu, visarga, joiners: no sound of their own
            continue
        sounds = rules.units[key]
        if key in _VOWEL_SIGNS:
            if nodes and nodes[-1].kind == "C" and nodes[-1].vowel is None:
                nodes[-1].vowel = sounds
            else:
                nodes.append(_Node("V", sounds))
        elif key in _CODAS:
            nodes.append(_Node("X", sounds))
        elif len(key) == 1 and key in "অআইঈউঊএঐওঔ":
            nodes.append(_Node("V", sounds))
        else:
            nodes.append(_Node("C", sounds, letter=key))
        i += len(key)
    return nodes


def _has_vowel_after(node: _Node) -> bool:
    return node.kind == "V" or node.vowel is not None


def _bangla(word: str) -> tuple[str, ...]:
    rules = _rules()
    nodes = _bangla_nodes(normalize_bangla(word))
    out: list[str] = []
    last = len(nodes) - 1
    vowel_before = False  # whether the sound just written is a vowel
    for i, node in enumerate(nodes):
        out.extend(node.sounds)
        if node.kind != "C":
            vowel_before = node.kind == "V"
            continue
        if node.vowel is not None:
            out.extend(node.vowel)
            vowel_before = True
            continue
        if node.joined:
            vowel_before = False
            continue
        # An unwritten inherent vowel: keep it or drop it by its position in the word.
        start = i
        while start > 0 and nodes[start - 1].kind == "C" and nodes[start - 1].joined:
            start -= 1
        cluster = start < i
        if start == 0 and i == last:
            position = "single"
        elif start == 0:
            position = "first"
        elif i == last:
            position = "final_cluster" if cluster else "final"
        else:
            left = "C" if cluster or not vowel_before else "V"
            nxt = nodes[i + 1]
            if nxt.kind == "V":
                right = "V"
            elif nxt.kind == "C" and not nxt.joined and (nxt.vowel is not None or i + 1 < last):
                right = "V"  # the next consonant begins an open syllable
            else:
                right = "C"
            position = f"medial_{left}C_C{right}"
        keep = rules.inherent.get(position, True)
        if keep:
            out.append("o")
        vowel_before = keep
    return _collapse(out)


# ---------------------------------------------------------------------------------------------
# Banglish


def _banglish(word: str) -> tuple[str, ...]:
    rules = _rules()
    word = word.lower()
    if any(c.isalpha() for c in word):
        word = "".join(rules.folds.get(c, _SMS_FOLDS.get(c, c)) for c in word)
    word = "".join(c for c in word if c not in rules.removed)
    out: list[str] = []
    i = 0
    while i < len(word):
        for group, sounds in rules.latin:
            if word.startswith(group, i):
                out.extend(sounds)
                i += len(group)
                break
        else:
            i += 1  # apostrophes and letters outside the rules have no sound here
    return _collapse(out)


# ---------------------------------------------------------------------------------------------
# Public API


@dataclass(frozen=True)
class SoundWord:
    """A word of the input with its span and its sound symbols."""

    text: str
    start: int
    end: int
    symbols: tuple[str, ...]


def word_sound(word: str) -> tuple[str, ...]:
    """Sound symbols of one word in either script: ``"খারাপ"`` -> ``("kh", "a", "r", "a", "p")``."""
    bangla = sum(ord(c) in _BANGLA_LETTER for c in word)
    latin = sum(c.isascii() and c.isalpha() for c in word)
    return _bangla(word) if bangla > latin else _banglish(word)


def dhwanilipi(text: str) -> list[SoundWord]:
    """Every word of ``text`` with its sound symbols. Numbers, links and mentions become one
    symbol each; emoji, ``?`` and ``!`` are kept; other punctuation has no sound."""
    rules = _rules()
    words = []
    for t in tokenize(text):
        if t.kind in ("bangla", "latin", "other"):
            symbols = word_sound(t.text)
        elif t.kind == "number":
            symbols = (NUMBER,)
        elif t.kind == "url":
            symbols = (LINK,)
        elif t.kind == "mention":
            symbols = (MENTION,)
        elif t.kind == "emoji":
            symbols = (t.text if t.text in rules.emoji else EMOJI,)
        elif t.kind == "punct" and t.text[0] in "?!":
            symbols = (t.text[0],)
        else:
            continue
        if symbols:
            words.append(SoundWord(t.text, t.start, t.end, symbols))
    return words


def sound(text: str) -> str:
    """Dhwanilipi of ``text``: symbols separated by spaces, words by ``|``.

    >>> sound("তুই খারাপ মানুষ"), sound("tui kharap manush")
    ('t u i | kh a r a p | m a n u sh', 't u i | kh a r a p | m a n u sh')
    """
    return " | ".join(" ".join(w.symbols) for w in dhwanilipi(text))


def sound_key(word: str) -> str:
    """A compact key of one word's sound, one character per symbol: ``ভালো`` -> ``"valo"``,
    ``খারাপ`` -> ``"Karap"`` (``K`` is *kh*). Words with equal keys sound alike."""
    return "".join(_COMPACT.get(s, s) for s in word_sound(word))


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _compact_text(text: str) -> str:
    return " ".join("".join(_COMPACT.get(s, s) for s in w.symbols) for w in dhwanilipi(text))


def sound_distance(a: str, b: str) -> float:
    """How different two texts sound, from 0 (the same symbols) to 1: symbol edit distance
    divided by the longer length. Works across scripts: ``sound_distance("ভালোবাসা",
    "bhalobasha")`` is 0."""
    ka, kb = _compact_text(a), _compact_text(b)
    if not ka and not kb:
        return 0.0
    return _distance(ka, kb) / max(len(ka), len(kb))


def sounds_alike(a: str, b: str) -> bool:
    """Whether two texts, in either script, have the same Dhwanilipi."""
    return _compact_text(a) == _compact_text(b)


def symbols_from_key(key: str) -> tuple[str, ...]:
    """The symbols of a :func:`sound_key`."""
    return tuple(_EXPANDED.get(c, c) for c in key)
