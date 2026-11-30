"""Match text across scripts: find the Bangla-script original of Banglish words and sentences.

* **Words**: Dakshina's romanization lexicon. Distinct Bangla words are cut into pools of 1,000;
  every native speaker's romanization of a word is compared with all 1,000 words of its pool.
* **Sentences**: Dakshina's Wikipedia sentences, each romanized by a native speaker, in pools of
  1,000 sentences.

A match is right when the original is strictly the closest; a tie with another candidate counts
as a miss, since the method cannot tell them apart. Each method turns both sides into one form
and ranks by normalized edit distance.

Usage::

    python -m benchmarks.sound_benchmark --split test
"""

from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict
from collections.abc import Callable

from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from benchmarks.dakshina import load, load_sentences
from khichuri.normalize import normalize_bangla
from khichuri.sound import _compact_text
from khichuri.tokenize import tokenize
from khichuri.transliterate import bangla_key, roman_key, to_banglish, transliterate

POOL = 1000


def coarse(text: str) -> str:
    """khichuri's retrieval key, per word: vowels dropped, confusable letters merged."""
    keys = []
    for t in tokenize(text):
        if t.kind == "bangla":
            keys.append(bangla_key(normalize_bangla(t.text)))
        elif t.kind == "latin":
            keys.append(roman_key(t.text))
    return " ".join(keys)


Method = tuple[Callable[[str], str], Callable[[str], str]]  # (Banglish side, Bangla side)

METHODS: dict[str, Method] = {
    "Dhwanilipi on both sides": (_compact_text, _compact_text),
    "khichuri's coarse key on both sides": (coarse, coarse),
    "Transliterate the Banglish, compare letters": (
        lambda r: normalize_bangla(transliterate(r)),
        normalize_bangla,
    ),
    "Romanize the Bangla, compare letters": (
        str.lower,
        lambda n: to_banglish(normalize_bangla(n)).lower(),
    ),
}


def score(
    pools: list[tuple[list[str], list[tuple[str, int]]]], method: Method
) -> tuple[float, float]:
    """``pools``: (candidate originals, [(query, index of its original)]). Top-1 and top-5."""
    roman_side, native_side = method
    first = top5 = total = 0
    for originals, queries in pools:
        choices = [native_side(n) for n in originals]
        dist = cdist(
            [roman_side(q) for q, _ in queries],
            choices,
            scorer=Levenshtein.normalized_distance,
            workers=-1,
        )
        for row, (_, gold) in zip(dist, queries, strict=True):
            order = row.argsort(kind="stable")
            best = row[order[0]]
            first += order[0] == gold and (row == best).sum() == 1
            top5 += gold in order[:5]
            total += 1
    return first / total, top5 / total


def word_pools(split: str) -> list[tuple[list[str], list[tuple[str, int]]]]:
    spellings: dict[str, list[str]] = defaultdict(list)
    for native, roman, _ in load(split):
        spellings[normalize_bangla(native)].append(roman.lower())
    words = sorted(spellings)
    random.Random(7).shuffle(words)
    pools = []
    for i in range(0, len(words) - POOL + 1, POOL):
        originals = words[i : i + POOL]
        queries = [(r, j) for j, w in enumerate(originals) for r in spellings[w]]
        pools.append((originals, queries))
    return pools


def sentence_pools(split: str) -> list[tuple[list[str], list[tuple[str, int]]]]:
    pairs = load_sentences(split)
    pools = []
    for i in range(0, len(pairs) - POOL + 1, POOL):
        chunk = pairs[i : i + POOL]
        pools.append(([n for n, _ in chunk], [(r, j) for j, (_, r) in enumerate(chunk)]))
    return pools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    for title, pools in (
        ("Words", word_pools(args.split)),
        ("Sentences", sentence_pools(args.split)),
    ):
        n = sum(len(q) for _, q in pools)
        where = f"Dakshina bn {args.split}, {n} Banglish queries, {len(pools)} pools of {POOL}"
        print(f"\n{title}: {where}\n")
        print("| Method | Original ranked first | In top 5 | Seconds |\n|---|---|---|---|")
        for name, method in METHODS.items():
            start = time.perf_counter()
            first, top5 = score(pools, method)
            print(f"| {name} | {first:.1%} | {top5:.1%} | {time.perf_counter() - start:.0f} |")


if __name__ == "__main__":
    main()
