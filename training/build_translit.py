"""Build the transliteration vocabulary shipped as ``src/khichuri/data/translit.json.gz``.

The vocabulary is wordfreq's Bangla word list (CC BY-SA 4.0) grouped by phonetic key. Scoring
parameters are tuned on the Dakshina *dev* split (word-disjoint from test).

Usage::

    pip install -e ".[train]"
    python -m training.build_translit           # build with the tuned defaults
    python -m training.build_translit --tune    # grid-search parameters on Dakshina dev
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from khichuri.normalize import normalize_bangla
from khichuri.romanize import romanize, spellings
from khichuri.transliterate import bangla_key, phonetic, roman_key

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "src" / "khichuri" / "data" / "translit.json.gz"
_BANGLA_WORD = re.compile("[ঀ-৥ৰ-৿]+")


@dataclass
class Params:
    """Defaults are the values chosen by ``--tune`` on the Dakshina dev split."""

    n_words: int = 150_000  # vocabulary size (most frequent wordfreq Bangla words)
    per_key: int = 80  # candidates kept per phonetic key, most frequent first
    variants: int = 12  # romanizer spellings compared per candidate
    prior_weight: float = 1.0  # weight of the word's Zipf frequency
    edit_penalty: float = 5.0  # log-score cost per character edit

    def scoring(self) -> dict:
        keys = ("variants", "prior_weight", "edit_penalty")
        return {k: getattr(self, k) for k in keys}


def vocabulary(n_words: int) -> list[tuple[str, float]]:
    """(normalized word, Zipf frequency), most frequent first."""
    from wordfreq import top_n_list, zipf_frequency

    best: dict[str, float] = {}
    for raw in top_n_list("bn", n_words):
        word = normalize_bangla(raw)
        if _BANGLA_WORD.fullmatch(word) and romanize(word, k=1):
            best[word] = max(best.get(word, 0.0), zipf_frequency(raw, "bn"))
    return sorted(best.items(), key=lambda item: -item[1])


def build(params: Params) -> dict:
    keys: dict[str, list] = defaultdict(list)
    for word, zipf in vocabulary(params.n_words):
        bucket = keys[bangla_key(word)]
        if len(bucket) < params.per_key:
            bucket.append([word, round(zipf, 2)])
    return {"format": 1, "params": params.scoring(), "keys": dict(keys)}


def save(vocab: dict) -> None:
    with gzip.open(OUT_PATH, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(vocab, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB, {len(vocab['keys'])} keys)")


def tune() -> Params:
    """Grid search on Dakshina dev; candidates are scored once, then re-ranked per setting."""
    from rapidfuzz.distance import Levenshtein

    from benchmarks.dakshina import load

    rows = load("dev")
    max_words, max_per_key, max_variants = 237_000, 80, 12
    vocab = vocabulary(max_words)
    rank = {word: i for i, (word, _) in enumerate(vocab)}
    by_key: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for word, zipf in vocab:
        by_key[bangla_key(word)].append((word, zipf))

    def channel(roman: str, options: list[tuple[str, float]]) -> list[tuple[float, int]]:
        return [(math.log(p), Levenshtein.distance(roman, s)) for s, p in options]

    # Per row: gold, fallback, [(word, zipf, rank, romanize channel, SMS channel)]. The SMS
    # spellings that spellings() appends are kept apart so every ``variants`` value includes them.
    prepared = []
    for native, roman, _ in rows:
        roman = roman.lower()
        cands = []
        for word, zipf in by_key.get(roman_key(roman), [])[:max_per_key]:
            full = spellings(word, k=max_variants)
            n_rom = len(romanize(word, k=max_variants))
            rom, sms = channel(roman, full[:n_rom]), channel(roman, full[n_rom:])
            cands.append((word, zipf, rank[word], rom, sms))
        prepared.append((normalize_bangla(native), normalize_bangla(phonetic(roman)), cands))

    def accuracy(p: Params) -> float:
        correct = 0
        for gold, fallback, cands in prepared:
            best_word, best_score, kept = None, -math.inf, 0
            for word, zipf, word_rank, rom, sms in cands:
                if word_rank >= p.n_words:
                    continue
                kept += 1
                if kept > p.per_key:
                    break
                score = p.prior_weight * zipf + max(
                    logp - p.edit_penalty * edits for logp, edits in rom[: p.variants] + sms
                )
                if score > best_score:
                    best_word, best_score = word, score
            predicted = best_word or fallback
            correct += predicted == gold
        return correct / len(prepared)

    grid = {
        "n_words": [30_000, 60_000, 100_000, 150_000, 237_000],
        "per_key": [10, 20, 40, 80],
        "variants": [4, 8, 12],
        "prior_weight": [0.0, 0.25, 0.5, 1.0, 2.0],
        "edit_penalty": [0.5, 1.0, 2.0, 3.0, 5.0],
    }
    best, best_acc = Params(), accuracy(Params())
    print(f"start: {best_acc:.2%}")
    for sweep in range(2):
        for name, values in grid.items():
            for value in values:
                candidate = replace(best, **{name: value})
                acc = accuracy(candidate)
                if acc > best_acc:
                    best, best_acc = candidate, acc
            print(f"pass {sweep + 1} {name}={getattr(best, name)}: {best_acc:.2%}")
    print(f"\nbest dev accuracy {best_acc:.2%}: {best}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tune", action="store_true", help="grid-search on Dakshina dev first")
    params = tune() if parser.parse_args().tune else Params()
    save(build(params))


if __name__ == "__main__":
    main()
