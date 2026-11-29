"""Benchmark Banglish -> Bangla transliteration on the Dakshina Bengali romanization lexicon.

Each row pairs a Bangla word with one romanization written by a native speaker. A prediction
is correct if it equals the Bangla word after Unicode normalization. CER is the character edit
distance divided by the length of the reference word.

Usage::

    python -m benchmarks.translit_benchmark --split test
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from benchmarks.dakshina import load
from khichuri.normalize import normalize_bangla
from khichuri.transliterate import phonetic, transliterate_word


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(fn: Callable[[str], str], rows: list[tuple[str, str, int]]) -> tuple[float, float]:
    correct, errors, chars = 0, 0, 0
    for native, roman, _ in rows:
        gold, pred = normalize_bangla(native), normalize_bangla(fn(roman))
        correct += gold == pred
        errors += edit_distance(pred, gold)
        chars += len(gold)
    return correct / len(rows), errors / chars


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark khichuri transliteration.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    rows = load(args.split)

    systems: dict[str, Callable[[str], str]] = {
        "khichuri (lexicon + rules)": transliterate_word,
        "khichuri rules only": phonetic,
    }
    try:
        import avro  # avro.py, the Python port of the Avro Phonetic keyboard

        systems["Avro Phonetic (avro.py)"] = avro.parse
    except ImportError:
        pass

    print(f"Dakshina bn {args.split}: {len(rows)} (word, romanization) pairs\n")
    print("| System | Word accuracy | CER |\n|---|---|---|")
    for name, fn in systems.items():
        accuracy, cer = evaluate(fn, rows)
        print(f"| {name} | {accuracy:.1%} | {cer:.1%} |")


if __name__ == "__main__":
    main()
