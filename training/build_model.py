"""Build the language-ID model shipped as ``src/khichuri/data/lid.json.gz``.

Training data is generated, not scraped: frequent Bangla words from ``wordfreq`` are expanded
into realistic Banglish spellings by :mod:`khichuri.romanize`, and contrasted with frequent
English words plus a small list of informal English spellings. wordfreq data is CC BY-SA 4.0.

Usage::

    pip install -e ".[train]"
    python -m training.build_model            # defaults (tuned values)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from khichuri.lid import features
from khichuri.normalize import normalize_bangla
from khichuri.romanize import romanize, sms_variants

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "src" / "khichuri" / "data" / "lid.json.gz"
SLANG_PATH = Path(__file__).with_name("english_slang.txt")

_BANGLA_WORD = re.compile("[ঀ-৥ৰ-৿]+")
_ENGLISH_WORD = re.compile("[a-z][a-z']*")
_SCALE = 1e6  # each class's lexicon weights are rescaled to sum to this


@dataclass
class Params:
    """Defaults are the values chosen by ``training/tune.py`` on the ICON dev split."""

    n_bn: int = 30_000  # Bangla words taken from wordfreq
    n_en: int = 30_000  # English words taken from wordfreq
    variants: int = 4  # Banglish spellings per Bangla word
    beta: float = 1.0  # word weight = frequency ** beta (0 = every word equal)
    alpha: float = 0.1  # additive smoothing, in rescaled count units
    min_count: float = 2.0  # drop n-grams rarer than this in both classes combined
    temperature: float = 4.0
    switch_prob: float = 0.2
    prior: float = 0.5  # log-odds bias towards romanized Bangla


def _rescale(weights: Counter[str]) -> Counter[str]:
    total = sum(weights.values())
    return Counter({w: v * _SCALE / total for w, v in weights.items()})


def bangla_lexicon(params: Params) -> Counter[str]:
    """Banglish spelling -> weight."""
    from wordfreq import top_n_list, word_frequency

    weights: Counter[str] = Counter()
    for raw in top_n_list("bn", params.n_bn):
        word = normalize_bangla(raw)
        if not _BANGLA_WORD.fullmatch(word):
            continue
        weight = word_frequency(raw, "bn") ** params.beta
        spellings = romanize(word, k=params.variants)
        for text, p in spellings:
            weights[text] += weight * p
        if spellings:
            for text in sms_variants(spellings[0][0]):
                weights[text] += weight * 0.05
    return _rescale(weights)


def english_lexicon(params: Params) -> Counter[str]:
    """English word -> weight."""
    from wordfreq import top_n_list, word_frequency

    weights: Counter[str] = Counter()
    words = [w for w in top_n_list("en", params.n_en) if _ENGLISH_WORD.fullmatch(w)]
    for word in words:
        weights[word] += word_frequency(word, "en") ** params.beta
    slang_weight = weights[words[min(2000, len(words) - 1)]]
    for line in SLANG_PATH.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            weights[line.strip()] += slang_weight
    return _rescale(weights)


def count_features(lexicon: Counter[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for word, weight in lexicon.items():
        for feature in features(word):
            counts[feature] += weight
    return counts


def build(params: Params, bn_counts: Counter[str], en_counts: Counter[str]) -> dict:
    """Turn per-class feature counts into a Naive Bayes log-likelihood-ratio model."""
    vocab = bn_counts.keys() | en_counts.keys()
    a, size = params.alpha, len(vocab)
    log_bn_total = math.log(sum(bn_counts.values()) + a * size)
    log_en_total = math.log(sum(en_counts.values()) + a * size)
    llr = {}
    for f in vocab:
        b, e = bn_counts.get(f, 0.0), en_counts.get(f, 0.0)
        if b + e >= params.min_count:
            llr[f] = round(math.log(b + a) - log_bn_total - math.log(e + a) + log_en_total, 3)
    return {
        "format": 1,
        "params": asdict(params),
        "temperature": params.temperature,
        "switch_prob": params.switch_prob,
        "prior": params.prior,
        "default": round(log_en_total - log_bn_total, 4),
        "llr": llr,
    }


def save(model: dict, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(model, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, value in asdict(Params()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    params = Params(**vars(parser.parse_args()))
    bn_counts = count_features(bangla_lexicon(params))
    en_counts = count_features(english_lexicon(params))
    model = build(params, bn_counts, en_counts)
    save(model)
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"wrote {MODEL_PATH} ({size_mb:.2f} MB, {len(model['llr'])} n-grams)")


if __name__ == "__main__":
    main()
