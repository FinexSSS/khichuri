"""Tune model hyperparameters on the ICON *dev* split (never on test).

Coordinate search: each parameter in turn is set to its best grid value, for two passes.
Ties go to the smaller model.

Usage::

    python -m training.tune           # prints the best Params; pass them to build_model
"""

from __future__ import annotations

from dataclasses import asdict, replace

from benchmarks.benchmark import evaluate, load
from khichuri.lid import LanguageIdentifier
from training.build_model import Params, bangla_lexicon, build, count_features, english_lexicon

GRID = {
    "beta": [0.3, 0.5, 0.7, 1.0],
    "n_bn": [30_000, 60_000, 100_000],
    "n_en": [30_000, 60_000, 100_000],
    "variants": [4, 8, 12],
    "alpha": [0.1, 0.5, 2.0],
    "min_count": [2.0, 5.0, 10.0],
    "temperature": [2.0, 3.0, 4.0, 6.0, 8.0],
    "switch_prob": [0.05, 0.1, 0.2, 0.3, 0.4],
    "prior": [-1.0, -0.5, 0.0, 0.5, 1.0],
}


def main() -> None:
    dev = load("dev")
    bn_cache: dict[tuple, object] = {}
    en_cache: dict[tuple, object] = {}

    def run(params: Params) -> tuple[float, int]:
        bn_key = (params.beta, params.n_bn, params.variants)
        en_key = (params.beta, params.n_en)
        if bn_key not in bn_cache:
            bn_cache[bn_key] = count_features(bangla_lexicon(params))
        if en_key not in en_cache:
            en_cache[en_key] = count_features(english_lexicon(params))
        model = build(params, bn_cache[bn_key], en_cache[en_key])
        accuracy = evaluate(LanguageIdentifier(model), dev)["accuracy"]
        return accuracy, len(model["llr"])

    best = Params()
    best_score = run(best)
    print(f"start: {best_score[0]:.2%}")
    for sweep in range(2):
        for name, values in GRID.items():
            for value in values:
                candidate = replace(best, **{name: value})
                accuracy, size = run(candidate)
                if (accuracy, -size) > (best_score[0], -best_score[1]):
                    best, best_score = candidate, (accuracy, size)
            print(f"pass {sweep + 1} {name}={getattr(best, name)}: {best_score[0]:.2%}")

    print(f"\nbest dev accuracy {best_score[0]:.2%} with {best_score[1]} n-grams")
    print(" ".join(f"--{k.replace('_', '-')} {v}" for k, v in asdict(best).items()))


if __name__ == "__main__":
    main()
