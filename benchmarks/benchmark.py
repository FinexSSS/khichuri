"""Benchmark khichuri's language identifier on the ICON code-mixed Bangla-English data.

The data comes from Dutta (2022), github.com/aparnadutta/code-mixed-lid, which relabels the ICON
2015/2016 shared-task data. That repository has no license, so this script downloads the files
at run time into ``benchmarks/data/`` (git-ignored) and nothing from them is redistributed or
trained on. Only tokens whose gold label is ``bn`` (romanized Bangla) or ``en`` are scored.

Usage::

    python -m benchmarks.benchmark --split test
"""

from __future__ import annotations

import argparse
import urllib.request
from collections import Counter
from pathlib import Path

from khichuri.lid import LanguageIdentifier, load_model

DATA_DIR = Path(__file__).with_name("data")
BASE = "https://raw.githubusercontent.com/aparnadutta/code-mixed-lid/main/"
FILES = {
    "dev": "train_dev_test_data/dev.txt",
    "test": "train_dev_test_data/test.txt",
    "dutta_test_predictions": "eval_output/test_predictions.txt",
}
GOLD_TO_OURS = {"bn": "bn-Latn", "en": "en"}

Sentence = list[tuple[str, str]]


def load(name: str) -> list[Sentence]:
    path = DATA_DIR / Path(FILES[name]).name
    if name == "dutta_test_predictions":
        path = DATA_DIR / "dutta_test_predictions.txt"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(BASE + FILES[name], path)
    sentences = []
    for line in path.read_text(encoding="utf-8").splitlines():
        pairs = [tuple(tok.rsplit("/", 1)) for tok in line.split() if "/" in tok[1:]]
        sentences.append([(word, tag) for word, tag in pairs])
    return sentences


def score(gold: list[str], predicted: list[str | None]) -> dict:
    """Accuracy and per-class precision/recall/F1 over tokens with gold bn-Latn or en."""
    pairs = [(g, p) for g, p in zip(gold, predicted, strict=True)]
    correct = sum(g == p for g, p in pairs)
    result = {"tokens": len(pairs), "accuracy": correct / len(pairs)}
    for label in ("bn-Latn", "en"):
        tp = sum(g == label and p == label for g, p in pairs)
        fp = sum(g != label and p == label for g, p in pairs)
        fn = sum(g == label and p != label for g, p in pairs)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {"precision": precision, "recall": recall, "f1": f1}
    return result


def evaluate(identifier: LanguageIdentifier, sentences: list[Sentence]) -> dict:
    gold, predicted = [], []
    for sentence in sentences:
        tags = identifier.tag_words([word for word, _ in sentence])
        for (_, tag), ours in zip(sentence, tags, strict=True):
            if tag in GOLD_TO_OURS:
                gold.append(GOLD_TO_OURS[tag])
                predicted.append(ours)
    return score(gold, predicted)


def evaluate_dutta(gold_sentences: list[Sentence], predicted_sentences: list[Sentence]) -> dict:
    """Dutta's BiLSTM predictions, restricted to the same bn/en tokens."""
    gold, predicted = [], []
    for gold_sentence, pred_sentence in zip(gold_sentences, predicted_sentences, strict=True):
        for (_, tag), (_, pred) in zip(gold_sentence, pred_sentence, strict=True):
            if tag in GOLD_TO_OURS:
                gold.append(GOLD_TO_OURS[tag])
                predicted.append(GOLD_TO_OURS.get(pred))
    return score(gold, predicted)


class DictionaryBaseline:
    """Naive baseline: a Latin word is English iff it is among wordfreq's top 30k English words."""

    def __init__(self) -> None:
        from wordfreq import top_n_list

        self._english = set(top_n_list("en", 30_000))
        self._lid = LanguageIdentifier(load_model())

    def tag_words(self, words: list[str]) -> list[str | None]:
        tags = self._lid.tag_words(words)  # reuse its script detection only
        return [
            ("en" if w.lower() in self._english else "bn-Latn") if t in ("en", "bn-Latn") else t
            for w, t in zip(words, tags, strict=True)
        ]


def format_row(name: str, result: dict) -> str:
    return (
        f"| {name} | {result['accuracy']:.1%} | {result['bn-Latn']['f1']:.1%} "
        f"| {result['en']['f1']:.1%} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark khichuri language ID.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

    sentences = load(args.split)
    labels = Counter(tag for s in sentences for _, tag in s if tag in GOLD_TO_OURS)
    print(f"{args.split}: {len(sentences)} posts, {labels['bn']} bn + {labels['en']} en tokens\n")
    print("| Model | Accuracy | bn-Latn F1 | en F1 |\n|---|---|---|---|")
    print(format_row("khichuri", evaluate(LanguageIdentifier.default(), sentences)))
    no_context = LanguageIdentifier(load_model(), switch_prob=0.5)  # transitions carry no info
    print(format_row("khichuri, context smoothing off", evaluate(no_context, sentences)))
    print(format_row("English dictionary lookup", evaluate(DictionaryBaseline(), sentences)))
    if args.split == "test":
        dutta = evaluate_dutta(sentences, load("dutta_test_predictions"))
        print(format_row("Dutta 2022 BiLSTM (trained on ICON)", dutta))


if __name__ == "__main__":
    main()
