"""Word-level language identification for code-mixed Bangla/English text.

Bangla-script words are trivially ``bn``. The hard case is Latin script, where ``ami``, ``to``
and ``more`` may be romanized Bangla (BCP 47 ``bn-Latn``) or English (``en``). Each Latin word
gets a log-odds score from a character n-gram Naive Bayes model; a two-state hidden Markov model
then smooths the scores with sentence context, because languages switch in runs, not per word.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Literal

from khichuri.tokenize import Kind, tokenize

Lang = Literal["bn", "bn-Latn", "en"]

MAX_N = 5


def features(word: str) -> list[str]:
    """Character 1..5-grams of ``^word$`` plus the whole word (prefixed with a space)."""
    marked = f"^{word.lower()}$"
    grams = [marked[i : i + n] for n in range(1, MAX_N + 1) for i in range(len(marked) - n + 1)]
    grams.append(" " + word.lower())
    return grams


def _logaddexp(a: float, b: float) -> float:
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


class LanguageIdentifier:
    """Scores Latin-script words as romanized Bangla vs English, with context smoothing.

    Args:
        model: A model dict as produced by ``training/build_model.py``.
        temperature: Divides raw Naive Bayes scores, which are overconfident because n-grams
            overlap. Defaults to the value tuned on held-out data and stored in the model.
        switch_prob: HMM probability that the language changes between consecutive Latin words.
    """

    def __init__(
        self,
        model: dict,
        temperature: float | None = None,
        switch_prob: float | None = None,
    ) -> None:
        self._llr: dict[str, float] = model["llr"]
        self._default: float = model["default"]
        self._prior: float = model.get("prior", 0.0)
        self.temperature = temperature if temperature is not None else model["temperature"]
        self.switch_prob = switch_prob if switch_prob is not None else model["switch_prob"]

    @classmethod
    def default(cls) -> LanguageIdentifier:
        """The identifier backed by the model packaged with khichuri."""
        return _default_identifier()

    def word_score(self, word: str) -> float:
        """Log-odds that a Latin-script ``word`` is romanized Bangla (positive) vs English."""
        llr, default = self._llr, self._default
        raw = sum(llr.get(f, default) for f in features(word))
        return self._prior + raw / self.temperature

    def probabilities(self, words: list[str]) -> list[float]:
        """P(romanized Bangla) for each word of a Latin-script word sequence, using context."""
        scores = [self.word_score(w) for w in words]
        if not scores:
            return []
        stay, switch = math.log(1 - self.switch_prob), math.log(self.switch_prob)
        n = len(scores)
        fwd = [(0.0, 0.0)] * n
        bwd = [(0.0, 0.0)] * n
        fwd[0] = (scores[0] / 2, -scores[0] / 2)
        for i in range(1, n):
            b, e = fwd[i - 1]
            half = scores[i] / 2
            fwd[i] = (
                half + _logaddexp(b + stay, e + switch),
                -half + _logaddexp(b + switch, e + stay),
            )
        for i in range(n - 2, -1, -1):
            b, e = bwd[i + 1]
            half = scores[i + 1] / 2
            bwd[i] = (
                _logaddexp(stay + half + b, switch - half + e),
                _logaddexp(switch + half + b, stay - half + e),
            )
        out = []
        for (fb, fe), (bb, be) in zip(fwd, bwd, strict=True):
            log_odds = (fb + bb) - (fe + be)
            out.append(1 / (1 + math.exp(-max(min(log_odds, 50.0), -50.0))))
        return out

    def tag_words(self, words: list[str]) -> list[Lang | None]:
        """Language of each pre-split word: ``bn``, ``bn-Latn``, ``en`` or None for non-words.

        Context smoothing runs over the Latin-script words only: a Latin word inside a
        Bangla-script sentence is usually English, so Bangla-script neighbours are not evidence.
        A word that splits into several tokens (``faculty:it's``) is labelled by its longest
        Latin-script token, or ``bn`` if it has Bangla script but no Latin.
        """
        tags: list[Lang | None] = []
        latin_idx: list[int] = []
        latin_words: list[str] = []
        for i, word in enumerate(words):
            tokens = tokenize(word)
            latin = [t.text for t in tokens if t.kind == "latin"]
            if latin:
                latin_idx.append(i)
                latin_words.append(max(latin, key=len))
            tags.append("bn" if not latin and any(t.kind == "bangla" for t in tokens) else None)
        for i, p in zip(latin_idx, self.probabilities(latin_words), strict=True):
            tags[i] = "bn-Latn" if p >= 0.5 else "en"
        return tags


def load_model(path=None) -> dict:
    """Load a gzipped JSON model; defaults to the one packaged with khichuri."""
    if path is None:
        path = resources.files("khichuri").joinpath("data/lid.json.gz")
    with path.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _default_identifier() -> LanguageIdentifier:
    return LanguageIdentifier(load_model())


@dataclass(frozen=True)
class TaggedToken:
    """A token with its span, script kind, language and confidence.

    ``lang`` is ``bn`` (Bangla script), ``bn-Latn`` (romanized Bangla), ``en`` or None for
    non-words. ``confidence`` is the probability of ``lang`` (1.0 for Bangla script).
    """

    text: str
    start: int
    end: int
    kind: Kind
    lang: Lang | None
    confidence: float | None


def analyze(text: str, identifier: LanguageIdentifier | None = None) -> list[TaggedToken]:
    """Tokenize ``text`` and identify the language of every word, using sentence context."""
    identifier = identifier or LanguageIdentifier.default()
    tokens = tokenize(text)
    p_bangla = iter(identifier.probabilities([t.text for t in tokens if t.kind == "latin"]))
    out = []
    for t in tokens:
        lang: Lang | None = None
        confidence: float | None = None
        if t.kind == "bangla":
            lang, confidence = "bn", 1.0
        elif t.kind == "latin":
            p = next(p_bangla)
            lang, confidence = ("bn-Latn", p) if p >= 0.5 else ("en", 1 - p)
        out.append(TaggedToken(t.text, t.start, t.end, t.kind, lang, confidence))
    return out
