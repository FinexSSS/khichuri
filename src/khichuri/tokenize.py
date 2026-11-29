"""Script-aware tokenizer for code-mixed Bangla/English social media text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["url", "mention", "hashtag", "emoji", "latin", "number", "bangla", "other", "punct"]

_LATIN = "A-Za-zÀ-ɏ"
_BANGLA = "ঀ-৥ৰ-৿‌‍"  # Bangla block without digits, plus joiners
_EMOJI = "\U0001f000-\U0001faff☀-➿⬀-⯿"

# Order matters: earlier alternatives win at the same position.
_TOKEN = re.compile(
    "|".join(
        [
            r"(?P<url>(?:https?://|www\.)\S+?)(?=[.,!?)\]]*(?:\s|$))",
            rf"(?P<mention>@[\w{_BANGLA}]+)",
            rf"(?P<hashtag>#[\w{_BANGLA}]+)",
            rf"(?P<emoji>[{_EMOJI}](?:[️\U0001f3fb-\U0001f3ff]|‍[{_EMOJI}])*"
            r"|(?<!\S)[:;=][-']?[)(DPp](?!\S))",
            # Banglish uses digits as letters ("2mi" = tumi, "likhe6o" = likhechho), so a Latin
            # word may contain digits as long as it has at least one letter. Apostrophes and
            # hyphens between letters stay inside the word ("don't", "check-in").
            rf"(?P<latin>[0-9]*[{_LATIN}](?:[{_LATIN}0-9]|['’-](?=[{_LATIN}]))*)",
            r"(?P<number>\d+(?:[.,:/]\d+)*)",
            rf"(?P<bangla>[{_BANGLA}]+)",
            r"(?P<other>[^\W\d_]+)",
            r"(?P<punct>(?P<p>[^\w\s])(?P=p)*)",
        ]
    )
)


@dataclass(frozen=True)
class Token:
    """A token with its character span in the original text and its script kind."""

    text: str
    start: int
    end: int
    kind: Kind


def tokenize(text: str) -> list[Token]:
    """Split ``text`` into tokens, tagging each with the script or symbol class it belongs to.

    Kinds: ``bangla`` (Bangla script word), ``latin`` (Latin-script word, either English or
    romanized Bangla), ``number``, ``url``, ``mention``, ``hashtag``, ``emoji`` (including simple
    emoticons such as ``:)``), ``punct`` and ``other`` (letters of any other script).
    """
    return [
        Token(match.group(), match.start(), match.end(), match.lastgroup)  # type: ignore[arg-type]
        for match in _TOKEN.finditer(text)
    ]
