import pytest

from khichuri.tokenize import tokenize


def pairs(text):
    return [(t.text, t.kind) for t in tokenize(text)]


def test_code_mixed_sentence():
    assert pairs("amar phone e screenshot er option ache, তাই না?") == [
        ("amar", "latin"),
        ("phone", "latin"),
        ("e", "latin"),
        ("screenshot", "latin"),
        ("er", "latin"),
        ("option", "latin"),
        ("ache", "latin"),
        (",", "punct"),
        ("তাই", "bangla"),
        ("না", "bangla"),
        ("?", "punct"),
    ]


@pytest.mark.parametrize(
    "word", ["2mi", "likhe6o", "a6o", "2nd", "don't", "café", "check-in", "e-mail"]
)
def test_latin_words_may_contain_digits_and_apostrophes(word):
    assert pairs(word) == [(word, "latin")]


def test_bangla_words_keep_vowel_signs_and_joiners():
    assert pairs("ক্‌ষমা বাংলাদেশ") == [("ক্‌ষমা", "bangla"), ("বাংলাদেশ", "bangla")]


def test_numbers_in_both_scripts():
    assert pairs("10:30 ১০টা 3.14") == [
        ("10:30", "number"),
        ("১০", "number"),
        ("টা", "bangla"),
        ("3.14", "number"),
    ]


def test_social_media_entities():
    assert pairs("@rahim #বাংলাদেশ dekho https://example.com/a?b=1.") == [
        ("@rahim", "mention"),
        ("#বাংলাদেশ", "hashtag"),
        ("dekho", "latin"),
        ("https://example.com/a?b=1", "url"),
        (".", "punct"),
    ]


def test_emoji_and_emoticons():
    assert pairs("valo 😂😂 :) 👍🏽") == [
        ("valo", "latin"),
        ("😂", "emoji"),
        ("😂", "emoji"),
        (":)", "emoji"),
        ("👍🏽", "emoji"),
    ]


def test_repeated_punctuation_grouped_and_danda():
    assert pairs("ki!!! ভালো।") == [
        ("ki", "latin"),
        ("!!!", "punct"),
        ("ভালো", "bangla"),
        ("।", "punct"),
    ]


def test_other_scripts():
    assert pairs("नमस्ते")[0][1] == "other"


def test_spans_point_back_into_text():
    text = "ami  ভালো আছি 😊"
    for token in tokenize(text):
        assert text[token.start : token.end] == token.text


def test_hyphen_only_joins_latin_letters():
    assert pairs("Facebook-এ --") == [
        ("Facebook", "latin"),
        ("-", "punct"),
        ("এ", "bangla"),
        ("--", "punct"),
    ]
