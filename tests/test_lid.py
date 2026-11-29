import pytest

from khichuri.lid import LanguageIdentifier, features, load_model


def test_features_mark_word_boundaries_and_include_whole_word():
    grams = features("Ami")
    assert "^a" in grams and "mi$" in grams and "^ami$" in grams
    assert " ami" in grams


def toy_identifier(word_scores, switch_prob=0.1):
    """Identifier whose score for a word is exactly ``word_scores[word]``."""
    model = {
        "llr": {" " + w: s for w, s in word_scores.items()},
        "default": 0.0,
        "temperature": 1.0,
        "switch_prob": switch_prob,
    }
    return LanguageIdentifier(model)


def test_context_flips_weakly_english_word_between_banglish_words():
    lid = toy_identifier({"ami": 4.0, "jabo": 4.0, "the": -4.0, "end": -4.0, "to": -0.5})
    assert lid.tag_words(["ami", "to", "jabo"]) == ["bn-Latn", "bn-Latn", "bn-Latn"]
    assert lid.tag_words(["the", "to", "end"]) == ["en", "en", "en"]


def test_strong_evidence_survives_context():
    lid = toy_identifier({"ami": 4.0, "jabo": 4.0, "phone": -6.0})
    assert lid.tag_words(["ami", "phone", "jabo"]) == ["bn-Latn", "en", "bn-Latn"]


def test_non_latin_tokens():
    lid = toy_identifier({})
    assert lid.tag_words(["আমি", "!", "😂", "123"]) == ["bn", None, None, None]
    assert lid.probabilities([]) == []


def test_packaged_model_loads():
    model = load_model()
    assert model["llr"] and 0 < model["switch_prob"] < 1 and model["temperature"] > 0


@pytest.mark.parametrize("word", ["ami", "tumi", "korchi", "bhalo", "valobashi", "kemon", "2mi"])
def test_packaged_model_banglish_words(word):
    assert LanguageIdentifier.default().word_score(word) > 0


@pytest.mark.parametrize("word", ["the", "because", "phone", "screenshot", "beautiful", "plz"])
def test_packaged_model_english_words(word):
    assert LanguageIdentifier.default().word_score(word) < 0


def test_packaged_model_on_code_mixed_sentence():
    words = "ami kal office e jabo na , meeting ta cancel hoye geche".split()
    tags = LanguageIdentifier.default().tag_words(words)
    expected = {  # unambiguous words only
        "ami": "bn-Latn",
        "kal": "bn-Latn",
        "jabo": "bn-Latn",
        "hoye": "bn-Latn",
        "geche": "bn-Latn",
        "office": "en",
        "meeting": "en",
        "cancel": "en",
    }
    assert {w: t for w, t in zip(words, tags, strict=True) if w in expected} == expected
    assert tags[words.index(",")] is None


def test_multi_token_words_use_longest_latin_part():
    toy = toy_identifier({"faculty": -5.0, "it's": -5.0})
    assert toy.tag_words(["faculty:it's", "আমি,", "!!"]) == ["en", "bn", None]
