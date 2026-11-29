import pytest

from khichuri.romanize import romanize, sms_variants


def spellings(word, k=10):
    return [text for text, _ in romanize(word, k=k)]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("ভালো", {"valo", "bhalo"}),
        ("আমি", {"ami"}),
        ("তুমি", {"tumi"}),
        ("করছি", {"korchi", "korsi"}),
        ("কেমন", {"kemon"}),
        ("আছে", {"ache", "achhe", "ase", "a6e"}),
        ("একটা", {"ekta", "akta"}),
        ("আমাদের", {"amader"}),
        ("কথা", {"kotha"}),
        ("ভাত", {"vat", "bhat"}),
        ("সত্য", {"sotto", "sottyo"}),
        ("যাওয়া", {"jaoya", "jaowa"}),
        ("বাংলা", {"bangla"}),
        ("রং", {"rong"}),
        ("হঠাৎ", {"hothat"}),
    ],
)
def test_common_spellings_are_generated(word, expected):
    assert expected <= set(spellings(word, k=20))


def test_most_likely_spelling_first():
    assert spellings("আমার")[0] == "amar"
    assert spellings("করতে")[0] == "korte"


def test_probabilities_sum_to_one():
    assert sum(p for _, p in romanize("ভালোবাসা")) == pytest.approx(1.0)


def test_non_words_are_skipped():
    assert romanize("১২৩") == []
    assert romanize("abc") == []
    assert romanize("") == []


def test_sms_variants():
    assert sms_variants("korte") == ["krte"]
    assert "kmn" in sms_variants("kemon")
    assert "tmr" in sms_variants("tomar")
    assert "2mi" in sms_variants("tumi")
    assert "2mar" in sms_variants("tomar")
    assert sms_variants("ki") == []
