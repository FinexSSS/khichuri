import pytest

from khichuri.normalize import normalize_bangla
from khichuri.transliterate import (
    bangla_key,
    phonetic,
    roman_key,
    transliterate,
    transliterate_word,
)


def nb(text):
    return normalize_bangla(text)


@pytest.mark.parametrize(
    ("roman", "bangla"),
    [
        ("ami", "আমি"),
        ("valo", "ভালো"),
        ("kemon", "কেমন"),
        ("bondhu", "বন্ধু"),
        ("rasta", "রাস্তা"),
        ("prem", "প্রেম"),
        ("byapar", "ব্যাপার"),
        ("bhai", "ভাই"),
        ("boi", "বই"),
        ("khawa", "খাওয়া"),
        ("bangla", "বাংলা"),
    ],
)
def test_phonetic_rules(roman, bangla):
    assert nb(phonetic(roman)) == nb(bangla)


@pytest.mark.parametrize(
    ("bangla", "roman"),
    [
        ("ভালোবাসি", "valobashi"),
        ("ভালোবাসি", "bhalobasi"),
        ("করছি", "korchi"),
        ("করছি", "kor6i"),
        ("বিশ্বাস", "biswas"),
        ("বিশ্বাস", "bisshash"),
        ("সত্যি", "shotti"),
        ("ক্ষমা", "khoma"),
        ("বাংলা", "bangla"),
        ("তুমি", "2mi"),
        ("একটা", "akta"),
        ("আছে", "ache"),
    ],
)
def test_keys_agree_across_spellings(bangla, roman):
    assert bangla_key(nb(bangla)) == roman_key(roman)


@pytest.mark.parametrize(
    ("roman", "bangla"),
    [
        ("ami", "আমি"),
        ("tumi", "তুমি"),
        ("tomake", "তোমাকে"),
        ("valobashi", "ভালোবাসি"),
        ("korchi", "করছি"),
        ("kemon", "কেমন"),
        ("ache", "আছে"),
        ("geche", "গেছে"),
        ("kotha", "কথা"),
        ("2mi", "তুমি"),
        ("kmn", "কেমন"),
        ("akta", "একটা"),
    ],
)
def test_colloquial_words(roman, bangla):
    assert nb(transliterate_word(roman)) == nb(bangla)


def test_sentence():
    assert nb(transliterate("ami tomake valobashi")) == nb("আমি তোমাকে ভালোবাসি")


def test_english_words_and_symbols_are_kept():
    result = transliterate("ajke meeting cancel hoye geche!! dekho https://x.com 😂")
    assert nb(result) == nb("আজকে meeting cancel হয়ে গেছে!! দেখো https://x.com 😂")


def test_bangla_script_and_spacing_untouched():
    assert transliterate("আমি  ভালো আছি") == "আমি  ভালো আছি"
    assert transliterate("") == ""
