import pytest

from khichuri import dhwanilipi, sound, sound_distance, sound_key, sounds_alike
from khichuri.sound import NUMBER, symbols_from_key, word_sound


def test_the_worked_example_from_the_thesis():
    # Ekotan, Figure 4.7: both scripts end in the same symbols.
    assert sound("তুই খারাপ মানুষ") == "t u i | kh a r a p | m a n u sh"
    assert sound("tui kharap manush") == "t u i | kh a r a p | m a n u sh"


@pytest.mark.parametrize(
    ("bangla", "banglish"),
    [
        ("ভালো", "valo"),
        ("ভালো", "bhalo"),
        ("করছি", "korchi"),
        ("কলকাতা", "kolkata"),
        ("জানতাম", "jantam"),
        ("পরিকল্পনা", "porikolpona"),
        ("অসম্ভব", "osombhob"),
        ("বাংলাদেশ", "bangladesh"),
        ("ক্ষমা", "khoma"),
        ("আল্লাহ", "allah"),
        ("কেমন আছো", "kemon acho"),
        ("তুমি", "2mi"),
        ("আছে", "a6e"),
    ],
)
def test_a_word_and_its_banglish_spellings_sound_alike(bangla, banglish):
    assert sounds_alike(bangla, banglish), (sound(bangla), sound(banglish))
    assert sound_distance(bangla, banglish) == 0


def test_the_inherent_vowel_is_kept_or_dropped_by_position():
    assert word_sound("কর") == ("k", "o", "r")  # first kept, final dropped
    assert word_sound("করছি") == ("k", "o", "r", "ch", "i")  # medial before a vowel: dropped
    assert word_sound("নরম") == ("n", "o", "r", "o", "m")  # medial before a final consonant: kept


def test_silent_phala_and_merged_sounds():
    assert word_sound("স্মরণ") == ("s", "o", "r", "o", "n")  # ম-phala is silent after স
    assert word_sound("শ") == word_sound("ষ")  # merged: Banglish writers rarely tell them apart
    assert word_sound("প") != word_sound("ফ")  # kept apart: they almost always do


def test_deliberate_misspelling_is_folded_and_doubles_are_written_once():
    assert word_sound("v@l0") == word_sound("valo")
    assert word_sound("vaaalo") == ("v", "a", "l", "o")
    assert word_sound("vaaaluu") == ("v", "a", "l", "u")
    assert word_sound("sotto") == ("s", "o", "t", "o")


def test_non_words_become_single_symbols():
    words = dhwanilipi("ki khobor? 😂 @rahim https://x.com 2026, ok")
    assert [w.symbols for w in words] == [
        ("k", "i"),
        ("kh", "o", "b", "o", "r"),
        ("?",),
        ("😂",),
        ("<mention>",),
        ("<link>",),
        (NUMBER,),
        ("o", "k"),
    ]
    assert words[1].text == "khobor" and (words[1].start, words[1].end) == (3, 9)


def test_keys_are_compact_and_reversible():
    assert sound_key("খারাপ") == "Karap"
    assert symbols_from_key(sound_key("খারাপ")) == word_sound("খারাপ")
    assert sound_key("bhalo") == sound_key("ভালো") == "valo"


def test_distance_grows_with_difference():
    assert sound_distance("valo", "valo") == 0
    assert 0 < sound_distance("valo", "kalo") < sound_distance("valo", "kharap") <= 1
    assert sound_distance("", "") == 0
