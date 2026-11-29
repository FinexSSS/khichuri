import unicodedata

import pytest

from khichuri.normalize import normalize_bangla

# Escapes are used where two strings look identical but differ in code points.
YA_PRECOMPOSED = "য়"  # য়
YA_DECOMPOSED = "য়"  # য + ়


def test_precomposed_and_decomposed_nukta_letters_become_equal():
    assert normalize_bangla(f"আমা{YA_PRECOMPOSED}") == normalize_bangla(f"আমা{YA_DECOMPOSED}")
    assert normalize_bangla("ড়") == "ড়"  # ড়
    assert normalize_bangla("ঢ়") == "ঢ়"  # ঢ়


def test_old_khanda_ta_encoding():
    assert normalize_bangla("হঠাত্‍") == "হঠাৎ"


def test_broken_aa_vowel():
    assert normalize_bangla("অামি") == "আমি"


def test_split_o_kar_is_composed():
    assert normalize_bangla("কো") == "কো"  # কো


def test_stray_joiners_removed_but_meaningful_ones_kept():
    assert normalize_bangla("আ‍মি") == "আমি"
    assert normalize_bangla("ক্‌ষ") == "ক্‌ষ"
    assert normalize_bangla("র‍্য") == "র‍্য"  # র‍্য (ra + ya-phala, no reph)


def test_chandrabindu_moved_after_vowel_sign():
    assert normalize_bangla("কঁা") == "কাঁ"  # কাঁ


def test_nukta_moved_before_vowel_sign():
    assert normalize_bangla("পডা়") == "পড়া"  # পড়া


def test_repeated_signs_collapsed():
    assert normalize_bangla("কাা") == "কা"
    assert normalize_bangla("ক্্ষ") == "ক্ষ"


def test_ascii_colon_inside_bangla_word_becomes_visarga():
    assert normalize_bangla("দু:খ") == "দুঃখ"
    assert normalize_bangla("১০:৩০") == "১০:৩০"
    assert normalize_bangla("time: 10:30") == "time: 10:30"


def test_pipe_after_bangla_becomes_danda():
    assert normalize_bangla("আমি ভাত খাই |") == "আমি ভাত খাই।"
    assert normalize_bangla("আমি ভাত খাই| তুমি?") == "আমি ভাত খাই। তুমি?"
    assert normalize_bangla("a | b") == "a | b"


def test_whitespace_and_invisible_characters():
    assert normalize_bangla("  আমি   তুমি​ ﻿") == "আমি তুমি"
    assert normalize_bangla("line one\nline two") == "line one\nline two"


@pytest.mark.parametrize(
    ("digits", "text", "expected"),
    [
        ("ascii", "২০২৬ সাল", "2026 সাল"),
        ("bangla", "2026 সাল", "২০২৬ সাল"),
        ("keep", "২০২৬ and 2026", "২০২৬ and 2026"),
    ],
)
def test_digit_modes(digits, text, expected):
    assert normalize_bangla(text, digits=digits) == expected


def test_invalid_digit_mode():
    with pytest.raises(ValueError):
        normalize_bangla("১", digits="roman")


def test_latin_text_unchanged():
    assert normalize_bangla("Hello, world! ami valo achi :)") == "Hello, world! ami valo achi :)"


@pytest.mark.parametrize(
    "text",
    [
        f"আমা{YA_PRECOMPOSED} কঁা দু:খ |",
        "অা‍মি  ভালো আছি",
        "ami tomake valobashi, তুমি কেমন আছো?",
    ],
)
def test_idempotent_and_nfc_stable(text):
    once = normalize_bangla(text)
    assert normalize_bangla(once) == once
    assert unicodedata.normalize("NFC", once) == once
