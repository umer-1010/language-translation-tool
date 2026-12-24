import pytest

from scd.rules import (
    MAX_CHARS,
    TranslationError,
    check_language,
    clean_text,
    split_sentences,
)


def test_extra_spaces_are_removed():
    assert clean_text("  hello \n  world ") == "hello world"


def test_text_at_the_limit_is_accepted():
    assert len(clean_text("a" * MAX_CHARS)) == MAX_CHARS


@pytest.mark.parametrize(
    "bad", ["", "   ", "12345", "!!!", None, 42, "a" * (MAX_CHARS + 1)]
)
def test_bad_text_is_rejected(bad):
    with pytest.raises(TranslationError):
        clean_text(bad)


def test_unknown_language_is_rejected():
    with pytest.raises(TranslationError):
        check_language("Elvish")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hi there. Bye!", ["Hi there.", "Bye!"]),
        ("It costs 3.5 dollars.", ["It costs 3.5 dollars."]),
        ("آپ کیسے ہیں؟ میں ٹھیک ہوں۔", ["آپ کیسے ہیں؟", "میں ٹھیک ہوں۔"]),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected
