import pytest

from scd.errors import EmptyTextError, InvalidInputError, TextTooLongError
from scd.validation import MAX_CHARS, clean_text, split_sentences


def test_valid_text_is_returned_unchanged():
    assert clean_text("Good morning") == "Good morning"


def test_surrounding_whitespace_is_removed():
    assert clean_text("   hello world \n") == "hello world"


def test_inner_whitespace_is_collapsed():
    assert clean_text("hello \t\n  world") == "hello world"


def test_control_characters_are_removed():
    assert clean_text("he\x00llo\x07 wor\u200bld") == "hello world"


def test_unicode_text_is_kept_and_normalised():
    assert clean_text("آپ کا نام کیا ہے؟") == "آپ کا نام کیا ہے؟"
    assert clean_text("e\u0301") == "\u00e9"


@pytest.mark.parametrize("text", ["", "   ", "\n\t \n", "\x00\u200b"])
def test_empty_or_blank_text_is_rejected(text):
    with pytest.raises(EmptyTextError):
        clean_text(text)


@pytest.mark.parametrize("value", [None, 42, 3.5, ["hello"], b"hello"])
def test_non_string_input_is_rejected(value):
    with pytest.raises(InvalidInputError):
        clean_text(value)


@pytest.mark.parametrize("text", ["12345 67890", "!!! ???", "3.14 + 2 = 5.14"])
def test_text_without_letters_is_rejected(text):
    with pytest.raises(InvalidInputError):
        clean_text(text)


def test_text_at_the_limit_is_accepted():
    assert len(clean_text("a" * MAX_CHARS)) == MAX_CHARS


def test_text_over_the_limit_is_rejected():
    with pytest.raises(TextTooLongError) as info:
        clean_text("a" * (MAX_CHARS + 1))
    assert str(MAX_CHARS) in info.value.message


def test_limit_is_measured_after_cleaning():
    padded = " " * 500 + "a" * MAX_CHARS + " " * 500
    assert len(clean_text(padded)) == MAX_CHARS


@pytest.mark.parametrize("bad_limit", [0, -5, "10", None])
def test_bad_limit_is_a_programming_error(bad_limit):
    with pytest.raises(ValueError):
        clean_text("hello", max_chars=bad_limit)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello", ["Hello"]),
        ("Hi there. Bye!", ["Hi there.", "Bye!"]),
        ("It costs 3.5 dollars.", ["It costs 3.5 dollars."]),
        ("今日は晴れです。明日は雨です。", ["今日は晴れです。", "明日は雨です。"]),
        ("آپ کیسے ہیں؟ میں ٹھیک ہوں۔", ["آپ کیسے ہیں؟", "میں ٹھیک ہوں۔"]),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected
