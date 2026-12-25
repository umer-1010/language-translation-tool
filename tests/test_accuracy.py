import pytest

from scd.accuracy import (
    find_phrase,
    for_detection,
    hide_names,
    restore_names,
    tidy,
)
from scd.rules import looks_english


def test_verified_sentence_ignores_case_and_punctuation():
    assert find_phrase("Good Morning!") == "صبح بخیر۔"
    assert find_phrase("It is not a good morning.") is None


@pytest.mark.parametrize("sentence, expected", [
    ("when i came", "When I came."),
    ("where is it", "Where is it?"),
    ("Done!", "Done!"),
])
def test_sentence_is_tidied(sentence, expected):
    assert tidy(sentence) == expected


def test_names_are_replaced_before_detection():
    assert for_detection("i met umer iqbal yesterday") == "I met he yesterday."


def test_full_names_become_one_placeholder():
    hidden, urdu = hide_names("abdullah malik met abdul hadi")
    assert hidden == "X1 met X2"
    assert urdu == ["عبداللہ ملک", "عبدالہادی"]


def test_names_inside_other_words_are_not_touched():
    assert hide_names("The khanate") == ("The khanate", [])


def test_names_are_put_back():
    assert restore_names("X1 اور X2", ["الف", "ب"]) == "الف اور ب"
    assert restore_names("ایکس 1 ہے", ["الف"]) == "الف ہے"
    assert restore_names("X1 X1 X2", ["الف", "ب"]) == "الف ب"


@pytest.mark.parametrize("output", ["کچھ نہیں", "X1 اور X1"])
def test_lost_or_repeated_name_is_detected(output):
    assert restore_names(output, ["الف"]) is None


@pytest.mark.parametrize("text, expected", [
    ("my name is abdullah", True),
    ("hello", True),
    ("Dzień dobry", False),
    ("", False),
])
def test_short_english_is_recognised(text, expected):
    assert looks_english(text) is expected
