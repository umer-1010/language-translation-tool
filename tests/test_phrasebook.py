import pytest

from scd.phrasebook import ROWS, TEMPLATES, lookup
from scd.rules import LANGUAGES

WORDS = [(section, row) for section, row in ROWS if not section.startswith("say ")]


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_word_and_phrase_is_understood(language):
    for _, row in WORDS:
        for spelling in filter(None, row[language]):
            assert lookup(spelling, language, "English"), spelling


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_sentence_pattern_works_in_both_directions(language):
    for section, template in TEMPLATES:
        for row in (row for name, row in WORDS if name == section):
            word = row["English"][0]
            english = template["English"][0].replace("{}", word)
            said = template[language][0].replace("{}", row[language][0])
            expected = english[0].upper() + english[1:]
            assert lookup(said, language, "English") == expected
            assert lookup(english, "English", language)


@pytest.mark.parametrize("sentence, source, expected", [
    ("WHAT IS YOUR NAME", "English", "آپ کا نام کیا ہے؟"),
    ("whats your name", "English", "آپ کا نام کیا ہے؟"),
    ("  Hello,   how are you ?", "English", "ہیلو۔ آپ کیسے ہیں؟"),
    ("My name is Mohammed Harris.", "English", "میرا نام محمد حارث ہے۔"),
    ("como estas", "Spanish", "آپ کیسے ہیں؟"),
    ("nasilsin", "Turkish", "آپ کیسے ہیں؟"),
])
def test_small_differences_in_typing_are_accepted(sentence, source, expected):
    assert lookup(sentence, source, "Urdu") == expected


@pytest.mark.parametrize("sentence", [
    "my name is difficult to say",
    "where is the best place to study",
    "i like the way you teach",
    "this is a long story",
])
def test_harder_sentences_are_left_for_the_model(sentence):
    assert lookup(sentence, "English", "Urdu") is None


@pytest.mark.parametrize("sentence, urdu", [
    ("I eat rice.", "میں چاول کھاتا ہوں۔"),
    ("Please open the window", "براہ مہربانی کھڑکی کھولیں۔"),
    ("i live in lahore", "میں لاہور میں رہتا ہوں۔"),
])
def test_checked_urdu_sentences_work_both_ways(sentence, urdu):
    assert lookup(sentence, "English", "Urdu") == urdu
    assert lookup(urdu, "Urdu", "English")


def test_a_sentence_without_other_languages_still_uses_the_patterns():
    assert lookup("I live in Lahore.", "English", "French")
