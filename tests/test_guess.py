from scd.guess import MEMORY, guess
from scd.rules import LANGUAGES


def draft(text, source="English", target="Urdu"):
    found = guess([text], source, target)
    return found and found[1]


def test_verb_goes_last_in_urdu():
    result = draft("my friend eats rice")
    assert result.startswith("میرا دوست چاول")
    assert result.endswith("کھاتا ہے۔")


def test_word_order_stays_for_french():
    assert draft("my friend eats rice", target="French") == "Mon ami mange riz."


def test_preposition_follows_its_noun_in_urdu():
    assert draft("teacher in library") == "استاد لائبریری میں۔"


def test_unknown_words_stay_as_they_are():
    assert "zebrafish" in draft("my zebrafish")


def test_no_known_word_gives_no_draft():
    assert draft("qwerty zxcvb") is None


def test_source_is_guessed_when_not_chosen():
    assert guess(["my friend"], "Auto-detect", "Urdu")[0] == "English"


def test_words_translate_back_to_english():
    assert draft("میرا دوست", "Urdu", "English") == "My friend."


def test_question_keeps_a_question_mark():
    assert draft("where teacher?").endswith("؟")


def test_saved_model_answer_is_used_first():
    english = next(iter(MEMORY["English"]["memory"]))
    row = MEMORY["English"]["memory"][english]
    assert draft(row["English"][0], target="German") == row["German"][0]
    assert set(row) == set(LANGUAGES)
