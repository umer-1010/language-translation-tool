import pytest

from scd.errors import SameLanguageError, UnsupportedLanguageError
from scd.languages import (
    SUPPORTED_LANGUAGES,
    ensure_different,
    get_language,
    is_supported,
    language_from_name,
    language_names,
)


def test_get_language_returns_the_matching_entry():
    lang = get_language("ur")
    assert lang.name == "Urdu"
    assert lang.nllb_code == "urd_Arab"


def test_get_language_ignores_case_and_spaces():
    assert get_language("  EN ").code == "en"


@pytest.mark.parametrize("code", ["xx", "", "english", None, 5])
def test_unknown_codes_are_rejected(code):
    with pytest.raises(UnsupportedLanguageError):
        get_language(code)


def test_is_supported_never_raises():
    assert is_supported("de") is True
    assert is_supported("klingon") is False
    assert is_supported(None) is False


def test_language_from_name_matches_display_names():
    assert language_from_name("Urdu").code == "ur"
    assert language_from_name("chinese (simplified)").code == "zh"
    with pytest.raises(UnsupportedLanguageError):
        language_from_name("Elvish")


def test_ensure_different_rejects_identical_languages():
    english = get_language("en")
    with pytest.raises(SameLanguageError):
        ensure_different(english, english)
    ensure_different(english, get_language("fr"))


def test_registry_invariants_hold():
    languages = list(SUPPORTED_LANGUAGES.values())
    assert len({lang.code for lang in languages}) == len(languages)
    assert len({lang.name for lang in languages}) == len(languages)
    assert len({lang.nllb_code for lang in languages}) == len(languages)
    assert language_names() == [lang.name for lang in languages]
