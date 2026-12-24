import asyncio

import pytest

from scd import models
from scd.rules import LANGUAGES, TranslationError
from scd.service import AUTO, translate_text


@pytest.fixture
def fake(monkeypatch):
    """Replace the real models so tests need no browser and no internet."""
    state = {
        "predictions": [{"label": "eng_Latn", "score": 0.98}],
        "translation": "ہیلو",
        "error": None,
        "loads": [],
        "inputs": [],
    }

    async def load_model(task, model_id):
        state["loads"].append(model_id)

        async def run(text, options):
            if state["error"]:
                raise state["error"]
            if task == "text-classification":
                return state["predictions"]
            state["inputs"].append(text)
            return [{"translation_text": state["translation"]}]

        return run

    monkeypatch.setattr(models, "load_model", load_model)
    monkeypatch.setattr(models, "_loaded", {})
    return state


def translate(text, source=AUTO, target="Urdu"):
    return asyncio.run(translate_text(text, source, target))


def test_detects_language_and_translates_each_sentence(fake):
    translation, message = translate("Hello. Bye.")
    assert translation == "ہیلو ہیلو"
    assert "Detected language: English (98%)" in message
    assert fake["inputs"] == [">>urd<< Hello.", ">>urd<< Bye."]


def test_chosen_language_skips_the_detector(fake):
    translate("Hello", source="English")
    assert models.DETECTOR not in fake["loads"]


def test_each_model_is_loaded_only_once(fake):
    translate("Hello. Bye.")
    translate("Hello")
    assert len(fake["loads"]) == len(set(fake["loads"])) == 2


@pytest.mark.parametrize(
    "text, source, target",
    [
        ("", AUTO, "Urdu"),
        ("Hello", "English", "English"),
        ("Hello", "Elvish", "Urdu"),
        ("Hello", "English", "Japanese"),
    ],
)
def test_bad_request_downloads_no_model(fake, text, source, target):
    with pytest.raises(TranslationError):
        translate(text, source, target)
    assert fake["loads"] == []


@pytest.mark.parametrize(
    "predictions",
    [
        [{"label": "eng_Latn", "score": 0.2}],
        [{"label": "pol_Latn", "score": 0.99}],
    ],
)
def test_unclear_or_unsupported_language(fake, predictions):
    fake["predictions"] = predictions
    with pytest.raises(TranslationError):
        translate("Hello")


def test_arabic_dialect_scores_are_added(fake):
    fake["predictions"] = [
        {"label": "apc_Arab", "score": 0.48},
        {"label": "ajp_Arab", "score": 0.42},
    ]
    assert asyncio.run(models.detect_language("x")) == ("Arabic", pytest.approx(0.9))


@pytest.mark.parametrize(
    "problem", [{"error": RuntimeError("out of memory")}, {"translation": "  "}]
)
def test_model_failure_is_reported(fake, problem):
    fake.update(problem)
    with pytest.raises(TranslationError):
        translate("Hello", source="English")


def test_other_pairs_go_through_english():
    steps = models.model_steps("German", "French")
    assert [model for model, _ in steps] == [
        "Xenova/opus-mt-de-en",
        "Xenova/opus-mt-en-fr",
    ]


def test_every_pair_has_a_route_except_into_japanese():
    for source in LANGUAGES:
        for target in LANGUAGES:
            if source != target and target != "Japanese":
                assert 1 <= len(models.model_steps(source, target)) <= 2
