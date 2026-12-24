import asyncio

import pytest

from scd.browser_backends import (
    BrowserLanguageDetector,
    BrowserTranslator,
    combine_predictions,
    route,
)
from scd.errors import EmptyTextError, ModelError, UnsupportedLanguageError
from scd.languages import SUPPORTED_LANGUAGES, get_language
from scd.presenter import AUTO_LABEL, translate_for_ui_async
from scd.service import TranslationService


def fake_loader(detection=None, translation="ہیلو", load_error=None, run_error=None):
    loads, inputs = [], []

    async def load(task, model_id):
        loads.append(model_id)
        if load_error:
            raise load_error

        async def run(text, options=None):
            if run_error:
                raise run_error
            if task == "text-classification":
                return detection or [{"label": "eng_Latn", "score": 0.98}]
            inputs.append(text)
            return [{"translation_text": translation}]

        return run

    load.loads, load.inputs = loads, inputs
    return load


def browser_service(**kwargs):
    loader = fake_loader(**kwargs)
    service = TranslationService(
        BrowserLanguageDetector(loader), BrowserTranslator(loader)
    )
    return service, loader


def test_async_translation_detects_then_translates():
    service, loader = browser_service()
    result = asyncio.run(service.translate_async("Hello. Bye.", target="ur"))
    assert result.source.code == "en"
    assert result.detected is True
    assert result.translated_text == "ہیلو ہیلو"
    assert loader.inputs == [">>urd<< Hello.", ">>urd<< Bye."]


def test_models_are_loaded_only_once():
    service, loader = browser_service()

    async def twice():
        await service.translate_async("Hello", target="ur")
        await service.translate_async("Hello", target="ur")

    asyncio.run(twice())
    assert len(loader.loads) == len(set(loader.loads)) == 2


def test_invalid_text_does_not_download_any_model():
    service, loader = browser_service()
    with pytest.raises(EmptyTextError):
        asyncio.run(service.translate_async("  ", target="ur"))
    assert loader.loads == []


def test_route_uses_one_model_when_english_is_involved():
    english, german = get_language("en"), get_language("de")
    assert route(english, german) == [("Xenova/opus-mt-en-de", "")]
    assert route(german, english) == [("Xenova/opus-mt-de-en", "")]


def test_route_pivots_through_english():
    steps = route(get_language("de"), get_language("fr"))
    assert [model for model, _ in steps] == [
        "Xenova/opus-mt-de-en",
        "Xenova/opus-mt-en-fr",
    ]


def test_every_pair_is_routed_or_clearly_refused():
    for source in SUPPORTED_LANGUAGES.values():
        for target in SUPPORTED_LANGUAGES.values():
            if source == target:
                continue
            if target.code == "ja":
                with pytest.raises(UnsupportedLanguageError):
                    route(source, target)
            else:
                assert 1 <= len(route(source, target)) <= 2


def test_unavailable_target_downloads_no_translation_model():
    service, loader = browser_service()
    with pytest.raises(UnsupportedLanguageError):
        asyncio.run(service.translate_async("Hello", target="ja", source="en"))
    assert loader.loads == []


def test_regional_variants_are_added_together():
    raw = [
        {"label": "apc_Arab", "score": 0.48},
        {"label": "ajp_Arab", "score": 0.42},
        {"label": "heb_Hebr", "score": 0.05},
    ]
    code, confidence = combine_predictions(raw)
    assert code == "ar"
    assert confidence == pytest.approx(0.90)


def test_unsupported_detector_label_is_kept():
    assert combine_predictions([{"label": "pol_Latn", "score": 0.97}])[0] == "pol_Latn"


@pytest.mark.parametrize("raw", [None, [], [{"label": "eng_Latn"}], 5])
def test_bad_detector_output_is_a_model_error(raw):
    with pytest.raises(ModelError):
        combine_predictions(raw)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"load_error": OSError("offline")},
        {"run_error": RuntimeError("out of memory")},
        {"translation": "  "},
    ],
)
def test_browser_model_problems_become_model_errors(kwargs):
    service, _ = browser_service(**kwargs)
    with pytest.raises(ModelError):
        asyncio.run(service.translate_async("Hello", target="ur", source="en"))


def test_async_presenter_reports_success_and_warnings():
    service, _ = browser_service()
    good = asyncio.run(translate_for_ui_async(service, "Hello", AUTO_LABEL, "Urdu"))
    bad = asyncio.run(translate_for_ui_async(service, "", AUTO_LABEL, "Urdu"))
    assert good.ok and "Detected language: English" in good.status
    assert not bad.ok and bad.status.startswith("Warning:")
