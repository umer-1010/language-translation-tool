import asyncio

import pytest

from scd.browser_backends import BrowserLanguageDetector, BrowserTranslator
from scd.errors import EmptyTextError, ModelError
from scd.presenter import AUTO_LABEL, translate_for_ui_async
from scd.service import TranslationService


def fake_loader(detection=None, translation="ہیلو", load_error=None, run_error=None):
    loads = []

    async def load(task, model_id):
        loads.append(task)
        if load_error:
            raise load_error

        async def run(text, options=None):
            if run_error:
                raise run_error
            if task == "text-classification":
                return detection or [{"label": "en", "score": 0.98}]
            return [{"translation_text": translation}]

        return run

    load.loads = loads
    return load


def browser_service(**kwargs):
    loader = fake_loader(**kwargs)
    service = TranslationService(
        BrowserLanguageDetector(loader), BrowserTranslator(loader)
    )
    return service, loader


def test_async_translation_detects_then_translates():
    service, _ = browser_service()
    result = asyncio.run(service.translate_async("Hello. Bye.", target="ur"))
    assert result.source.code == "en"
    assert result.detected is True
    assert result.translated_text == "ہیلو ہیلو"


def test_models_are_loaded_only_once():
    service, loader = browser_service()

    async def twice():
        await service.translate_async("Hello", target="ur")
        await service.translate_async("Hello", target="ur")

    asyncio.run(twice())
    assert sorted(loader.loads) == ["text-classification", "translation"]


def test_invalid_text_does_not_download_any_model():
    service, loader = browser_service()
    with pytest.raises(EmptyTextError):
        asyncio.run(service.translate_async("  ", target="ur"))
    assert loader.loads == []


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
