import pytest

from scd.errors import (
    EmptyTextError,
    LanguageDetectionError,
    ModelError,
    SameLanguageError,
    TextTooLongError,
    UnsupportedLanguageError,
)
from scd.service import MIN_DETECTION_CONFIDENCE, TranslationService
from scd.validation import MAX_CHARS

from conftest import FakeDetector, FakeTranslator


def test_translate_with_explicit_source(service, detector, translator):
    translator.output = "صبح بخیر"
    result = service.translate("Good morning", target="ur", source="en")
    assert result.translated_text == "صبح بخیر"
    assert result.source.code == "en"
    assert result.target.code == "ur"
    assert result.detected is False
    assert result.confidence is None
    assert translator.calls == [("Good morning", "en", "ur")]
    assert detector.calls == []


def test_translate_with_auto_detection(service, detector, translator):
    detector.code, detector.confidence = "fr", 0.97
    result = service.translate("Bonjour tout le monde", target="en")
    assert result.detected is True
    assert result.source.code == "fr"
    assert result.confidence == pytest.approx(0.97)
    assert translator.calls == [("Bonjour tout le monde", "fr", "en")]


def test_text_is_cleaned_before_it_reaches_the_models(service, detector, translator):
    service.translate("  hello \n  world ", target="de")
    assert detector.calls == ["hello world"]
    assert translator.calls[0][0] == "hello world"


def test_empty_text_is_rejected_before_any_model_call(service, detector, translator):
    with pytest.raises(EmptyTextError):
        service.translate("   ", target="ur")
    assert detector.calls == [] and translator.calls == []


def test_too_long_text_is_rejected_before_any_model_call(service, detector, translator):
    with pytest.raises(TextTooLongError):
        service.translate("a" * (MAX_CHARS + 1), target="ur")
    assert detector.calls == [] and translator.calls == []


def test_unsupported_target_language_is_rejected(service, translator):
    with pytest.raises(UnsupportedLanguageError):
        service.translate("hello", target="xx", source="en")
    assert translator.calls == []


def test_unsupported_source_language_is_rejected(service, translator):
    with pytest.raises(UnsupportedLanguageError):
        service.translate("hello", target="ur", source="klingon")
    assert translator.calls == []


def test_same_source_and_target_is_rejected(service, translator):
    with pytest.raises(SameLanguageError):
        service.translate("hello", target="en", source="en")
    assert translator.calls == []


def test_detected_language_equal_to_target_is_rejected(service, detector, translator):
    detector.code = "en"
    with pytest.raises(SameLanguageError):
        service.translate("hello", target="en")
    assert translator.calls == []


def test_low_confidence_detection_is_rejected(service, detector, translator):
    detector.confidence = MIN_DETECTION_CONFIDENCE - 0.01
    with pytest.raises(LanguageDetectionError):
        service.translate("asdf qwer", target="ur")
    assert translator.calls == []


def test_detected_language_outside_the_registry_is_rejected(service, detector):
    detector.code = "pl"
    with pytest.raises(UnsupportedLanguageError) as info:
        service.translate("Dzień dobry", target="en")
    assert "pl" in info.value.message


def test_detector_failure_becomes_model_error(translator):
    service = TranslationService(FakeDetector(error=RuntimeError("boom")), translator)
    with pytest.raises(ModelError):
        service.translate("hello", target="ur")
    assert translator.calls == []


def test_translator_failure_becomes_model_error(detector):
    service = TranslationService(detector, FakeTranslator(error=RuntimeError("boom")))
    with pytest.raises(ModelError):
        service.translate("hello", target="ur", source="en")


def test_translator_model_error_is_passed_through(detector):
    original = ModelError("model not loaded")
    service = TranslationService(detector, FakeTranslator(error=original))
    with pytest.raises(ModelError) as info:
        service.translate("hello", target="ur", source="en")
    assert info.value is original


@pytest.mark.parametrize("output", ["", "   ", None, 42])
def test_empty_or_invalid_model_output_is_rejected(detector, output):
    service = TranslationService(detector, FakeTranslator(output=output))
    with pytest.raises(ModelError):
        service.translate("hello", target="ur", source="en")


def test_model_output_is_stripped(detector):
    service = TranslationService(detector, FakeTranslator(output="  hallo  "))
    assert service.translate("hello", target="de", source="en").translated_text == "hallo"


def test_detect_language_returns_language_and_confidence(service, detector):
    detector.code, detector.confidence = "ur", 0.93
    detection = service.detect_language("آپ کا نام کیا ہے؟")
    assert detection.language.name == "Urdu"
    assert detection.confidence == pytest.approx(0.93)


def test_detect_language_validates_its_input(service):
    with pytest.raises(EmptyTextError):
        service.detect_language("")


def test_service_requires_both_collaborators(detector, translator):
    with pytest.raises(ValueError):
        TranslationService(None, translator)
    with pytest.raises(ValueError):
        TranslationService(detector, None)


def test_each_sentence_is_translated_separately(service, translator):
    translator.output = "X."
    result = service.translate(
        "Hello there. How are you? I am fine.", target="ur", source="en"
    )
    assert [call[0] for call in translator.calls] == [
        "Hello there.",
        "How are you?",
        "I am fine.",
    ]
    assert result.translated_text == "X. X. X."
