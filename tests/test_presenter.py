from scd.errors import ModelError
from scd.presenter import AUTO_LABEL, GENERIC_FAILURE, translate_for_ui
from scd.service import TranslationService

from conftest import FakeDetector, FakeTranslator


def test_successful_translation_with_known_source(service, translator):
    translator.output = "Hallo"
    response = translate_for_ui(service, "Hello", "English", "German")
    assert response.ok is True
    assert response.translation == "Hallo"
    assert response.status == "Translated from English to German."


def test_successful_translation_reports_the_detected_language(service, detector):
    detector.code, detector.confidence = "fr", 0.95
    response = translate_for_ui(service, "Bonjour", AUTO_LABEL, "English")
    assert response.ok is True
    assert "Detected language: French" in response.status
    assert "95%" in response.status


def test_validation_errors_become_warnings(service):
    response = translate_for_ui(service, "   ", AUTO_LABEL, "Urdu")
    assert response.ok is False
    assert response.translation == ""
    assert response.status.startswith("Warning:")
    assert "enter some text" in response.status


def test_unknown_language_label_becomes_a_warning(service):
    response = translate_for_ui(service, "Hello", "English", "Elvish")
    assert response.ok is False
    assert "not supported" in response.status


def test_model_failure_is_reported_without_crashing(detector):
    service = TranslationService(detector, FakeTranslator(error=ModelError("model down")))
    response = translate_for_ui(service, "Hello", "English", "Urdu")
    assert response.ok is False
    assert "model down" in response.status


def test_unexpected_exception_gives_a_generic_message(detector):
    class Exploding:
        def translate(self, text, target, source="auto"):
            raise KeyError("surprise")

    response = translate_for_ui(Exploding(), "Hello", "English", "Urdu")
    assert response.ok is False
    assert response.status == GENERIC_FAILURE
