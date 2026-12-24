import pytest

from scd.backends import HFLanguageDetector, HFTranslator, first_prediction
from scd.errors import ModelError
from scd.languages import get_language


def test_first_prediction_reads_a_flat_dict():
    assert first_prediction({"label": "EN", "score": 0.9}) == ("en", 0.9)


def test_first_prediction_reads_nested_lists():
    assert first_prediction([[{"label": "ur", "score": 0.8}]]) == ("ur", 0.8)
    assert first_prediction([{"label": "de", "score": 1}]) == ("de", 1.0)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        {},
        [{"label": "en"}],
        [{"score": 0.5}],
        [{"label": "en", "score": "high"}],
        [{"label": "en", "score": 1.7}],
        "en",
    ],
)
def test_first_prediction_rejects_unexpected_shapes(raw):
    with pytest.raises(ModelError):
        first_prediction(raw)


def test_adapters_do_not_load_models_on_construction():
    detector = HFLanguageDetector()
    translator = HFTranslator()
    assert detector._pipeline is None
    assert translator._model is None


def test_detector_rejects_empty_text_before_loading():
    detector = HFLanguageDetector()
    with pytest.raises(ValueError):
        detector.detect("")
    assert detector._pipeline is None


def test_translator_rejects_empty_text_before_loading():
    translator = HFTranslator()
    with pytest.raises(ValueError):
        translator.translate("", get_language("en"), get_language("ur"))
    assert translator._model is None


def test_detector_load_failure_becomes_model_error():
    detector = HFLanguageDetector(model_id="no-such-owner/no-such-model-xyz")
    detector._pipeline = None
    with pytest.raises(ModelError):
        detector.detect("hello")


def test_translator_load_failure_becomes_model_error():
    translator = HFTranslator(model_id="no-such-owner/no-such-model-xyz")
    with pytest.raises(ModelError):
        translator.translate("hello", get_language("en"), get_language("ur"))


def test_inference_failure_becomes_model_error():
    class BrokenPipeline:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("out of memory")

    detector = HFLanguageDetector()
    detector._pipeline = BrokenPipeline()
    with pytest.raises(ModelError):
        detector.detect("hello")
