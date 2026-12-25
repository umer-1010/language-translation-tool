import asyncio
import sys
from types import SimpleNamespace

import pytest

from scd import models
from scd.rules import LANGUAGES, TranslationError
from scd.service import AUTO, quick_draft, translate_text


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
    monkeypatch.setattr(models, "_loading", {})
    return state


def translate(text, source=AUTO, target="Urdu"):
    return asyncio.run(translate_text(text, source, target))


def test_detects_language_and_translates_each_sentence(fake):
    translation, message = translate("Rain fell. Roads closed.")
    assert translation == "ہیلو ہیلو"
    assert "Detected language: English (98%)" in message
    assert fake["inputs"] == [">>urd<< Rain fell.", ">>urd<< Roads closed."]


def test_chosen_language_skips_the_detector(fake):
    translate("Rain fell.", source="English")
    assert models.DETECTOR not in fake["loads"]


def test_each_model_is_loaded_only_once(fake):
    translate("Rain fell. Roads closed.")
    translate("Rain fell.")
    assert len(fake["loads"]) == len(set(fake["loads"])) == 2


@pytest.mark.parametrize(
    "text, source, target",
    [
        ("", AUTO, "Urdu"),
        ("Hello", "English", "English"),
        ("Hello", "Elvish", "Urdu"),
        ("Rain fell.", "English", "Japanese"),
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
        translate("Bonjou zanmi")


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
        translate("Rain fell.", source="English")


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


def test_phrasebook_answers_without_any_model(fake):
    translation, message = translate("good morning", source="English")
    assert translation == "صبح بخیر۔"
    assert "phrasebook" in message
    assert fake["loads"] == []


def test_basic_sentences_auto_detect_without_the_detector(fake):
    translation, message = translate("¿Cómo estás?", target="English")
    assert translation == "How are you?"
    assert "Spanish to English" in message
    assert fake["loads"] == []


def test_phrasebook_offers_japanese_without_a_model(fake):
    translation, _ = translate("Thank you. Goodbye.", "English", "Japanese")
    assert translation == "ありがとうございます。さようなら。"
    assert fake["loads"] == []


def test_basic_text_already_in_the_target_language(fake):
    with pytest.raises(TranslationError, match="already in English"):
        translate("How are you?", target="English")
    assert fake["loads"] == []


def test_only_unknown_sentences_reach_the_model(fake):
    translation, _ = translate("Hello. Rain fell.", source="English")
    assert translation == "ہیلو۔ ہیلو"
    assert fake["inputs"] == [">>urd<< Rain fell."]


def test_name_is_protected_and_restored(fake):
    fake["translation"] = "کل X1 آیا"
    translation, _ = translate("abdullah came yesterday", source="English")
    assert translation == "کل عبداللہ آیا"
    assert fake["inputs"] == [">>urd<< X1 came yesterday."]


def test_plain_output_is_used_when_the_name_is_lost(fake):
    translation, _ = translate("abdullah came yesterday", source="English")
    assert translation == "ہیلو"
    assert fake["inputs"][-1] == ">>urd<< Abdullah came yesterday."


def test_checks_can_be_turned_off(fake):
    asyncio.run(translate_text("good morning", "English", "Urdu", False))
    assert fake["inputs"] == [">>urd<< good morning"]


def test_unclear_short_english_is_accepted(fake):
    fake["predictions"] = [{"label": "afr_Latn", "score": 0.18}]
    _, message = translate("my cousin is here")
    assert "Detected language: English (common English words)" in message


def test_requests_during_a_download_share_it(fake):
    async def two_requests():
        await asyncio.gather(
            translate_text("Rain fell.", "English", "Urdu"),
            translate_text("Roads closed.", "English", "Urdu"),
        )

    asyncio.run(two_requests())
    assert len(fake["loads"]) == 1


def test_failed_download_is_tried_again(monkeypatch):
    attempts = []

    async def load_model(task, model_id):
        attempts.append(model_id)
        raise OSError("connection lost")

    monkeypatch.setattr(models, "load_model", load_model)
    monkeypatch.setattr(models, "_loading", {})
    for _ in range(2):
        with pytest.raises(TranslationError):
            translate("Rain fell.", source="English")
    assert len(attempts) == 2


def test_download_progress_is_reported(monkeypatch):
    monkeypatch.setattr(models, "_downloads", {})
    assert models.download_fraction() is None
    models.note_progress(SimpleNamespace(status="initiate"))
    models.note_progress(SimpleNamespace(
        status="progress", name="m", file="a.onnx", loaded=25, total=100))
    assert models.download_fraction() == 0.25


def test_draft_is_offered_while_the_model_is_not_loaded(fake):
    translation, message = quick_draft("my friend eats rice", "English", "Urdu")
    assert translation.startswith("میرا دوست")
    assert "may be inaccurate" in message


def test_no_draft_once_the_model_is_loaded(fake):
    async def run():
        await translate_text("my friend eats rice", "English", "Urdu")
        return quick_draft("my friend eats rice", "English", "Urdu")

    assert asyncio.run(run()) is None


@pytest.mark.parametrize(
    "text, source",
    [
        ("my friend eats rice " * 3, "English"),  # over 50 characters
        ("how are you", "English"),  # the phrasebook answers this
        ("میرا دوست", "Urdu"),  # already in the target language
    ],
)
def test_no_draft_when_it_is_not_needed(fake, text, source):
    assert quick_draft(text, source, "Urdu") is None


@pytest.mark.parametrize("length, offered", [(49, True), (50, True), (51, False)])
def test_draft_limit_boundary(fake, length, offered):
    text = "my friend " + "z" * (length - len("my friend "))
    assert (quick_draft(text, "English", "Urdu") is not None) == offered


@pytest.mark.parametrize(
    "text, source, target",
    [
        ("my friend", "Polish", "Urdu"),
        ("my friend", "English", "Polish"),
        ("123", "English", "Urdu"),
        (None, "English", "Urdu"),
    ],
)
def test_draft_rejects_bad_input(fake, text, source, target):
    with pytest.raises(TranslationError):
        quick_draft(text, source, target)


def test_a_failed_load_is_not_ready_and_can_be_retried(monkeypatch):
    async def broken(task, model_id):
        raise OSError("offline")

    async def run():
        with pytest.raises(OSError):
            await models.get_model("translation", "m")
        return models.is_ready(["m"]), dict(models._loading)

    monkeypatch.setattr(models, "load_model", broken)
    monkeypatch.setattr(models, "_loading", {})
    assert asyncio.run(run()) == (False, {})


def test_loading_clears_only_its_own_progress(monkeypatch):
    async def pipeline(task, model_id, options):
        return f"{task} {model_id} {options['dtype']}"

    async def import_transformers_js(version):
        return SimpleNamespace(pipeline=pipeline)

    ffi = SimpleNamespace(create_proxy=lambda function: function)
    library = SimpleNamespace(import_transformers_js=import_transformers_js)
    monkeypatch.setitem(sys.modules, "pyodide", SimpleNamespace(ffi=ffi))
    monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi)
    monkeypatch.setitem(sys.modules, "transformers_js_py", library)
    downloads = {("m", "a.onnx"): (1, 2), ("other", "b.onnx"): (1, 4)}
    monkeypatch.setattr(models, "_downloads", downloads)

    assert asyncio.run(models.load_model("translation", "m")) == "translation m q8"
    assert list(downloads) == [("other", "b.onnx")]


def test_short_known_english_does_not_need_the_detector(fake):
    fake["predictions"] = [{"label": "afr_Latn", "score": 0.77}]
    _, message = translate("my brother drinks milk")
    assert "Detected language: English (all words known)" in message
    assert models.DETECTOR not in fake["loads"]


@pytest.mark.parametrize(
    "label, score", [("nld_Latn", 0.2), ("afr_Latn", 0.9)]
)
def test_mostly_known_words_settle_a_bad_detection(fake, label, score):
    fake["predictions"] = [{"label": label, "score": score}]
    _, message = translate("my brother drinks kombucha")
    assert "Detected language: English (known words)" in message


def test_no_draft_after_loading_when_no_detector_was_needed(fake):
    async def run():
        await translate_text("my brother drinks milk", AUTO, "Urdu")
        return quick_draft("my brother drinks milk", AUTO, "Urdu")

    assert asyncio.run(run()) is None
