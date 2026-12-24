"""Adapters that wrap the pre-built Hugging Face models.

The rest of the application talks to two small interfaces (``LanguageDetector``
and ``Translator``). Only this module imports ``transformers`` and ``torch``,
and it does so lazily, so the rest of the code base and its unit tests run
without any model installed.

Models used:
    * Classification  : ``papluca/xlm-roberta-base-language-detection``
    * Translation     : ``facebook/nllb-200-distilled-600M``
"""

import logging
import threading
from typing import Any, Protocol, Tuple

from scd.errors import ModelError
from scd.languages import Language

LOGGER = logging.getLogger(__name__)

DETECTOR_MODEL_ID = "papluca/xlm-roberta-base-language-detection"
TRANSLATOR_MODEL_ID = "facebook/nllb-200-distilled-600M"

MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 512


class LanguageDetector(Protocol):
    def detect(self, text: str) -> Tuple[str, float]:
        """Return ``(language_code, confidence)`` for non-empty ``text``."""


class Translator(Protocol):
    def translate(self, text: str, source: Language, target: Language) -> str:
        """Return ``text`` translated from ``source`` to ``target``."""


def first_prediction(raw: Any) -> Tuple[str, float]:
    """Extract ``(label, score)`` from the output of a classification pipeline.

    Precondition: ``raw`` is what ``pipeline("text-classification")`` returned
    for one input: a dict, or a (possibly nested) list whose first item is a dict
    with the keys ``label`` and ``score``.
    Postcondition: returns the label as a lower-case string and the score as a
    float between 0 and 1.
    Raises: ``ModelError`` when the structure is not recognised.
    """
    item = raw
    for _ in range(3):
        if isinstance(item, (list, tuple)) and item:
            item = item[0]
        else:
            break
    if not isinstance(item, dict) or "label" not in item or "score" not in item:
        raise ModelError("The language-detection model returned an unexpected result.")
    try:
        score = float(item["score"])
    except (TypeError, ValueError) as exc:
        raise ModelError("The language-detection model returned a bad score.") from exc
    if not 0.0 <= score <= 1.0:
        raise ModelError("The language-detection model returned a score outside 0..1.")
    return str(item["label"]).strip().lower(), score


class HFLanguageDetector:
    """Text-classification model that predicts the language of a text.

    Invariant: the model is loaded at most once, on first use or ``warm_up``.
    """

    def __init__(self, model_id: str = DETECTOR_MODEL_ID) -> None:
        self._model_id = model_id
        self._pipeline = None
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._pipeline is None:
                try:
                    from transformers import pipeline

                    LOGGER.info("Loading language detector %s", self._model_id)
                    self._pipeline = pipeline(
                        "text-classification", model=self._model_id, top_k=1
                    )
                except Exception as exc:
                    LOGGER.exception("Could not load the language detector")
                    raise ModelError(
                        "The language-detection model could not be loaded. "
                        "Please try again in a moment."
                    ) from exc
            return self._pipeline

    def detect(self, text: str) -> Tuple[str, float]:
        """Predict the language of ``text``.

        Precondition: ``text`` is a non-empty, already validated string.
        Postcondition: returns a lower-case language code and a confidence in 0..1.
        Raises: ``ModelError`` when loading or inference fails.
        """
        if not text:
            raise ValueError("text must not be empty")
        classifier = self._ensure_loaded()
        try:
            raw = classifier(text, truncation=True, max_length=MAX_INPUT_TOKENS)
        except Exception as exc:
            LOGGER.exception("Language detection failed")
            raise ModelError("Language detection failed. Please try again.") from exc
        return first_prediction(raw)


class HFTranslator:
    """Multilingual sequence-to-sequence model that translates between languages.

    Invariant: tokenizer and model are loaded together, at most once.
    """

    def __init__(self, model_id: str = TRANSLATOR_MODEL_ID) -> None:
        self._model_id = model_id
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def warm_up(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> Tuple[Any, Any]:
        with self._lock:
            if self._model is None:
                try:
                    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                    LOGGER.info("Loading translator %s", self._model_id)
                    tokenizer = AutoTokenizer.from_pretrained(self._model_id)
                    model = AutoModelForSeq2SeqLM.from_pretrained(self._model_id)
                    model.eval()
                    # max_new_tokens is the only length limit used in translate().
                    model.generation_config.max_length = None
                    self._tokenizer, self._model = tokenizer, model
                except Exception as exc:
                    LOGGER.exception("Could not load the translation model")
                    raise ModelError(
                        "The translation model could not be loaded. "
                        "Please try again in a moment."
                    ) from exc
            return self._tokenizer, self._model

    def translate(self, text: str, source: Language, target: Language) -> str:
        """Translate ``text`` from ``source`` to ``target``.

        Precondition: ``text`` is non-empty and validated; ``source`` and
        ``target`` are different registered languages.
        Postcondition: returns a non-empty string.
        Raises: ``ModelError`` when loading or generation fails, or when the
        model produces no text.
        """
        if not text:
            raise ValueError("text must not be empty")
        tokenizer, model = self._ensure_loaded()
        try:
            import torch

            with self._infer_lock:
                tokenizer.src_lang = source.nllb_code
                inputs = tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS
                )
                with torch.inference_mode():
                    output_ids = model.generate(
                        **inputs,
                        forced_bos_token_id=tokenizer.convert_tokens_to_ids(
                            target.nllb_code
                        ),
                        max_new_tokens=MAX_NEW_TOKENS,
                        num_beams=4,
                    )
                decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        except Exception as exc:
            LOGGER.exception("Translation failed")
            raise ModelError("Translation failed. Please try again.") from exc
        result = decoded[0].strip() if decoded else ""
        if not result:
            raise ModelError("The translation model returned an empty result.")
        return result
