"""Model adapters for the browser build (Transformers.js inside Pyodide).

The online version uses small pre-built models so that a visitor downloads
roughly 150 MB per translation direction instead of more than a gigabyte:

* Classification : a 26 MB BERT language detector.
* Translation    : quantised Marian (OPUS-MT) models, one per direction.
  Pairs that do not involve English go through English (two steps).

Loading is injected through ``load_pipeline`` so these adapters can be unit
tested without a browser.

Invariant: each model is loaded at most once; a failed load is retried on the
next request.
"""

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from scd.errors import ModelError, UnsupportedLanguageError
from scd.languages import SUPPORTED_LANGUAGES, Language

LOGGER = logging.getLogger(__name__)

TRANSFORMERS_JS_VERSION = "3.8.1"
DETECTOR_MODEL_ID = "onnx-community/language_detection-ONNX"
MAX_NEW_TOKENS = 512

# The detector answers with FLORES-200 codes and splits some languages into
# regional variants; their probabilities are added together.
_ARABIC_VARIANTS = ("acm", "acq", "aeb", "ajp", "apc", "arb", "ars", "ary", "arz")
DETECTOR_LABELS: Dict[str, str] = {
    lang.nllb_code: lang.code for lang in SUPPORTED_LANGUAGES.values()
}
DETECTOR_LABELS.update({f"{v}_Arab": "ar" for v in _ARABIC_VARIANTS})
DETECTOR_LABELS["zho_Hant"] = "zh"

Step = Tuple[str, str]  # (model id, target-language prefix or "")

_OPUS = "Xenova/opus-mt-"

TO_ENGLISH: Dict[str, Step] = {
    code: (f"{_OPUS}{code}-en", "")
    for code in ("ar", "de", "es", "fr", "hi", "it", "ja", "nl", "ru", "tr", "zh")
}
TO_ENGLISH["ur"] = ("client-onnx-hub/opus-mt-inc-en", "")
TO_ENGLISH["pt"] = (f"{_OPUS}ROMANCE-en", "")

FROM_ENGLISH: Dict[str, Step] = {
    code: (f"{_OPUS}en-{code}", "")
    for code in ("ar", "de", "es", "fr", "hi", "it", "nl", "ru", "zh")
}
FROM_ENGLISH["ur"] = ("client-onnx-hub/opus-mt-en-inc", ">>urd<<")
FROM_ENGLISH["pt"] = (f"{_OPUS}en-ROMANCE", ">>pt<<")
FROM_ENGLISH["tr"] = (f"{_OPUS}en-mul", ">>tur<<")

PipelineLoader = Callable[[str, str], Awaitable[Any]]


def route(source: Language, target: Language) -> List[Step]:
    """Choose the models that translate ``source`` into ``target``.

    Precondition: ``source`` and ``target`` are different registered languages.
    Postcondition: returns one step, or two steps that pivot through English.
    Raises: ``UnsupportedLanguageError`` when no small model can do the job.
    """
    steps = []
    if source.code != "en":
        steps.append(TO_ENGLISH[source.code])
    if target.code != "en":
        if target.code not in FROM_ENGLISH:
            raise UnsupportedLanguageError(
                f"Translation into {target.name} is not available in the online "
                "version. Please choose another target language."
            )
        steps.append(FROM_ENGLISH[target.code])
    return steps


def combine_predictions(raw: Any) -> Tuple[str, float]:
    """Pick the most likely language from the detector's top predictions.

    Precondition: ``raw`` is a non-empty list of ``{"label", "score"}`` dicts.
    Postcondition: returns ``(code, confidence)`` with ``0 <= confidence <= 1``;
    a language the application does not support keeps its detector label.
    Raises: ``ModelError`` when the structure is not recognised.
    """
    totals: Dict[str, float] = {}
    try:
        for item in raw:
            label = str(item["label"])
            code = DETECTOR_LABELS.get(label, label)
            totals[code] = totals.get(code, 0.0) + float(item["score"])
        best = max(totals, key=totals.get)
    except (TypeError, KeyError, ValueError) as exc:
        raise ModelError(
            "The language-detection model returned an unexpected result."
        ) from exc
    return best, min(totals[best], 1.0)


async def load_pipeline(task: str, model_id: str) -> Any:
    """Load a quantised Transformers.js pipeline (works only in the browser)."""
    from transformers_js_py import import_transformers_js

    transformers = await import_transformers_js(TRANSFORMERS_JS_VERSION)
    return await transformers.pipeline(task, model_id, {"dtype": "q8"})


class _ModelCache:
    def __init__(self, task: str, loader: PipelineLoader) -> None:
        self._task = task
        self._loader = loader
        self._pipes: Dict[str, Any] = {}
        self._lock: Optional[asyncio.Lock] = None

    async def get(self, model_id: str) -> Any:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if model_id not in self._pipes:
                try:
                    self._pipes[model_id] = await self._loader(self._task, model_id)
                except Exception as exc:
                    LOGGER.exception("Could not load %s", model_id)
                    raise ModelError(
                        "The model could not be loaded. Check your internet "
                        "connection and free memory, then try again."
                    ) from exc
            return self._pipes[model_id]


class BrowserLanguageDetector:
    def __init__(self, loader: PipelineLoader = load_pipeline) -> None:
        self._models = _ModelCache("text-classification", loader)

    async def detect(self, text: str) -> Tuple[str, float]:
        """Precondition: ``text`` is non-empty. Returns ``(code, confidence)``."""
        if not text:
            raise ValueError("text must not be empty")
        classify = await self._models.get(DETECTOR_MODEL_ID)
        try:
            raw = await classify(text, {"top_k": 5})
        except Exception as exc:
            LOGGER.exception("Language detection failed")
            raise ModelError("Language detection failed. Please try again.") from exc
        return combine_predictions(raw)


class BrowserTranslator:
    def __init__(self, loader: PipelineLoader = load_pipeline) -> None:
        self._models = _ModelCache("translation", loader)

    async def translate(self, text: str, source: Language, target: Language) -> str:
        """Precondition: ``text`` is non-empty and the languages differ."""
        if not text:
            raise ValueError("text must not be empty")
        result = text
        for model_id, prefix in route(source, target):
            translate = await self._models.get(model_id)
            try:
                raw = await translate(
                    f"{prefix} {result}".strip(),
                    {"max_new_tokens": MAX_NEW_TOKENS, "num_beams": 4},
                )
                result = str(raw[0]["translation_text"]).strip()
            except Exception as exc:
                LOGGER.exception("Translation failed")
                raise ModelError("Translation failed. Please try again.") from exc
            if not result:
                raise ModelError("The translation model returned an empty result.")
        return result
