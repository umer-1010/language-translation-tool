"""Model adapters for the browser build (Transformers.js inside Pyodide).

The same two pre-built models as ``backends.py`` run here in their quantised
ONNX form, on the visitor's own computer. Loading is injected through
``load_pipeline`` so these adapters can be unit tested without a browser.

Invariant: each model is loaded at most once; a failed load is retried on the
next request.
"""

import asyncio
import logging
from typing import Any, Awaitable, Callable, Tuple

from scd.backends import first_prediction
from scd.errors import ModelError
from scd.languages import Language

LOGGER = logging.getLogger(__name__)

TRANSFORMERS_JS_VERSION = "3.8.1"
DETECTOR_MODEL_ID = "onnx-community/xlm-roberta-base-language-detection-ONNX"
TRANSLATOR_MODEL_ID = "Xenova/nllb-200-distilled-600M"
MAX_NEW_TOKENS = 512

PipelineLoader = Callable[[str, str], Awaitable[Any]]


async def load_pipeline(task: str, model_id: str) -> Any:
    """Load a quantised Transformers.js pipeline (works only in the browser)."""
    from transformers_js_py import import_transformers_js

    transformers = await import_transformers_js(TRANSFORMERS_JS_VERSION)
    return await transformers.pipeline(task, model_id, {"dtype": "q8"})


class _LazyPipeline:
    def __init__(self, task: str, model_id: str, loader: PipelineLoader) -> None:
        self._task = task
        self._model_id = model_id
        self._loader = loader
        self._pipe = None
        self._lock = asyncio.Lock()

    async def get(self) -> Any:
        async with self._lock:
            if self._pipe is None:
                try:
                    self._pipe = await self._loader(self._task, self._model_id)
                except Exception as exc:
                    LOGGER.exception("Could not load %s", self._model_id)
                    raise ModelError(
                        "The model could not be loaded. Check your internet "
                        "connection and free memory, then try again."
                    ) from exc
            return self._pipe


class BrowserLanguageDetector:
    def __init__(self, loader: PipelineLoader = load_pipeline) -> None:
        self._pipeline = _LazyPipeline("text-classification", DETECTOR_MODEL_ID, loader)

    async def detect(self, text: str) -> Tuple[str, float]:
        """Precondition: ``text`` is non-empty. Returns ``(code, confidence)``."""
        if not text:
            raise ValueError("text must not be empty")
        classify = await self._pipeline.get()
        try:
            raw = await classify(text)
        except Exception as exc:
            LOGGER.exception("Language detection failed")
            raise ModelError("Language detection failed. Please try again.") from exc
        return first_prediction(raw)


class BrowserTranslator:
    def __init__(self, loader: PipelineLoader = load_pipeline) -> None:
        self._pipeline = _LazyPipeline("translation", TRANSLATOR_MODEL_ID, loader)

    async def translate(self, text: str, source: Language, target: Language) -> str:
        """Precondition: ``text`` is non-empty and the languages differ."""
        if not text:
            raise ValueError("text must not be empty")
        translate = await self._pipeline.get()
        try:
            raw = await translate(
                text,
                {
                    "src_lang": source.nllb_code,
                    "tgt_lang": target.nllb_code,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "num_beams": 4,
                },
            )
            result = str(raw[0]["translation_text"]).strip()
        except Exception as exc:
            LOGGER.exception("Translation failed")
            raise ModelError("Translation failed. Please try again.") from exc
        if not result:
            raise ModelError("The translation model returned an empty result.")
        return result
