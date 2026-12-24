"""Core SCD logic: language detection followed by translation.

``TranslationService`` is the single entry point for the application logic.
It owns no models; the detector and translator are injected, which keeps the
class easy to test with fakes and independent of any user interface.

Class invariants:
    * ``detector`` and ``translator`` are never ``None`` after construction.
    * The service keeps no per-request state, so one instance can serve many
      requests.
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from scd.backends import LanguageDetector, Translator
from scd.errors import (
    LanguageDetectionError,
    ModelError,
    TranslationToolError,
    UnsupportedLanguageError,
)
from scd.languages import AUTO, Language, ensure_different, get_language, is_supported
from scd.validation import clean_text, split_sentences

LOGGER = logging.getLogger(__name__)

MIN_DETECTION_CONFIDENCE = 0.50


@dataclass(frozen=True)
class DetectionResult:
    language: Language
    confidence: float


@dataclass(frozen=True)
class TranslationResult:
    original_text: str
    translated_text: str
    source: Language
    target: Language
    detected: bool
    confidence: Optional[float]


@contextmanager
def _model_errors(message: str) -> Iterator[None]:
    """Turn any unexpected model exception into ``ModelError(message)``."""
    try:
        yield
    except TranslationToolError:
        raise
    except Exception as exc:
        LOGGER.exception(message)
        raise ModelError(message) from exc


class TranslationService:
    def __init__(self, detector: LanguageDetector, translator: Translator) -> None:
        """Create a service from two collaborators.

        Precondition: ``detector`` and ``translator`` are not ``None``.
        Postcondition: the service is ready to use.
        """
        if detector is None or translator is None:
            raise ValueError("detector and translator are required")
        self.detector = detector
        self.translator = translator

    def detect_language(self, text: str) -> DetectionResult:
        """Classify the language of ``text`` (SCD technique 1: classification).

        Precondition: ``text`` is a string with 1..MAX_CHARS characters once cleaned.
        Postcondition: returns a supported language and a confidence in
        ``[MIN_DETECTION_CONFIDENCE, 1]``.
        Raises:
            * ``EmptyTextError`` / ``TextTooLongError`` / ``InvalidInputError``
              for invalid text.
            * ``LanguageDetectionError`` when the model is not confident enough.
            * ``UnsupportedLanguageError`` when the detected language is not supported.
            * ``ModelError`` when the model fails.
        """
        cleaned = clean_text(text)
        return self._detect(cleaned)

    def translate(self, text: str, target: str, source: str = AUTO) -> TranslationResult:
        """Translate ``text`` into ``target`` (SCD technique 2: translation).

        Precondition:
            * ``text`` is a string with 1..MAX_CHARS characters once cleaned.
            * ``target`` is a supported language code.
            * ``source`` is a supported language code, or ``"auto"`` to detect it.
            * The final source and target languages are different.
        Postcondition:
            * ``result.translated_text`` is a non-empty string.
            * ``result.target`` is the requested target language.
            * ``result.detected`` is ``True`` and ``result.confidence`` is set
              only when the source language was detected automatically.
        Raises: any ``TranslationToolError`` subclass; unexpected errors from the
        models are converted into ``ModelError``.
        """
        cleaned, target_lang = self._prepare(text, target)
        detection = self._detect(cleaned) if self._is_auto(source) else None
        source_lang = self._resolve_source(source, detection, target_lang)

        parts = [
            self._translate_sentence(sentence, source_lang, target_lang)
            for sentence in split_sentences(cleaned)
        ]
        return self._build_result(cleaned, parts, source_lang, target_lang, detection)

    async def translate_async(
        self, text: str, target: str, source: str = AUTO
    ) -> TranslationResult:
        """Same contract as ``translate`` for models that must be awaited.

        Precondition: ``detector`` and ``translator`` expose ``async`` methods.
        Postcondition and errors: identical to ``translate``.
        """
        cleaned, target_lang = self._prepare(text, target)
        detection = None
        if self._is_auto(source):
            with _model_errors("Language detection failed. Please try again."):
                code, confidence = await self.detector.detect(cleaned)
            detection = self._check_detection(code, confidence)
        source_lang = self._resolve_source(source, detection, target_lang)

        parts = []
        for sentence in split_sentences(cleaned):
            with _model_errors("Translation failed. Please try again."):
                translated = await self.translator.translate(
                    sentence, source_lang, target_lang
                )
            parts.append(self._check_translation(translated))
        return self._build_result(cleaned, parts, source_lang, target_lang, detection)

    @staticmethod
    def _prepare(text: str, target: str) -> Tuple[str, Language]:
        return clean_text(text), get_language(target)

    @staticmethod
    def _is_auto(source: str) -> bool:
        return isinstance(source, str) and source.strip().lower() == AUTO

    @staticmethod
    def _resolve_source(
        source: str, detection: Optional[DetectionResult], target: Language
    ) -> Language:
        language = detection.language if detection else get_language(source)
        ensure_different(language, target)
        return language

    @staticmethod
    def _build_result(
        cleaned: str,
        parts: List[str],
        source: Language,
        target: Language,
        detection: Optional[DetectionResult],
    ) -> TranslationResult:
        result = TranslationResult(
            original_text=cleaned,
            translated_text=" ".join(parts),
            source=source,
            target=target,
            detected=detection is not None,
            confidence=detection.confidence if detection else None,
        )
        assert result.translated_text
        assert result.target.code == target.code
        assert result.detected == (result.confidence is not None)
        return result

    def _translate_sentence(
        self, sentence: str, source: Language, target: Language
    ) -> str:
        with _model_errors("Translation failed. Please try again."):
            translated = self.translator.translate(sentence, source, target)
        return self._check_translation(translated)

    @staticmethod
    def _check_translation(translated: str) -> str:
        if not isinstance(translated, str) or not translated.strip():
            raise ModelError("The translation model returned an empty result.")
        return translated.strip()

    def _detect(self, cleaned: str) -> DetectionResult:
        with _model_errors("Language detection failed. Please try again."):
            code, confidence = self.detector.detect(cleaned)
        return self._check_detection(code, confidence)

    @staticmethod
    def _check_detection(code: str, confidence: float) -> DetectionResult:
        if confidence < MIN_DETECTION_CONFIDENCE:
            raise LanguageDetectionError(
                "The language of the text could not be determined reliably. "
                "Please choose the source language yourself."
            )
        if not is_supported(code):
            raise UnsupportedLanguageError(
                f"The text looks like language {code!r}, which is not supported yet. "
                "Please choose a supported source language."
            )
        return DetectionResult(language=get_language(code), confidence=confidence)
