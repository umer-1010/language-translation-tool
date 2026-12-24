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
from dataclasses import dataclass
from typing import Optional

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
        cleaned = clean_text(text)
        target_lang = get_language(target)

        detected = False
        confidence: Optional[float] = None
        if isinstance(source, str) and source.strip().lower() == AUTO:
            detection = self._detect(cleaned)
            source_lang, confidence, detected = detection.language, detection.confidence, True
        else:
            source_lang = get_language(source)

        ensure_different(source_lang, target_lang)

        translated = " ".join(
            self._translate_sentence(sentence, source_lang, target_lang)
            for sentence in split_sentences(cleaned)
        )

        result = TranslationResult(
            original_text=cleaned,
            translated_text=translated,
            source=source_lang,
            target=target_lang,
            detected=detected,
            confidence=confidence,
        )
        assert result.translated_text
        assert result.target.code == target_lang.code
        assert result.detected == (confidence is not None)
        return result

    def _translate_sentence(
        self, sentence: str, source: Language, target: Language
    ) -> str:
        try:
            translated = self.translator.translate(sentence, source, target)
        except TranslationToolError:
            raise
        except Exception as exc:
            LOGGER.exception("Unexpected translator failure")
            raise ModelError("Translation failed. Please try again.") from exc

        if not isinstance(translated, str) or not translated.strip():
            raise ModelError("The translation model returned an empty result.")
        return translated.strip()

    def _detect(self, cleaned: str) -> DetectionResult:
        try:
            code, confidence = self.detector.detect(cleaned)
        except TranslationToolError:
            raise
        except Exception as exc:
            LOGGER.exception("Unexpected detector failure")
            raise ModelError("Language detection failed. Please try again.") from exc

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
