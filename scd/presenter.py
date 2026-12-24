"""Presentation logic that sits between the SCD service and the web interface.

It turns service results and exceptions into plain strings. It never imports
Gradio, so it can be unit tested and reused by any other front end.
"""

import logging
from dataclasses import dataclass
from typing import Tuple

from scd.errors import TranslationToolError
from scd.languages import AUTO, language_from_name
from scd.service import TranslationResult, TranslationService

LOGGER = logging.getLogger(__name__)

AUTO_LABEL = "Auto-detect"

GENERIC_FAILURE = "Something unexpected went wrong. Please try again."


@dataclass(frozen=True)
class UiResponse:
    translation: str
    status: str
    ok: bool


def translate_for_ui(
    service: TranslationService, text: str, source_label: str, target_label: str
) -> UiResponse:
    """Run one translation request and describe the outcome for the interface.

    Precondition: ``service`` is a ``TranslationService``; the labels come from
    the drop-downs (``AUTO_LABEL`` or a language display name).
    Postcondition: always returns a ``UiResponse`` and never raises. ``ok`` is
    ``True`` exactly when ``translation`` holds a translated text.
    """
    try:
        target, source = _codes(source_label, target_label)
        result = service.translate(text, target=target, source=source)
    except Exception as exc:
        return _failure(exc)
    return _success(result)


async def translate_for_ui_async(
    service: TranslationService, text: str, source_label: str, target_label: str
) -> UiResponse:
    """Same contract as ``translate_for_ui`` for awaitable models."""
    try:
        target, source = _codes(source_label, target_label)
        result = await service.translate_async(text, target=target, source=source)
    except Exception as exc:
        return _failure(exc)
    return _success(result)


def _codes(source_label: str, target_label: str) -> Tuple[str, str]:
    target = language_from_name(target_label).code
    if source_label == AUTO_LABEL:
        return target, AUTO
    return target, language_from_name(source_label).code


def _failure(exc: Exception) -> UiResponse:
    if isinstance(exc, TranslationToolError):
        return UiResponse(translation="", status=f"Warning: {exc.message}", ok=False)
    LOGGER.error("Unhandled error while translating", exc_info=exc)
    return UiResponse(translation="", status=GENERIC_FAILURE, ok=False)


def _success(result: TranslationResult) -> UiResponse:
    if result.detected:
        status = (
            f"Detected language: {result.source.name} "
            f"(confidence {result.confidence:.0%}). "
            f"Translated to {result.target.name}."
        )
    else:
        status = f"Translated from {result.source.name} to {result.target.name}."
    return UiResponse(translation=result.translated_text, status=status, ok=True)
