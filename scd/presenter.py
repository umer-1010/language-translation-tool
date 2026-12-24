"""Presentation logic that sits between the SCD service and the web interface.

It turns service results and exceptions into plain strings. It never imports
Gradio, so it can be unit tested and reused by any other front end.
"""

import logging
from dataclasses import dataclass

from scd.errors import TranslationToolError
from scd.languages import AUTO, language_from_name
from scd.service import TranslationService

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
        target = language_from_name(target_label)
        if source_label == AUTO_LABEL:
            source_code = AUTO
        else:
            source_code = language_from_name(source_label).code
        result = service.translate(text, target=target.code, source=source_code)
    except TranslationToolError as exc:
        return UiResponse(translation="", status=f"Warning: {exc.message}", ok=False)
    except Exception:
        LOGGER.exception("Unhandled error while translating")
        return UiResponse(translation="", status=GENERIC_FAILURE, ok=False)

    if result.detected:
        status = (
            f"Detected language: {result.source.name} "
            f"(confidence {result.confidence:.0%}). "
            f"Translated to {result.target.name}."
        )
    else:
        status = f"Translated from {result.source.name} to {result.target.name}."
    return UiResponse(translation=result.translated_text, status=status, ok=True)
