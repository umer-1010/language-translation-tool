"""Exception hierarchy for the translation tool.

Every error that the SCD logic raises on purpose derives from
``TranslationToolError``. The user interface only has to catch that one base
class to show a readable message instead of a stack trace.

Invariant: every exception carries a non-empty, human-readable ``message``.
"""


class TranslationToolError(Exception):
    """Base class for all errors raised on purpose by the SCD logic."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidInputError(TranslationToolError):
    """The caller supplied input that breaks a precondition."""


class EmptyTextError(InvalidInputError):
    """The text is empty or contains only whitespace."""


class TextTooLongError(InvalidInputError):
    """The text is longer than the allowed maximum."""


class UnsupportedLanguageError(InvalidInputError):
    """A language code is not in the supported-language registry."""


class SameLanguageError(InvalidInputError):
    """Source and target language are the same, so there is nothing to translate."""


class LanguageDetectionError(TranslationToolError):
    """The language of the text could not be determined with enough confidence."""


class ModelError(TranslationToolError):
    """A Hugging Face model failed to load or to produce a usable result."""
