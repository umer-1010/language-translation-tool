"""Input validation for text that is about to be translated.

Validation lives in its own module so that the rules can be tested without
loading any model and reused by every caller (the web UI today, a command-line
tool or an API tomorrow).
"""

import re
import unicodedata
from typing import List

from scd.errors import EmptyTextError, InvalidInputError, TextTooLongError

MAX_CHARS = 1000

# Split after sentence punctuation: Latin and Arabic marks need a following
# space (so "3.5" stays whole); Chinese and Japanese marks do not.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?\u06d4\u061f\u0964]) +|(?<=[\u3002\uff01\uff1f]) *")


def clean_text(text: str, max_chars: int = MAX_CHARS) -> str:
    """Validate user text and return a normalised copy.

    Precondition:
        * ``text`` is a ``str``.
        * ``max_chars`` is a positive integer.
    Postcondition:
        * The result is Unicode NFC normalised, has no control characters,
          has runs of whitespace collapsed to one space, and has no leading
          or trailing whitespace.
        * ``1 <= len(result) <= max_chars``.
        * The result contains at least one letter.
    Raises:
        * ``InvalidInputError`` when ``text`` is not a string or has no letters.
        * ``EmptyTextError`` when nothing is left after cleaning.
        * ``TextTooLongError`` when the cleaned text exceeds ``max_chars``.
    """
    if not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if not isinstance(text, str):
        raise InvalidInputError(
            f"Text must be a string, not {type(text).__name__}."
        )

    normalised = unicodedata.normalize("NFC", text)
    kept = []
    for ch in normalised:
        if ch.isspace():
            kept.append(" ")
        elif unicodedata.category(ch).startswith("C"):
            continue
        else:
            kept.append(ch)
    result = " ".join("".join(kept).split())

    if not result:
        raise EmptyTextError("Please enter some text to translate.")
    if not any(ch.isalpha() for ch in result):
        raise InvalidInputError(
            "The text has no letters, so there is nothing to translate."
        )
    if len(result) > max_chars:
        raise TextTooLongError(
            f"The text has {len(result)} characters; the limit is {max_chars}. "
            "Please shorten it or translate it in parts."
        )

    assert 1 <= len(result) <= max_chars
    return result


def split_sentences(text: str) -> List[str]:
    """Split cleaned text into sentences.

    Precondition: ``text`` is the non-empty result of ``clean_text``.
    Postcondition: returns a non-empty list of non-empty sentences in their
    original order; no visible character is lost.
    """
    parts = [part.strip() for part in _SENTENCE_BREAK.split(text) if part.strip()]
    return parts or [text]
