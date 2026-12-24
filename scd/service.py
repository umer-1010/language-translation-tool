"""The application logic: detect the language, then translate."""

from scd.models import detect_language, model_steps, translate_sentence
from scd.rules import (
    LANGUAGES,
    TranslationError,
    check_language,
    clean_text,
    split_sentences,
)

AUTO = "Auto-detect"
MIN_CONFIDENCE = 0.5


async def find_source(text):
    """Post: returns a supported language name and the detector confidence."""
    name, confidence = await detect_language(text)
    if confidence < MIN_CONFIDENCE:
        raise TranslationError("Language not clear. Please choose it yourself.")
    if name not in LANGUAGES:
        raise TranslationError("The detected language is not supported.")
    return name, confidence


async def translate_text(text, source, target):
    """Pre: source is AUTO or a language name, target is a language name.
    Post: returns (translation, message) with a non-empty translation.
    Raises TranslationError for bad input or a model failure.
    """
    text = clean_text(text)
    check_language(target)
    message = ""
    if source == AUTO:
        source, confidence = await find_source(text)
        message = f"Detected language: {source} ({confidence:.0%}). "
    check_language(source)
    if source == target:
        raise TranslationError(f"The text is already in {target}.")

    steps = model_steps(source, target)
    sentences = [
        await translate_sentence(sentence, steps)
        for sentence in split_sentences(text)
    ]
    translation = " ".join(sentences)
    assert translation, "postcondition: translation must not be empty"
    return translation, message + f"Translated from {source} to {target}."
