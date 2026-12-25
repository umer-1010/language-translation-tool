"""The application logic: detect the language, then translate."""

from scd.accuracy import for_detection, hide_names, restore_names, tidy
from scd.models import detect_language, model_steps, translate_sentence
from scd.phrasebook import lookup, translate_all
from scd.rules import (
    LANGUAGES,
    TranslationError,
    check_language,
    clean_text,
    looks_english,
    split_sentences,
)

AUTO = "Auto-detect"
MIN_CONFIDENCE = 0.5


async def find_source(text):
    """Post: returns a supported language name and how it was found."""
    name, confidence = await detect_language(for_detection(text))
    if confidence < MIN_CONFIDENCE:
        if looks_english(text):
            return "English", "common English words"
        raise TranslationError("Language not clear. Please choose it yourself.")
    if name not in LANGUAGES:
        raise TranslationError("The detected language is not supported.")
    return name, f"{confidence:.0%}"


def from_phrasebook(sentences, source, target):
    """Post: (source, translation) if no model is needed, else None."""
    if source == target:
        return None
    sources = [source]
    if source == AUTO:
        sources = [name for name in LANGUAGES if name != target]
    found = translate_all(sentences, sources, target)
    already = source == AUTO and not found
    if already and translate_all(sentences, [target], target):
        raise TranslationError(f"The text is already in {target}.")
    return found


async def translate_with_names(sentence, steps):
    """English to Urdu: keep the listed names spelled correctly."""
    sentence = tidy(sentence)
    hidden, names = hide_names(sentence)
    if names:
        restored = restore_names(await translate_sentence(hidden, steps), names)
        if restored:
            return restored
    return await translate_sentence(sentence, steps)


async def translate_one(sentence, source, target, steps, accurate):
    """Use the phrasebook if it knows the sentence, else a model."""
    if accurate:
        known = lookup(sentence, source, target)
        if known:
            return known
        if (source, target) == ("English", "Urdu"):
            return await translate_with_names(sentence, steps)
    return await translate_sentence(sentence, steps)


async def translate_text(text, source, target, accurate=True):
    """Pre: source is AUTO or a language name, target is a language name.
    Post: returns (translation, message) with a non-empty translation.
    Raises TranslationError for bad input or a model failure.
    """
    text = clean_text(text)
    check_language(target)
    if source != AUTO:
        check_language(source)
    sentences = split_sentences(text)
    if accurate:
        found = from_phrasebook(sentences, source, target)
        if found:
            source, translation = found
            return translation, (
                f"Answered at once by the phrasebook: {source} to {target}."
            )
    message = ""
    if source == AUTO:
        source, how = await find_source(text)
        message = f"Detected language: {source} ({how}). "
    if source == target:
        raise TranslationError(f"The text is already in {target}.")

    steps = model_steps(source, target)
    results = [
        await translate_one(sentence, source, target, steps, accurate)
        for sentence in sentences
    ]
    translation = " ".join(results)
    assert translation, "postcondition: translation must not be empty"
    return translation, message + f"Translated from {source} to {target}."
