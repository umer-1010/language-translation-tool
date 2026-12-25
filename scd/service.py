"""The application logic: detect the language, then translate."""

from scd.accuracy import (
    find_phrase,
    for_detection,
    hide_names,
    restore_names,
    tidy,
)
from scd.models import detect_language, model_steps, translate_sentence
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


async def translate_checked(sentence, steps):
    """Compare with the verified data, then check what the model returns."""
    verified = find_phrase(sentence)
    if verified:
        return verified
    sentence = tidy(sentence)
    hidden, names = hide_names(sentence)
    if names:
        restored = restore_names(await translate_sentence(hidden, steps), names)
        if restored:
            return restored
    return await translate_sentence(sentence, steps)


async def translate_text(text, source, target, accurate=True):
    """Pre: source is AUTO or a language name, target is a language name.
    Post: returns (translation, message) with a non-empty translation.
    Raises TranslationError for bad input or a model failure.
    """
    text = clean_text(text)
    check_language(target)
    message = ""
    if source == AUTO:
        source, how = await find_source(text)
        message = f"Detected language: {source} ({how}). "
    check_language(source)
    if source == target:
        raise TranslationError(f"The text is already in {target}.")

    steps = model_steps(source, target)
    translate = translate_sentence
    if accurate and (source, target) == ("English", "Urdu"):
        translate = translate_checked
        message += "Checked with verified data. "
    sentences = [
        await translate(sentence, steps)
        for sentence in split_sentences(text)
    ]
    translation = " ".join(sentences)
    assert translation, "postcondition: translation must not be empty"
    return translation, message + f"Translated from {source} to {target}."
