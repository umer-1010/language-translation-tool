"""The application logic: detect the language, then translate."""

from scd.accuracy import (
    for_detection,
    hide_names,
    restore_names,
    tidy,
    to_urdu_script,
)
from scd.guess import best_draft, guess, known_answer
from scd.models import (
    DETECTOR,
    NO_ONLINE_TARGET,
    detect_language,
    is_ready,
    model_steps,
    start_model,
    translate_sentence,
)
from scd.phrasebook import translate_all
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
MOSTLY_KNOWN = 0.75  # share of known words that settles an unclear detection
SHORT = 50  # longest text that gets a draft while a model is loading


def known_english(text, target):
    """Post: True if the text is short and made only of known English words."""
    share = best_draft(split_sentences(text), "English", target)[0]
    return share == 1 and len(text) <= SHORT


async def find_source(text, target):
    """Post: returns a supported language name and how it was found.
    The detector often mistakes very short English, so known words come first.
    """
    if known_english(text, target):
        return "English", "all words known"
    name, confidence = await detect_language(for_detection(text))
    unclear = confidence < MIN_CONFIDENCE
    if not unclear and name in LANGUAGES:
        return name, f"{confidence:.0%}"
    if unclear and looks_english(text):
        return "English", "common English words"
    share, name, _ = best_draft(split_sentences(text), AUTO, target)
    if share >= MOSTLY_KNOWN:
        return name, "known words"
    if unclear:
        raise TranslationError("Language not clear. Please choose it yourself.")
    raise TranslationError("The detected language is not supported.")


def from_phrasebook(sentences, source, target):
    """Post: (source, translation) if no model is needed, else None."""
    if source == target:
        return None
    sources = [source]
    if source == AUTO:
        sources = [name for name in LANGUAGES if name != target]
    found = translate_all(sentences, sources, target, known_answer)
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
    """Use the checked lists if they know the sentence, else a model.
    Post: an Urdu result has no Hindi letters.
    """
    known = accurate and known_answer(sentence, source, target)
    if known:
        return known
    if accurate and (source, target) == ("English", "Urdu"):
        result = await translate_with_names(sentence, steps)
    else:
        result = await translate_sentence(sentence, steps)
    return to_urdu_script(result) if target == "Urdu" else result


def preload(source, target):
    """Start the downloads that this choice of languages will need, so the
    model is on its way before the first request.
    Pre: source is AUTO or a language name, target is a language name.
    Post: returns the model ids without waiting for them.
    """
    wanted = [("text-classification", DETECTOR)] if source == AUTO else []
    source = "English" if source == AUTO else source
    code = LANGUAGES[target][0]
    if source != target and code not in NO_ONLINE_TARGET:
        steps = model_steps(source, target)
        wanted += [("translation", model_id) for model_id, _ in steps]
    for task, model_id in wanted:
        start_model(task, model_id)
    return [model_id for _, model_id in wanted]


def check_request(text, source, target):
    """Pre: any values.
    Post: returns clean text, and both language names are supported.
    Raises TranslationError otherwise.
    """
    text = clean_text(text)
    check_language(target)
    if source != AUTO:
        check_language(source)
    return text


def quick_draft(text, source, target):
    """Post: (translation, message) to show while models load, or None if the
    text is long, the models are ready or no word of it is known.
    Raises TranslationError for bad input.
    """
    text = check_request(text, source, target)
    sentences = split_sentences(text)
    if len(text) > SHORT or source == target:
        return None
    if from_phrasebook(sentences, source, target):
        return None
    found = guess(sentences, source, target)
    if not found:
        return None
    detects = source == AUTO and not known_english(text, target)
    needed = [DETECTOR] if detects else []
    source, translation = found
    needed += [model_id for model_id, _ in model_steps(source, target)]
    if is_ready(needed):
        return None
    assert translation, "postcondition: draft must not be empty"
    return translation, (
        "This may be inaccurate because the model is still being downloaded. "
        f"It is a quick draft from {source} to {target}."
    )


async def translate_text(text, source, target, accurate=True):
    """Pre: source is AUTO or a language name, target is a language name.
    Post: returns (translation, message) with a non-empty translation.
    Raises TranslationError for bad input or a model failure.
    """
    text = check_request(text, source, target)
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
        source, how = await find_source(text, target)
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
    if len(text.split()) == 1:
        message += "One word alone is often translated wrongly. Try a sentence. "
    return translation, message + f"Translated from {source} to {target}."
