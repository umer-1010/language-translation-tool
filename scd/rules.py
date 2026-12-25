"""Input rules and the supported languages."""

import re

MAX_CHARS = 1000
ENGLISH_WORDS = {
    "am", "are", "good", "hello", "how", "i", "is", "morning", "my", "name",
    "night", "please", "thank", "the", "to", "what", "where", "you", "your",
}

# name: (short code, label used by the detector model)
LANGUAGES = {
    "English": ("en", "eng_Latn"),
    "Urdu": ("ur", "urd_Arab"),
    "Hindi": ("hi", "hin_Deva"),
    "Arabic": ("ar", "arb_Arab"),
    "German": ("de", "deu_Latn"),
    "French": ("fr", "fra_Latn"),
    "Spanish": ("es", "spa_Latn"),
    "Italian": ("it", "ita_Latn"),
    "Portuguese": ("pt", "por_Latn"),
    "Dutch": ("nl", "nld_Latn"),
    "Russian": ("ru", "rus_Cyrl"),
    "Turkish": ("tr", "tur_Latn"),
    "Chinese": ("zh", "zho_Hans"),
    "Japanese": ("ja", "jpn_Jpan"),
}


class TranslationError(Exception):
    """A problem that can be shown to the user as it is."""


def check_language(name):
    """Pre: name is any value. Post: name is a supported language."""
    if name not in LANGUAGES:
        raise TranslationError(f"Unsupported language: {name}.")


def clean_text(text):
    """Pre: text is a string.
    Post: returns 1 to MAX_CHARS characters with single spaces and a letter.
    """
    if not isinstance(text, str):
        raise TranslationError("The input must be text.")
    text = " ".join(text.split())
    if not text:
        raise TranslationError("Please enter some text.")
    if not any(char.isalpha() for char in text):
        raise TranslationError("The text has no letters to translate.")
    if len(text) > MAX_CHARS:
        raise TranslationError(
            f"The text has {len(text)} characters. The limit is {MAX_CHARS}."
        )
    return text


def split_sentences(text):
    """Pre: text is the result of clean_text. Post: a list of its sentences."""
    parts = re.split(r"(?<=[.!?۔؟।]) +|(?<=[。！？])", text)
    return [part for part in parts if part]


def looks_english(text):
    """Post: True if at least half of the words are very common English words."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    return 2 * sum(word in ENGLISH_WORDS for word in words) >= len(words) > 0
