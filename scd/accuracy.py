"""Checks that help the small English to Urdu model with names."""

import re

from scd.phrasebook import ROWS

# English spelling to Urdu spelling, taken from the phrasebook data.
NAMES = {
    spelling.lower(): row["Urdu"][0]
    for section, row in ROWS
    if section in ("name", "city", "country")
    for spelling in row["English"]
}

QUESTION_WORDS = ("What", "Where", "Who", "How", "Why", "Is", "Are", "Do", "Can")
NAME = "|".join(sorted(NAMES, key=len, reverse=True))
NAME_RUN = re.compile(rf"\b(?:{NAME})\b(?: (?:{NAME})\b)*", re.IGNORECASE)


# Hindi letters that a model sometimes leaves inside Urdu, and their Urdu form.
HINDI_TO_URDU = {
    ord(pair[0]): pair[1:]
    for pair in (
        "अا", "आآ", "इا", "ईای", "उا", "ऊاو", "एاے", "ऐاے", "ओاو", "औاو", "कک",
        "खکھ", "गگ", "घگھ", "ङن", "चچ", "छچھ", "जج", "झجھ", "ञن", "टٹ", "ठٹھ",
        "डڈ", "ढڈھ", "णن", "तت", "थتھ", "दد", "धدھ", "नن", "पپ", "फپھ", "बب",
        "भبھ", "मم", "यی", "रر", "लل", "वو", "शش", "षش", "सس", "हہ", "ाا", "ीی",
        "ूو", "ेی", "ैی", "ोو", "ौو", "ंں", "ँں", "ःہ", "ि", "ु", "्", "़",
    )
}


def to_urdu_script(text):
    """Post: the text has no Hindi letters left, for example पेन becomes پین."""
    text = re.sub("े(?![\u0900-\u097f])", "ے", text)
    return text.translate(HINDI_TO_URDU)


def tidy(sentence):
    """Post: starts with a capital, "I" is capital and an end mark is present.
    The models translate tidy English much better.
    """
    sentence = re.sub(r"\bi\b", "I", sentence)
    sentence = sentence[:1].upper() + sentence[1:]
    if sentence[-1:].isalnum():
        sentence += "?" if sentence.split()[0] in QUESTION_WORDS else "."
    return sentence


def for_detection(text):
    """Post: tidy text with known names replaced, so names do not mislead."""
    return tidy(NAME_RUN.sub("he", text))


def hide_names(sentence):
    """Post: returns the sentence with known names as X1, X2 and their Urdu."""
    urdu = []

    def hide(match):
        names = re.findall(rf"(?:{NAME})\b", match.group().lower())
        urdu.append(" ".join(NAMES[name] for name in names))
        return f"X{len(urdu)}"

    return NAME_RUN.sub(hide, sentence), urdu


def restore_names(translation, urdu):
    """Post: the names are put back, or None if the model lost or repeated one."""
    translation = re.sub(r"ایکس ?(\d)", r"X\1", translation)
    translation = re.sub(r"\b(X\d)(?: \1\b)+", r"\1", translation)
    for number in range(len(urdu), 0, -1):
        if translation.count(f"X{number}") != 1:
            return None
        translation = translation.replace(f"X{number}", urdu[number - 1])
    return translation
