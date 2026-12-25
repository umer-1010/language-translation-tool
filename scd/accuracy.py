"""Verified data used to check and correct the small models."""

import re

# Add more names or sentences here to improve the results.
NAMES = {
    "abdul hadi": "عبدالہادی",
    "abdullah": "عبداللہ",
    "adan": "عدن",
    "aliyan": "علیان",
    "atif": "عاطف",
    "bilal": "بلال",
    "dawood": "داؤد",
    "haris": "حارث",
    "iqbal": "اقبال",
    "kamran": "کامران",
    "khan": "خان",
    "malik": "ملک",
    "muhammad": "محمد",
    "murad": "مراد",
    "tahir": "طاہر",
    "umer": "عمر",
    "islamabad": "اسلام آباد",
    "karachi": "کراچی",
    "lahore": "لاہور",
    "pakistan": "پاکستان",
}
PHRASES = {
    "hello": "ہیلو۔",
    "good morning": "صبح بخیر۔",
    "good evening": "شام بخیر۔",
    "good night": "شب بخیر۔",
    "how are you": "آپ کیسے ہیں؟",
    "see you tomorrow": "کل ملتے ہیں۔",
    "what time is it": "کیا وقت ہوا ہے؟",
    "i am learning urdu": "میں اردو سیکھ رہا ہوں۔",
    "i do not understand": "مجھے سمجھ نہیں آئی۔",
    "the library opens at nine in the morning": "لائبریری صبح نو بجے کھلتی ہے۔",
}

QUESTION_WORDS = ("What ", "Where ", "Who ", "How ", "Why ", "Is ", "Are ", "Do ", "Can ")
NAME = "|".join(sorted(NAMES, key=len, reverse=True))
NAME_RUN = re.compile(rf"\b(?:{NAME})\b(?: (?:{NAME})\b)*", re.IGNORECASE)


def find_phrase(sentence):
    """Post: the verified translation of exactly this sentence, or None."""
    key = " ".join(re.sub(r"[.!?,]", " ", sentence).lower().split())
    return PHRASES.get(key)


def tidy(sentence):
    """Post: starts with a capital, "I" is capital and an end mark is present.
    The models translate tidy English much better.
    """
    sentence = re.sub(r"\bi\b", "I", sentence)
    sentence = sentence[:1].upper() + sentence[1:]
    if sentence[-1:].isalnum():
        sentence += "?" if sentence.startswith(QUESTION_WORDS) else "."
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
