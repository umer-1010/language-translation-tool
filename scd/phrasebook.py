"""Basic sentences answered at once from phrases.txt, with no model."""

import re
import unicodedata
from pathlib import Path

from scd.rules import LANGUAGES

DATA = Path(__file__).with_name("phrases.txt")
ARTICLES = re.compile(
    r"\b(?:a|an|the|der|die|das|ein|eine|un|une|la|le|les|el|los|las|uno|una"
    r"|il|lo|um|uma|o|os|as|een|de|het|bir)\b|\bl['’]|\bال"
)
MEASURE_WORDS = re.compile(r"^一[只头匹个条根]")
NO_SPACES = ("Chinese", "Japanese")


def normalise(text):
    """Post: lower case without accents, punctuation, articles or extra spaces."""
    text = unicodedata.normalize("NFD", text.lower())
    text = re.sub("[\u0300-\u036f\u064b-\u0655]", "", text)
    text = unicodedata.normalize("NFC", text).replace("ı", "i")
    text = ARTICLES.sub(" ", text)
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    text = " ".join(text.split())
    if re.search("[\u3040-\u30ff\u4e00-\u9fff]", text):
        text = MEASURE_WORDS.sub("", text.replace(" ", ""))
    return text


def join(words, language):
    """Post: one text, with no spaces between words in Chinese and Japanese."""
    return ("" if language in NO_SPACES else " ").join(words)


def load(path=DATA):
    """Post: returns (section, {language: spellings}) for every data row."""
    rows, section = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            section = line.strip("[]")
        elif line and not line.startswith("#"):
            cells = line.split("|")
            cells = [cells[0] if cell == "=" else cell for cell in cells]
            if section == "sentence":  # only the first columns are filled
                cells += [""] * (len(LANGUAGES) - len(cells))
            assert len(cells) == len(LANGUAGES), f"bad row: {line}"
            spellings = [cell.split("/") for cell in cells]
            rows.append((section, dict(zip(LANGUAGES, spellings))))
    return rows


def build_index(rows):
    """Post: index[language][section][normalised spelling] is that row."""
    index = {language: {} for language in LANGUAGES}
    for section, row in rows:
        if section.startswith("say "):
            continue
        for language, spellings in row.items():
            keys = index[language].setdefault(section, {})
            for spelling in filter(None, spellings):
                keys.setdefault(normalise(spelling), row)
    return index


ROWS = load()
INDEX = build_index(ROWS)
TEMPLATES = [(name[4:], row) for name, row in ROWS if name.startswith("say ")]


def fill(words, section, source, target):
    """Post: the words in the target language, or None if one is unknown.
    Several names in a row (for example a first and last name) are accepted.
    """
    keys = INDEX[source].get(section, {})
    text = " ".join(words)
    row = keys.get(normalise(text))
    if row:
        return row[target][0]
    if section != "name":
        return None
    for cut in range(len(words) - 1, 0, -1):
        first = fill(words[:cut], section, source, target)
        rest = first and fill(words[cut:], section, source, target)
        if rest:
            return f"{first} {rest}"
    return None


def fill_template(key, source, target):
    """Post: a translated pattern such as "My name is {}", or None."""
    for section, row in TEMPLATES:
        for pattern in row[source]:
            before, after = (normalise(part) for part in pattern.split("{}"))
            if not (key.startswith(before) and key.endswith(after)):
                continue
            middle = key[len(before):len(key) - len(after)].split()
            word = middle and fill(middle, section, source, target)
            if word:
                result = row[target][0].replace("{}", word)
                if target == "Arabic" and word.endswith("ة"):
                    result = result.replace("هذا", "هذه")
                return result[0].upper() + result[1:]
    return None


def lookup(sentence, source, target):
    """Pre: supported language names.
    Post: the translation from the phrasebook, or None if it is not there.
    """
    key = normalise(sentence)
    for keys in INDEX[source].values():
        if key in keys and keys[key][target][0]:
            return keys[key][target][0]
    result = fill_template(key, source, target)
    if result:
        return result
    parts = [part for part in re.split("[,،、，]", sentence) if part.strip()]
    if len(parts) < 2:
        return None
    results = [lookup(part, source, target) for part in parts]
    return " ".join(results) if all(results) else None


def translate_all(sentences, sources, target, find=lookup):
    """Post: (source, translation) if one source language knows every
    sentence, else None.
    """
    for source in sources:
        results = [find(sentence, source, target) for sentence in sentences]
        if all(results):
            return source, join(results, target)
    return None


def examples():
    """Post: the English sentences and words that need no download."""
    return [row["English"][0] for name, row in ROWS if name == "phrase"]
