"""A rough draft for short text, shown while a model is still loading."""

from pathlib import Path

from scd.phrasebook import (
    NO_SPACES,
    ROWS,
    build_index,
    load,
    lookup,
    normalise,
)
from scd.rules import LANGUAGES

FOLDER = Path(__file__).parent
# Sentences the models translated earlier, then single words.
MEMORY = build_index(load(FOLDER / "memory.txt"))
# Single words come first, so they win over the phrasebook entries.
WORDS = build_index(
    load(FOLDER / "words.txt") + [row for row in ROWS if row[0] != "sentence"]
)

VERB_LAST = ("Urdu", "Hindi", "Turkish", "Japanese")
FULL_STOP = {"Urdu": "۔", "Hindi": "।", "Chinese": "。", "Japanese": "。"}
QUESTION_MARK = {"Urdu": "؟", "Arabic": "؟", "Chinese": "？", "Japanese": "？"}


def find(key, index):
    """Post: (section, row) for a normalised spelling, or None."""
    for section, keys in index.items():
        if key in keys:
            return section, keys[key]
    return None


def match_words(sentence, source):
    """Split into the longest known pieces.
    Post: a list of (piece, found) where found is None for unknown words.
    """
    text = normalise(sentence)
    joiner = "" if source in NO_SPACES else " "
    units = list(text) if source in NO_SPACES else text.split()
    pieces, start = [], 0
    while start < len(units):
        for end in range(len(units), start, -1):
            piece = joiner.join(units[start:end])
            found = find(piece, WORDS[source])
            if found or end == start + 1:
                pieces.append((piece, found))
                start = end
                break
    return pieces


def reorder(pieces, target):
    """Post: verbs last and "in X" as "X in" for languages that need it."""
    if target not in VERB_LAST:
        return pieces
    ordered, waiting, verbs = [], [], []
    for section, word in pieces:
        if section == "verb":
            verbs.append((section, word))
        elif section == "after":
            waiting.append((section, word))
        else:
            ordered += [(section, word), *waiting]
            waiting = []
    return ordered + waiting + verbs


def draft_sentence(sentence, source, target):
    """Post: (share of known pieces, draft). Unknown words stay as they are."""
    remembered = find(normalise(sentence), MEMORY[source])
    if not remembered:
        english = lookup(sentence, source, "English")
        remembered = english and find(normalise(english), MEMORY["English"])
    if remembered and remembered[1][target][0]:
        return 1.0, remembered[1][target][0]
    pieces = match_words(sentence, source)
    translated = [
        (found[0], found[1][target][0]) if found else ("", piece)
        for piece, found in pieces
    ]
    known = sum(found is not None for _, found in pieces)
    words = [word for _, word in reorder(translated, target) if word]
    text = ("" if target in NO_SPACES else " ").join(words)
    mark = QUESTION_MARK.get(target, "?")
    if not sentence.rstrip().endswith(("?", "؟", "？")):
        mark = FULL_STOP.get(target, ".")
    return known / max(len(pieces), 1), text[:1].upper() + text[1:] + mark


def guess(sentences, source, target):
    """Pre: target is a language name. Any other source is auto-detected.
    Post: (source, draft), or None if no word is known.
    """
    sources = [source]
    if source not in LANGUAGES:
        sources = [name for name in LANGUAGES if name != target]
    best_score, best = 0, None
    for name in sources:
        drafts = [draft_sentence(sentence, name, target) for sentence in sentences]
        score = sum(share for share, _ in drafts) / len(drafts)
        if score > best_score:
            joiner = "" if target in NO_SPACES else " "
            best_score, best = score, (name, joiner.join(d for _, d in drafts))
    return best
