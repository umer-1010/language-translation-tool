"""A rough draft for short text, shown while a model is still loading."""

from pathlib import Path

from scd.phrasebook import (
    NO_SPACES,
    ROWS,
    build_index,
    join,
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
NOUNS = ("noun", "animal", "fruit", "place")
SAME_ORDER = ("Urdu", "Hindi")  # word by word is correct for "this is a pen"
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
    units = list(text) if source in NO_SPACES else text.split()
    pieces, start = [], 0
    while start < len(units):
        for end in range(len(units), start, -1):
            piece = join(units[start:end], source)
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


def recall(sentence, source, target):
    """Post: the whole sentence if it is already known, else None.
    Checked sentences come before the saved answers of the models.
    """
    known = lookup(sentence, source, target)
    if known:
        return known
    saved = find(normalise(sentence), MEMORY[source])
    if not saved:
        english = lookup(sentence, source, "English")
        saved = english and find(normalise(english), MEMORY["English"])
    return saved[1][target][0] if saved else None


def end_mark(sentence, target):
    """Post: the question mark or full stop of the target language."""
    if sentence.rstrip().endswith(("?", "؟", "？")):
        return QUESTION_MARK.get(target, "?")
    return FULL_STOP.get(target, ".")


def word_by_word(sentence, source, target):
    """Post: (share of known pieces, draft). Unknown words stay as they are.
    The share is 0 when there is nothing to show.
    """
    pieces = match_words(sentence, source)
    translated = [
        (found[0], found[1][target][0])
        if found
        else ("", lookup(piece, source, target) or piece)
        for piece, found in pieces
    ]
    words = [word for _, word in reorder(translated, target) if word]
    if not words:
        return 0.0, sentence
    share = sum(found is not None for _, found in pieces) / len(pieces)
    text = join(words, target)
    return share, text[:1].upper() + text[1:] + end_mark(sentence, target)


def is_pointing(pieces):
    """Post: True for "this/that (is) (one) <noun>" made of known pieces."""
    if len(pieces) < 2 or not all(found for _, found in pieces):
        return False
    first, *middle, (_, last) = pieces
    return (
        first[0] in ("this", "that")
        and all(piece in ("is", "one") for piece, _ in middle)
        and last[0] in NOUNS
    )


def known_answer(sentence, source, target):
    """Post: an answer from the checked lists, or None. These are the
    phrasebook, one known word, and short "this pen" phrases, which the models
    often get wrong.
    """
    known = lookup(sentence, source, target)
    if known:
        return known
    pieces = match_words(sentence, source)
    if len(pieces) == 1 and pieces[0][1]:
        section, row = pieces[0][1]
        return None if section in ("verb", "after") else row[target][0] or None
    if source == "English" and target in SAME_ORDER and is_pointing(pieces):
        return word_by_word(sentence, source, target)[1]
    return None


def draft_text(sentences, source, target):
    """Pre: at least one sentence.
    Post: (average share of known pieces, draft of all sentences).
    """
    shares, drafts = [], []
    for sentence in sentences:
        known = recall(sentence, source, target)
        share, draft = (1.0, known) if known else word_by_word(sentence, source, target)
        shares.append(share)
        drafts.append(draft)
    return sum(shares) / len(shares), join(drafts, target)


def best_draft(sentences, source, target):
    """Pre: at least one sentence and a supported target. A source that is not
    a language name (auto-detect) means every language is tried.
    Post: (share of known pieces, source, draft) of the best source language.
    """
    assert sentences and target in LANGUAGES, "precondition of best_draft"
    sources = [source]
    if source not in LANGUAGES:
        sources = [name for name in LANGUAGES if name != target]
    drafts = {name: draft_text(sentences, name, target) for name in sources}
    best = max(drafts, key=lambda name: drafts[name][0])
    share, draft = drafts[best]
    return share, best, draft


def guess(sentences, source, target):
    """Post: (source, draft) with a non-empty draft, or None if no word is
    known.
    """
    share, source, draft = best_draft(sentences, source, target)
    return (source, draft) if share else None
