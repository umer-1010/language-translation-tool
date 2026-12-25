---
title: Language Translation Tool
emoji: 🌐
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# Language Translation Tool

Detects the language of a text and translates it, using small pre-built Hugging
Face models. Open-ended lab for Software Construction and Development (SE321L),
Option B.

Live app: https://huggingface.co/spaces/instnw/language-translation-tool

## Techniques

| Technique | Model | Size |
|---|---|---|
| Text classification (language detection) | `onnx-community/language_detection-ONNX` | 26 MB |
| Machine translation | OPUS-MT, one model per direction | 115 to 150 MB |

## Structure

```
app.py            Streamlit interface
scd/rules.py      input rules and supported languages
scd/phrases.txt   basic sentences, names and words in all languages
scd/phrasebook.py answers basic sentences with no model
scd/accuracy.py   name check for the English to Urdu model
scd/guess.py      quick draft for short text while a model loads
scd/words.txt     common words for the draft
scd/memory.txt    saved model answers for the draft
training/         example sentences and the script that collects answers
scd/models.py     model choice, loading and running
scd/service.py    phrasebook first, then detect and translate
tests/          PyTest with fake models
index.html      runs the app in the browser (stlite)
```

## Built-in phrasebook

A new visitor does not have to wait for a model to translate something basic.
`scd/phrases.txt` holds greetings, everyday questions, names, animals, fruits
and places in all 14 languages, plus patterns such as "My name is ..." and
"Where is ...?". These are answered at once, in every direction, including into
Japanese. Only other sentences need a model, and basic sentences keep
working while it downloads.

Small differences in typing are ignored: capitals, punctuation, accents,
articles and common spellings (Mohammed, Muhammad). To add a sentence or a
name, add a line to `scd/phrases.txt`.

For English to Urdu, the name check also protects listed names inside longer
sentences while the model translates the rest.

## Words the models get wrong

The small models are weak on single words and short phrases ("this pen" came out
as "this call"). About 200 common words are therefore listed with checked Urdu,
and "this/that (one) thing" is answered from the word list into Urdu and Hindi.
Hindi letters that the Urdu model sometimes leaves in a word are rewritten in
Urdu. One unknown word is translated with a warning.

## Model download at start

The models for the chosen languages start downloading as soon as the page
opens, with a progress bar, and the page can be used meanwhile.

## Language detection for short text

The detector is often wrong on very short text (it reads "My brother drinks
milk." as Afrikaans). Text of up to 50 characters made only of known English
words is taken as English, and mostly known words settle an unclear result.

## Quick draft while a model loads

A sentence the phrasebook does not know needs a model. If the text has up to 50
characters and the model is not loaded yet, a draft is shown at once with a
warning, and the model's answer replaces it when it arrives. The draft uses:

1. a saved answer, if the same sentence was translated while collecting
   examples (`scd/memory.txt`);
2. otherwise word by word translation (`scd/words.txt` and the phrasebook),
   with verbs moved to the end for Urdu, Hindi, Turkish and Japanese.

The examples come from running `training/sentences.txt` through the models with
`training/learn.mjs`. This does not retrain a model. The model's Urdu was often
wrong, so these sentences were checked by hand and added to the phrasebook,
where they are answered at once without a warning.

## Run

```
python -m http.server 8000
```

Open http://localhost:8000.

## Test

```
pip install -r requirements-dev.txt
pytest -v
```

## Limitations

* Input is limited to 1000 characters.
* Pairs without English are translated through English.
* Into Japanese only the phrasebook works: the small models are not good enough.
* Machine translation can be wrong, especially into Urdu.
* A word by word draft ignores grammar, and unknown words stay as typed.
* The phrasebook knows only what is listed in `scd/phrases.txt`; its
  translations have not been checked by native speakers of every language.
