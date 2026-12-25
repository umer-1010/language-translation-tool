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
Japanese. Only other sentences download a model, and basic sentences keep
working during that download.

Small differences in typing are ignored: capitals, punctuation, accents,
articles and common spellings (Mohammed, Muhammad). To add a sentence or a
name, add a line to `scd/phrases.txt`.

For English to Urdu, the name check also protects listed names inside longer
sentences while the model translates the rest.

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
* The phrasebook knows only what is listed in `scd/phrases.txt`; its
  translations have not been checked by native speakers of every language.
