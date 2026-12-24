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

Detects the language of a text and translates it into one of 14 languages using
pre-built Hugging Face models. Open-ended lab for Software Construction and
Development (SE321L), Option B.

## Techniques

| Technique | Model |
|---|---|
| Text classification (language detection) | `papluca/xlm-roberta-base-language-detection` |
| Machine translation | `facebook/nllb-200-distilled-600M` (CC-BY-NC 4.0, non-commercial use) |

## Structure

```
app.py              Gradio interface for a normal Python server
web_app.py          Streamlit interface for the browser build (stlite)
index.html          loads the browser build on a static Space
scd/browser_backends.py  the same models through Transformers.js
scd/presenter.py    turns results and errors into messages
scd/service.py      detection then translation
scd/validation.py   input rules and sentence splitting
scd/languages.py    supported-language registry
scd/errors.py       exception hierarchy
scd/backends.py     Hugging Face model adapters
tests/              PyTest suite using fake models
```

## Online version

The Space is static: stlite runs Streamlit and Python in the visitor's browser
and Transformers.js runs small pre-built models there.

| Technique | Online model | Size |
|---|---|---|
| Language detection | `onnx-community/language_detection-ONNX` | 26 MB |
| Translation | OPUS-MT, one model per direction (`Xenova/opus-mt-*`, `client-onnx-hub/opus-mt-en-inc` and `inc-en` for Urdu) | 115 to 150 MB |

Pairs without English are translated through English. Translation into Japanese
is not available online because the small models are not good enough for it.
The local Gradio app uses the larger NLLB model listed above.

## Run locally

```
pip install -r requirements.txt gradio==6.34.0
python app.py
```

The first run downloads about 3.5 GB of models.

## Test

The tests need no model and no network.

```
pip install -r requirements-dev.txt
pytest -v
```

## Limitations

* Input is limited to 1000 characters.
* The detector can be wrong on very short or meaningless text; choose the source language in that case.
* Sentence splitting is punctuation based, so abbreviations such as "Dr." may split a sentence.
* Machine translation can be inaccurate and should not be used for critical content.
