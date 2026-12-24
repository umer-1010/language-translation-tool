---
title: Language Translation Tool
emoji: 🌐
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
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
app.py              Gradio interface (no decisions here)
scd/presenter.py    turns results and errors into messages
scd/service.py      detection then translation
scd/validation.py   input rules and sentence splitting
scd/languages.py    supported-language registry
scd/errors.py       exception hierarchy
scd/backends.py     Hugging Face model adapters
tests/              PyTest suite using fake models
```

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
