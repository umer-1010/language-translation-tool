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
app.py          Streamlit interface
scd/rules.py    input rules and supported languages
scd/models.py   model choice, loading and running
scd/service.py  detect, then translate
tests/          PyTest with fake models
index.html      runs the app in the browser (stlite)
```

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
* No translation into Japanese: the small models are not good enough for it.
* Machine translation can be wrong, especially into Urdu.
