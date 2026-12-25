"""Pre-built Hugging Face models, run in the browser with Transformers.js."""

import asyncio

from scd.rules import LANGUAGES, TranslationError

DETECTOR = "onnx-community/language_detection-ONNX"
TRANSFORMERS_JS = "3.8.1"
OPUS = "Xenova/opus-mt-"
ARABIC_LABELS = {
    f"{code}_Arab"
    for code in ("acm", "acq", "aeb", "ajp", "apc", "arb", "ars", "ary", "arz")
}

# Directions that do not follow the usual model name: (model, text prefix)
SPECIAL_TO_ENGLISH = {
    "ur": "client-onnx-hub/opus-mt-inc-en",
    "pt": OPUS + "ROMANCE-en",
}
SPECIAL_FROM_ENGLISH = {
    "ur": ("client-onnx-hub/opus-mt-en-inc", ">>urd<< "),
    "pt": (OPUS + "en-ROMANCE", ">>pt<< "),
    "tr": (OPUS + "en-mul", ">>tur<< "),
}
NO_ONLINE_TARGET = {"ja"}

_loading = {}  # model id to the task that loads it
_downloads = {}
_active = set()  # models that are being downloaded now


def note_progress(info):
    """Remember how much of each model file has arrived."""
    if info.status == "progress" and info.file.endswith(".onnx") and info.total:
        _downloads[info.name, info.file] = (info.loaded, info.total)


def download_fraction():
    """Post: a number from 0 to 1, or None if nothing is being loaded."""
    total = sum(size for _, size in _downloads.values())
    return sum(done for done, _ in _downloads.values()) / total if total else None


async def load_model(task, model_id):
    """Download a small (8-bit) model. Works only in a web browser."""
    from pyodide.ffi import create_proxy
    from transformers_js_py import import_transformers_js

    transformers = await import_transformers_js(TRANSFORMERS_JS)
    options = {"dtype": "q8", "progress_callback": create_proxy(note_progress)}
    _active.add(model_id)
    try:
        return await transformers.pipeline(task, model_id, options)
    finally:
        _active.discard(model_id)
        if not _active:  # keeps the percentage from jumping back
            _downloads.clear()


def has_failed(loading):
    """Post: True if this download ended without a model."""
    return loading.done() and (loading.cancelled() or bool(loading.exception()))


def start_model(task, model_id):
    """Start a download without waiting for it. Each model is loaded once.
    Post: returns the one download of this model, started again if it failed.
    """
    loading = _loading.get(model_id)
    if loading is None or has_failed(loading):
        loading = _loading[model_id] = asyncio.ensure_future(
            load_model(task, model_id)
        )
    return loading


async def get_model(task, model_id):
    """A request made during a download waits for the same download."""
    loading = start_model(task, model_id)
    try:
        return await asyncio.shield(loading)
    except Exception:
        _loading.pop(model_id, None)
        raise


def is_ready(model_ids):
    """Post: True if all these models are already loaded."""
    tasks = [_loading.get(model_id) for model_id in model_ids]
    return all(task and task.done() and not has_failed(task) for task in tasks)


def is_loading(model_ids):
    """Post: True while at least one of these models is being downloaded."""
    tasks = [_loading.get(model_id) for model_id in model_ids]
    return any(task and not task.done() for task in tasks)


async def run_model(task, model_id, text, options):
    """Load a model once, run it and turn any failure into TranslationError."""
    try:
        model = await get_model(task, model_id)
        return await model(text, options)
    except Exception as error:
        raise TranslationError(
            "The model failed. Check your internet connection and try again."
        ) from error


def language_of(label):
    """Return the language name for a detector label, else the label itself."""
    if label in ARABIC_LABELS:
        return "Arabic"
    for name, (_, detector_label) in LANGUAGES.items():
        if label == detector_label:
            return name
    return label


async def detect_language(text):
    """Classify text. Post: returns (language name or label, confidence)."""
    predictions = await run_model(
        "text-classification", DETECTOR, text, {"top_k": 5}
    )
    scores = {}
    for item in predictions:
        name = language_of(item["label"])
        scores[name] = scores.get(name, 0) + item["score"]
    best = max(scores, key=scores.get)
    return best, min(scores[best], 1.0)


def model_steps(source, target):
    """Pre: two different supported names.
    Post: one or two (model, prefix) steps; other pairs go through English.
    """
    source_code, target_code = LANGUAGES[source][0], LANGUAGES[target][0]
    if target_code in NO_ONLINE_TARGET:
        raise TranslationError(f"Translation into {target} is not available yet.")
    steps = []
    if source_code != "en":
        model = SPECIAL_TO_ENGLISH.get(source_code, f"{OPUS}{source_code}-en")
        steps.append((model, ""))
    if target_code != "en":
        default = (f"{OPUS}en-{target_code}", "")
        steps.append(SPECIAL_FROM_ENGLISH.get(target_code, default))
    return steps


async def translate_sentence(sentence, steps):
    """Run one sentence through every step. Post: a non-empty translation."""
    for model_id, prefix in steps:
        output = await run_model(
            "translation",
            model_id,
            prefix + sentence,
            {"max_new_tokens": 512, "num_beams": 4},
        )
        sentence = output[0]["translation_text"].strip()
        if not sentence:
            raise TranslationError("The model returned an empty translation.")
    return sentence
