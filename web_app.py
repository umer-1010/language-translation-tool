"""Gradio interface for the browser build (Gradio-Lite on a static host)."""

import gradio as gr

from scd.browser_backends import BrowserLanguageDetector, BrowserTranslator
from scd.languages import language_names
from scd.presenter import AUTO_LABEL, translate_for_ui_async
from scd.service import TranslationService
from scd.validation import MAX_CHARS

service = TranslationService(BrowserLanguageDetector(), BrowserTranslator())


async def handle_translate(text, source_label, target_label):
    response = await translate_for_ui_async(service, text, source_label, target_label)
    return response.translation, response.status


with gr.Blocks(title="Language Translation Tool") as demo:
    gr.Markdown(
        "# Language Translation Tool\n"
        "Detects the language of your text, then translates it with Hugging Face "
        "models that run inside your browser.\n\n"
        "**The first translation downloads about 1.2 GB and can take several "
        "minutes.** Later requests are much faster."
    )
    with gr.Row():
        source = gr.Dropdown(
            [AUTO_LABEL, *language_names()], value=AUTO_LABEL, label="From"
        )
        target = gr.Dropdown(language_names(), value="Urdu", label="To")
    with gr.Row():
        text = gr.Textbox(
            label=f"Text (up to {MAX_CHARS} characters)",
            lines=6,
            placeholder="Type or paste text here",
        )
        translation = gr.Textbox(label="Translation", lines=6, interactive=False)
    button = gr.Button("Translate", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    button.click(handle_translate, [text, source, target], [translation, status])

demo.launch()
