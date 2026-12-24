"""Gradio user interface for the Language Translation Tool.

This file only builds widgets and forwards events. All decisions live in the
``scd`` package.
"""

import logging

import gradio as gr

from scd.backends import HFLanguageDetector, HFTranslator
from scd.languages import language_names
from scd.presenter import AUTO_LABEL, translate_for_ui
from scd.service import TranslationService
from scd.validation import MAX_CHARS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

service = TranslationService(HFLanguageDetector(), HFTranslator())


def handle_translate(text, source_label, target_label):
    response = translate_for_ui(service, text, source_label, target_label)
    return response.translation, response.status


with gr.Blocks(title="Language Translation Tool") as demo:
    gr.Markdown(
        "# Language Translation Tool\n"
        "Detects the language of your text, then translates it with Hugging Face models."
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
    gr.Examples(
        examples=[
            ["Good morning, how are you today?", AUTO_LABEL, "Urdu"],
            ["Wo ist der nächste Bahnhof?", AUTO_LABEL, "English"],
            ["The library is open from nine to five.", "English", "Arabic"],
        ],
        inputs=[text, source, target],
    )
    button.click(handle_translate, [text, source, target], [translation, status])


if __name__ == "__main__":
    demo.launch()
