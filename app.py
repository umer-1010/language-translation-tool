"""Streamlit user interface. All decisions are made in the scd package."""

import asyncio
import html

import streamlit as st

from scd.models import download_fraction
from scd.phrasebook import examples
from scd.rules import LANGUAGES, MAX_CHARS, TranslationError
from scd.service import AUTO, quick_draft, translate_text

STYLE = """<style>
@import url("https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu");
textarea { font-size: 1.25rem !important; }
.result { font-size: 1.6rem; line-height: 1.8; padding: 0.5rem 1rem;
          border: 2px solid #888; border-radius: 0.5rem; }
.result:lang(ur) { font-family: "Noto Nastaliq Urdu", serif;
                   font-size: 2rem; line-height: 2.6; }
</style>"""


async def translate_with_progress(text, source, target, accurate):
    """Translate, showing how much of the model has loaded while waiting."""
    task = asyncio.ensure_future(translate_text(text, source, target, accurate))
    bar = st.progress(0.0, text="Working...")
    while not task.done():
        fraction = download_fraction()
        if fraction is None:
            bar.progress(0.0, text="Working...")
        else:
            note = "Basic sentences still work meanwhile."
            bar.progress(fraction, text=f"Loading: {fraction:.0%}. {note}")
        await asyncio.sleep(0.3)
    bar.empty()
    return task.result()


def show_translation(translation, target):
    """Show large text, right to left where the language needs it."""
    code = LANGUAGES[target][0]
    direction = "rtl" if code in ("ur", "ar") else "ltr"
    st.write("Translation")
    st.html(
        f'<div class="result" lang="{code}" dir="{direction}">'
        f"{html.escape(translation)}</div>"
    )


st.set_page_config(page_title="Language Translation Tool")
st.html(STYLE)
st.title("Language Translation Tool")
st.write("Detects the language of your text and translates it in your browser.")
st.info(
    "Basic sentences are answered at once. Other sentences download a model "
    "of about 150 MB the first time, then it is loaded from your browser. "
    "While you wait, short text (up to 50 characters) gets a quick draft."
)
if download_fraction() is not None:
    st.caption(
        f"A model is downloading: {download_fraction():.0%}. "
        "Basic sentences work now."
    )
with st.expander("What is answered at once, without a download"):
    st.write(
        "These phrases, names, animals, fruits and places in all languages, "
        "and sentences such as My name is ..., This is ..., I like ..., "
        "Where is ...? and I live in ..."
    )
    st.write(" · ".join(examples()))

names = list(LANGUAGES)
left, right = st.columns(2)
source = left.selectbox("From", [AUTO] + names)
target = right.selectbox("To", names, index=names.index("Urdu"))
text = st.text_area(f"Text (up to {MAX_CHARS} characters)", height=160)
accurate = st.checkbox("Use the built-in phrasebook and name check", value=True)

if st.button("Translate", type="primary"):
    draft_box = st.empty()
    try:
        draft = accurate and quick_draft(text, source, target)
        if draft:
            with draft_box.container():
                show_translation(draft[0], target)
                st.warning(draft[1])
        translation, message = await translate_with_progress(
            text, source, target, accurate
        )
        draft_box.empty()
        show_translation(translation, target)
        st.success(message)
    except TranslationError as error:
        st.warning(str(error))
