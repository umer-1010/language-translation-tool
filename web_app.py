"""Streamlit interface for the browser build (stlite on a static host)."""

import streamlit as st

from scd.browser_backends import BrowserLanguageDetector, BrowserTranslator
from scd.languages import language_names
from scd.presenter import AUTO_LABEL, translate_for_ui_async
from scd.service import TranslationService
from scd.validation import MAX_CHARS


@st.cache_resource
def get_service():
    """Create the service once so the models are not loaded on every rerun."""
    return TranslationService(BrowserLanguageDetector(), BrowserTranslator())


st.set_page_config(page_title="Language Translation Tool", layout="wide")
st.title("Language Translation Tool")
st.write(
    "Detects the language of your text, then translates it with Hugging Face "
    "models that run inside your browser."
)
st.info(
    "The first translation in a new direction downloads a small model (about "
    "150 MB). It is then reused, so later requests are much faster."
)

left, right = st.columns(2)
source = left.selectbox("From", [AUTO_LABEL, *language_names()])
target = right.selectbox("To", language_names(), index=language_names().index("Urdu"))
text = st.text_area(
    f"Text (up to {MAX_CHARS} characters)",
    height=160,
    placeholder="Type or paste text here",
)

if st.button("Translate", type="primary"):
    with st.spinner("Working. The first request downloads the models..."):
        response = await translate_for_ui_async(get_service(), text, source, target)
    if response.ok:
        st.subheader("Translation")
        st.text_area("Translation", response.translation, height=160,
                     label_visibility="collapsed")
        st.success(response.status)
    else:
        st.warning(response.status)
