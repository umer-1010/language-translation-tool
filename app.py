"""Streamlit user interface. All decisions are made in the scd package."""

import streamlit as st

from scd.rules import LANGUAGES, MAX_CHARS, TranslationError
from scd.service import AUTO, translate_text

st.set_page_config(page_title="Language Translation Tool", layout="wide")
st.title("Language Translation Tool")
st.write("Detects the language of your text and translates it in your browser.")
st.info("The first use of a language direction downloads about 150 MB.")

names = list(LANGUAGES)
left, right = st.columns(2)
source = left.selectbox("From", [AUTO] + names)
target = right.selectbox("To", names, index=names.index("Urdu"))
text = st.text_area(f"Text (up to {MAX_CHARS} characters)", height=160)

if st.button("Translate", type="primary"):
    try:
        with st.spinner("Working..."):
            translation, message = await translate_text(text, source, target)
        st.text_area("Translation", translation, height=160)
        st.success(message)
    except TranslationError as error:
        st.warning(str(error))
