"""Registry of the languages the tool supports.

Each entry links three naming schemes:

* the ISO 639-1 code used inside the application and by the detector model,
* the display name shown in the user interface,
* the FLORES-200 code that the NLLB translation model expects.

Invariants:
    * ``SUPPORTED_LANGUAGES`` is never mutated after import.
    * Codes, names and NLLB codes are unique.
    * Every code is a language the detector model can output.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from scd.errors import SameLanguageError, UnsupportedLanguageError

AUTO = "auto"


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    nllb_code: str


_LANGUAGES: Tuple[Language, ...] = (
    Language("en", "English", "eng_Latn"),
    Language("ur", "Urdu", "urd_Arab"),
    Language("hi", "Hindi", "hin_Deva"),
    Language("ar", "Arabic", "arb_Arab"),
    Language("de", "German", "deu_Latn"),
    Language("fr", "French", "fra_Latn"),
    Language("es", "Spanish", "spa_Latn"),
    Language("it", "Italian", "ita_Latn"),
    Language("pt", "Portuguese", "por_Latn"),
    Language("nl", "Dutch", "nld_Latn"),
    Language("ru", "Russian", "rus_Cyrl"),
    Language("tr", "Turkish", "tur_Latn"),
    Language("zh", "Chinese (Simplified)", "zho_Hans"),
    Language("ja", "Japanese", "jpn_Jpan"),
)

SUPPORTED_LANGUAGES: Dict[str, Language] = {lang.code: lang for lang in _LANGUAGES}


def is_supported(code: str) -> bool:
    """Return True when ``code`` is a supported language code.

    Precondition: none (any value is accepted).
    Postcondition: returns a bool and never raises.
    """
    return isinstance(code, str) and code.strip().lower() in SUPPORTED_LANGUAGES


def get_language(code: str) -> Language:
    """Look up a language by its ISO 639-1 code.

    Precondition: ``code`` is a string; case and surrounding spaces are ignored.
    Postcondition: returns the matching ``Language``.
    Raises: ``UnsupportedLanguageError`` when the code is not registered.
    """
    if isinstance(code, str):
        key = code.strip().lower()
        if key in SUPPORTED_LANGUAGES:
            return SUPPORTED_LANGUAGES[key]
    supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
    raise UnsupportedLanguageError(
        f"Language {code!r} is not supported. Supported codes: {supported}."
    )


def language_from_name(name: str) -> Language:
    """Look up a language by its display name (used by the interface drop-downs).

    Precondition: ``name`` is a display name such as ``"Urdu"``.
    Postcondition: returns the matching ``Language``.
    Raises: ``UnsupportedLanguageError`` when no language has that name.
    """
    if isinstance(name, str):
        for lang in _LANGUAGES:
            if lang.name.lower() == name.strip().lower():
                return lang
    raise UnsupportedLanguageError(f"Language {name!r} is not supported.")


def ensure_different(source: Language, target: Language) -> None:
    """Check that two languages differ.

    Precondition: both arguments are ``Language`` objects.
    Postcondition: returns ``None`` when ``source != target``.
    Raises: ``SameLanguageError`` when they are equal.
    """
    if source.code == target.code:
        raise SameLanguageError(
            f"The text is already in {target.name}. Choose a different target language."
        )


def language_names() -> List[str]:
    """Return the display names in registry order, for populating drop-downs."""
    return [lang.name for lang in _LANGUAGES]
