import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scd.languages import Language  # noqa: E402
from scd.service import TranslationService  # noqa: E402


class FakeDetector:
    def __init__(self, code="en", confidence=0.99, error=None):
        self.code = code
        self.confidence = confidence
        self.error = error
        self.calls = []

    def detect(self, text):
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return self.code, self.confidence


class FakeTranslator:
    def __init__(self, output="translated", error=None):
        self.output = output
        self.error = error
        self.calls = []

    def translate(self, text, source: Language, target: Language):
        self.calls.append((text, source.code, target.code))
        if self.error is not None:
            raise self.error
        return self.output


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def translator():
    return FakeTranslator()


@pytest.fixture
def service(detector, translator):
    return TranslationService(detector, translator)
