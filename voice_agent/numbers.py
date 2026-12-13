"""Quantities as callers say them: '2', 'two', 'do', 'दो', 'a couple'."""
from __future__ import annotations

from .menu import normalise

_WORDS = {
    # English
    "one": 1, "a": 1, "an": 1, "single": 1, "two": 2, "couple": 2, "a couple": 2, "pair": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "dozen": 12, "a dozen": 12,
    # Romanised Hindi
    "ek": 1, "do": 2, "doh": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "che": 6, "chheh": 6, "saat": 7, "sat": 7, "aath": 8, "aat": 8, "nau": 9, "das": 10,
    # Devanagari
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दस": 10,
}


def parse_quantity(value) -> int | None:
    """Return an int quantity, or None if it can't be read. Accepts ints, digit strings and words."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if not isinstance(value, str):
        return None
    text = normalise(value)
    if text.isdigit():
        return int(text)
    # Devanagari digits
    deva = str.maketrans("०१२३४५६७८९", "0123456789")
    if text.translate(deva).isdigit():
        return int(text.translate(deva))
    return _WORDS.get(text)
