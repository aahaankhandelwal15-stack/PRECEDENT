"""Deterministic numeric checks between generated text and source text (FR-4.2)."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Dict, List, Set, Tuple

# (value, is_percentage)
NumberKey = Tuple[Decimal, bool]

_SCALES = {
    "k": 10**3, "thousand": 10**3,
    "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
    "million": 10**6, "mn": 10**6,
    "crore": 10**7, "crores": 10**7, "cr": 10**7,
    "billion": 10**9, "bn": 10**9,
}
_NUMBER = re.compile(
    r"(?<![\w.])(\d+(?:,\d+)*(?:\.\d+)?)"
    r"(?:\s*(%|per\s?cent\b|" + "|".join(sorted(_SCALES, key=len, reverse=True)) + r")(?!\w))?",
    re.IGNORECASE,
)
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)

# Words that let a source like "one year" or "23 October" support "1 year" or "2026-10-23".
_WORD_VALUES: Dict[str, int] = {
    w: i for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_WORD_VALUES.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90})
_WORD_VALUES.update({
    m: i for i, m in enumerate(
        "january february march april may june july august september october november "
        "december".split(), 1
    )
})


def extract_numbers(text: str) -> List[Tuple[str, NumberKey]]:
    """Return (text as written, normalized value) for each digit-based number."""
    found = []
    for match in _NUMBER.finditer(_LIST_MARKER.sub("", text or "")):
        digits, unit = match.group(1), re.sub(r"\s", "", (match.group(2) or "").lower())
        value = Decimal(digits.replace(",", "")) * _SCALES.get(unit, 1)
        found.append((match.group(0).strip(), (value, unit in ("%", "percent"))))
    return found


def source_number_keys(text: str) -> Set[NumberKey]:
    """Normalized numbers a source text supports, including number words and month names."""
    keys = {key for _, key in extract_numbers(text)}
    for word in re.findall(r"[a-z]+", (text or "").lower()):
        if word in _WORD_VALUES:
            keys.add((Decimal(_WORD_VALUES[word]), False))
    return keys


def find_unsupported_numbers(text: str, source: str) -> List[str]:
    """Numbers in text that do not appear in source."""
    supported = source_number_keys(source)
    return [raw for raw, key in extract_numbers(text) if key not in supported]
