"""Route a user request to a paper, concept, or honest nearby suggestion."""

import re
from typing import Any


MODERN_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)
LEGACY_ARXIV_ID_RE = re.compile(
    r"^[a-z\-]+(?:\.[a-z\-]+)?/\d{7}(?:v\d+)?$", re.IGNORECASE
)
ARXIV_URL_RE = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf|e-print)/", re.IGNORECASE
)

JUNK_SUGGESTIONS = (
    (("rich", "money", "profit", "invest", "crypto"), "compound interest"),
    (("grade", "cheat", "homework answer"), "gradient descent"),
    (("viral", "famous", "followers"), "overfitting"),
)


def classify_input(value: str) -> dict[str, Any]:
    """Classify input without treating unsupported requests as real concepts."""
    cleaned = value.strip()
    if is_arxiv_input(cleaned):
        return {"kind": "paper", "input": cleaned}
    if is_junk_input(cleaned):
        suggestion = nearest_concept(cleaned)
        return {
            "kind": "junk",
            "input": cleaned,
            "suggestion": suggestion,
            "message": f"I can't promise that, but here's {suggestion}, verified.",
        }
    return {"kind": "concept", "input": cleaned}


def is_arxiv_input(value: str) -> bool:
    """Recognize a bare arXiv ID or standard arxiv.org paper URL."""
    return bool(
        MODERN_ARXIV_ID_RE.fullmatch(value)
        or LEGACY_ARXIV_ID_RE.fullmatch(value)
        or ARXIV_URL_RE.match(value)
    )


def is_junk_input(value: str) -> bool:
    """Keep empty, command-like, and promise-seeking prompts out of the lab flow."""
    normalized = value.casefold()
    if not normalized or len(normalized) > 500:
        return True
    if not any(character.isalpha() for character in normalized):
        return True
    junk_markers = ("make me rich", "guarantee", "hack", "cheat", "do my homework")
    return any(marker in normalized for marker in junk_markers)


def nearest_concept(value: str) -> str:
    """Choose a useful verified-lab direction for rejected input."""
    normalized = value.casefold()
    for keywords, suggestion in JUNK_SUGGESTIONS:
        if any(keyword in normalized for keyword in keywords):
            return suggestion
    return "central limit theorem"
