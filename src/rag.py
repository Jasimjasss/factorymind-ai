"""Simple retrieval for the FactoryMind manual assistant.

RAG means Retrieval-Augmented Generation: first retrieve the relevant
part of a document, then answer from that part instead of guessing.
This local version retrieves by keyword overlap and returns the manual
section with its heading as the source, so it works without any API key.
"""

import re
from pathlib import Path

STOP_WORDS = {
    "the", "a", "an", "is", "are", "what", "how", "why", "when",
    "should", "i", "we", "to", "of", "in", "on", "and", "or",
}


def load_sections(manual_path: str | Path) -> list[dict]:
    """Split a Markdown manual into sections by its ## headings."""
    text = Path(manual_path).read_text(encoding="utf-8")
    sections = []
    heading = "Introduction"
    body_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            if body_lines:
                sections.append({"heading": heading, "body": "\n".join(body_lines).strip()})
            heading = line[3:].strip()
            body_lines = []
        elif not line.startswith("# "):
            body_lines.append(line)

    if body_lines:
        sections.append({"heading": heading, "body": "\n".join(body_lines).strip()})
    return [s for s in sections if s["body"]]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP_WORDS}


def answer(question: str, manual_path: str | Path) -> dict:
    """Return the manual section that best matches the question."""
    question_words = _words(question)
    best = None
    best_score = 0

    for section in load_sections(manual_path):
        # Heading matches count triple: the heading names the topic.
        score = 3 * len(question_words & _words(section["heading"]))
        score += len(question_words & _words(section["body"]))
        if score > best_score:
            best, best_score = section, score

    if best is None:
        return {
            "answer": "I could not find this in the manual. Please ask a maintenance engineer.",
            "source": None,
        }
    return {"answer": best["body"], "source": best["heading"]}
