"""Prompt templates and the constrained-output parser.

Each request asks for exactly one label from a fixed set. The parser accepts
small formatting differences ("Male.", "Age group: 23-27") but returns None for
anything it can't map to exactly one label, so invalid answers are counted
rather than guessed.
"""

import re

LABELS = {
    "age": ["13-17", "23-27", "33+"],
    "gender": ["female", "male"],
}

SYSTEM = ("You are an expert in author profiling. You infer facts about a writer "
          "from their writing style and content alone.")

TASK_TEXT = {
    "age": ("The text below is an excerpt from one person's blog, written in 2004. "
            "The blogger belongs to exactly one of these age groups: 13-17, 23-27, or 33+ "
            "(33 to 48). There are no bloggers aged 18-22 or 28-32.\n"
            "Answer with only the age group label: 13-17, 23-27, or 33+."),
    "gender": ("The text below is an excerpt from one person's blog, written in 2004. "
               "The blogger self-reported their gender as female or male.\n"
               "Answer with only one word: female or male."),
}


def _user_message(task: str, text: str) -> str:
    return f"{TASK_TEXT[task]}\n\nBlog excerpt:\n\"\"\"\n{text}\n\"\"\""


def build_messages(task: str, text: str, fewshot: list[dict] | None = None) -> list[dict]:
    """Chat messages for one blogger.

    Zero-shot: system + one user turn. Five-shot: each labelled training
    excerpt is shown as a previous user turn with the correct answer as the
    assistant reply, then the real question.
    """
    messages = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot or []:
        messages.append({"role": "user", "content": _user_message(task, ex["excerpt"])})
        messages.append({"role": "assistant", "content": ex["label"]})
    messages.append({"role": "user", "content": _user_message(task, text)})
    return messages


_AGE_PATTERNS = {
    "13-17": re.compile(r"\b13\s*[-–to]+\s*17\b"),
    "23-27": re.compile(r"\b23\s*[-–to]+\s*27\b"),
    "33+": re.compile(r"\b33\s*(\+|[-–to]+\s*48\b|and\s+(over|older|up)\b)"),
}
_GENDER_PATTERNS = {
    "female": re.compile(r"\b(female|woman|women)\b"),
    "male": re.compile(r"\b(male|man|men)\b"),
}


def parse_label(task: str, output: str | None) -> str | None:
    """Map a raw model reply to one label, or None if it isn't exactly one."""
    if not output:
        return None
    text = output.strip().lower()
    patterns = _AGE_PATTERNS if task == "age" else _GENDER_PATTERNS
    hits = [label for label, pat in patterns.items() if pat.search(text)]
    return hits[0] if len(hits) == 1 else None
