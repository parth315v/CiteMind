"""
rag_utils.py
------------
Small pure functions used by the agent. They do not call any model or network,
so they are easy to test and easy to read.
"""

import re                                     # pattern matching for the yes/no grade

from citemind.config import MAX_REWRITES      # the rewrite limit from config.py


def parse_yes_no(reply_text: str) -> str:
    """Turn the model's yes/no reply into 'relevant' or 'irrelevant'. Anything unclear counts as irrelevant."""
    text = reply_text.strip().lower()                  # ignore case and spaces at the ends
    if re.match(r"^\W*yes\b", text):                   # starts with 'yes' (allowing punctuation first)
        return "relevant"
    return "irrelevant"                                # 'no', empty, or unclear all mean not relevant


def route_after_grade(state: dict) -> str:
    """Decide the next step after grading. This is the agent's decision point."""
    if state["grade"] == "relevant":                   # the passages answer the question
        return "generate"
    if state.get("rewrites", 0) < MAX_REWRITES:        # not relevant, but we can try a better question
        return "rewrite_query"
    return "no_answer"                                 # tried enough times, so say we could not find it


def format_context(documents: list) -> str:
    """Number each passage like [1], [2] so the model can cite it, and so the sources list matches."""
    lines = []
    for number, doc in enumerate(documents, start=1):   # numbering starts at 1 for humans
        meta = doc.metadata                             # file name and location (page or section)
        lines.append(f"[{number}] ({meta.get('source', '?')}, {meta.get('location', '?')})\n{doc.page_content}")
    return "\n\n".join(lines)


def build_sources(documents: list) -> list[dict]:
    """Make the sources list shown under the answer. Its numbers match the passage numbers in format_context."""
    return [
        {"n": number, "source": doc.metadata.get("source", "?"), "location": doc.metadata.get("location", "?")}
        for number, doc in enumerate(documents, start=1)
    ]


def cited_numbers(answer: str) -> set[int]:
    """Find the citation numbers the model used, such as [1] or [3], inside its answer."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
