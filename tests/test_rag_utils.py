"""
tests/test_rag_utils.py
-----------------------
Tests for the pure helper functions. No model, no network, no API key needed.
"""

from types import SimpleNamespace                      # a simple object that looks like a Document

from citemind.rag_utils import build_sources, cited_numbers, format_context, parse_yes_no, route_after_grade


def fake_doc(text, source="handbook.md", location="Annual leave"):
    """Make a stand-in document with the same fields the agent reads."""
    return SimpleNamespace(page_content=text, metadata={"source": source, "location": location})


def test_parse_yes_no_accepts_yes_variants():
    """Any reply that starts with yes means the passages are relevant."""
    for reply in ["yes", "Yes", " yes. ", "Yes, they do"]:
        assert parse_yes_no(reply) == "relevant", reply


def test_parse_yes_no_treats_everything_else_as_irrelevant():
    """No, an empty reply, or an unclear reply all count as not relevant."""
    for reply in ["no", "No.", "", "I am not sure"]:
        assert parse_yes_no(reply) == "irrelevant", reply


def test_route_after_grade_goes_to_generate_when_relevant():
    """Relevant passages go straight to answer writing."""
    assert route_after_grade({"grade": "relevant", "rewrites": 0}) == "generate"


def test_route_after_grade_rewrites_while_retries_remain():
    """Irrelevant passages with retries left trigger a query rewrite."""
    assert route_after_grade({"grade": "irrelevant", "rewrites": 0}) == "rewrite_query"
    assert route_after_grade({"grade": "irrelevant", "rewrites": 1}) == "rewrite_query"


def test_route_after_grade_gives_up_after_max_rewrites():
    """After the maximum number of rewrites, the agent declines to guess."""
    assert route_after_grade({"grade": "irrelevant", "rewrites": 2}) == "no_answer"


def test_format_context_numbers_passages_from_one():
    """Passages are numbered [1], [2] so the model can cite them."""
    text = format_context([fake_doc("first"), fake_doc("second", location="Sick leave")])
    assert text.startswith("[1] (handbook.md, Annual leave)")
    assert "[2] (handbook.md, Sick leave)" in text


def test_build_sources_matches_context_numbers():
    """The sources list uses the same numbers as the passages."""
    sources = build_sources([fake_doc("a"), fake_doc("b", location="Equipment")])
    assert sources == [
        {"n": 1, "source": "handbook.md", "location": "Annual leave"},
        {"n": 2, "source": "handbook.md", "location": "Equipment"},
    ]


def test_cited_numbers_finds_citations():
    """Citation markers like [1] and [3] are read from the answer."""
    assert cited_numbers("Leave is 22 days [1]. Carry-over is 5 days [1][3].") == {1, 3}
    assert cited_numbers("No citations here") == set()
