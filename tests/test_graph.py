"""
tests/test_graph.py
-------------------
Tests the agent's decisions with a FAKE model and a FAKE vector store.
This checks the graph wiring without calling Groq or downloading any model.
Requires langgraph and langchain-core (installed by 'uv sync').
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")                       # skip these tests if LangGraph is not installed
pytest.importorskip("langchain_core")

from langchain_core.documents import Document          # noqa: E402  (import after the skip check)

from citemind.graph import build_graph                 # noqa: E402
from citemind.prompts import NO_ANSWER_TEXT            # noqa: E402


class FakeLLM:
    """Returns pre-written replies in order, so each test controls every decision the model makes."""

    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, prompt):
        return SimpleNamespace(content=self.replies.pop(0))


class FakeStore:
    """Always returns the same passage, so only the agent's decisions change between tests."""

    def similarity_search(self, query, k=4):
        return [Document(page_content="Employees receive 22 days of annual leave.",
                         metadata={"source": "handbook.md", "location": "Annual leave"})]


def run(replies, question="How many leave days?"):
    """Run the agent with the given fake replies and return its final state."""
    graph = build_graph(FakeStore(), llm=FakeLLM(replies))
    return graph.invoke({"question": question, "original_question": question, "rewrites": 0, "trace": []})


def test_relevant_passages_produce_a_cited_answer():
    """Grader says yes on the first try, so the agent answers with a citation and no rewrite."""
    state = run(["yes", "Employees get 22 days [1]."])
    assert state["answer"] == "Employees get 22 days [1]."
    assert state["rewrites"] == 0
    assert state["sources"][0]["location"] == "Annual leave"


def test_weak_results_trigger_a_rewrite_then_succeed():
    """Grader says no once, the query is rewritten, and the second search is graded yes."""
    state = run(["no", "annual leave entitlement days", "yes", "22 days [1]."])
    assert state["rewrites"] == 1
    assert state["answer"] == "22 days [1]."
    assert any("Rewrote the query" in step for step in state["trace"])


def test_agent_declines_after_max_rewrites():
    """If every grade is no, the agent stops after its retries and says it could not find the answer."""
    state = run(["no", "rewrite one", "no", "rewrite two", "no"])
    assert state["answer"] == NO_ANSWER_TEXT
    assert state["sources"] == []
    assert state["rewrites"] == 2
