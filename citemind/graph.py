"""
graph.py
--------
The agent. A LangGraph state machine that decides how to answer, step by step.

Flow:
  START -> retrieve -> grade_documents --relevant--> generate -> END
                          |
                          +--not relevant, retries left--> rewrite_query -> retrieve (loop)
                          |
                          +--not relevant, no retries--> no_answer -> END
"""

from operator import add                       # 'add' appends new trace messages instead of replacing them
from typing import Annotated, TypedDict        # used to describe the shared state

from langchain_core.documents import Document  # the standard container for a chunk and its metadata
from langgraph.graph import END, START, StateGraph   # graph building blocks from LangGraph

from citemind.config import TOP_K             # how many chunks to retrieve per search
from citemind.llm import get_llm              # the Groq model (replaced by a fake one in tests)
from citemind.prompts import ANSWER_PROMPT, GRADE_PROMPT, NO_ANSWER_TEXT, REWRITE_PROMPT
from citemind.rag_utils import build_sources, format_context, parse_yes_no, route_after_grade


class GraphState(TypedDict):
    """The shared notebook. Every node reads it and returns only the fields it changes."""
    question: str                  # the current search query (can be rewritten)
    original_question: str         # what the user asked; the final answer is written for this
    documents: list[Document]      # chunks found by the latest search
    grade: str                     # 'relevant' or 'irrelevant'
    rewrites: int                  # how many times the query has been rewritten
    answer: str                    # the final answer text
    sources: list[dict]            # numbered sources shown under the answer
    trace: Annotated[list[str], add]   # steps for the 'How the agent got this answer' panel


def build_graph(vectorstore, llm=None):
    """
    Create and compile the agent for one vector store.
    Pass a fake llm in tests. Leave it out to use the real Groq model.
    """
    llm = llm or get_llm()                     # real model unless a test passed its own

    def retrieve(state: GraphState) -> dict:
        """Search the vector store for chunks similar to the current question."""
        docs = vectorstore.similarity_search(state["question"], k=TOP_K)
        return {
            "documents": docs,
            "trace": [f"Searched for '{state['question']}' and found {len(docs)} passages"],
        }

    def grade_documents(state: GraphState) -> dict:
        """Ask the model whether the retrieved passages can answer the question."""
        prompt = GRADE_PROMPT.format(question=state["question"], context=format_context(state["documents"]))
        grade = parse_yes_no(llm.invoke(prompt).content)    # turn the reply into 'relevant' or 'irrelevant'
        return {"grade": grade, "trace": [f"Grader decided: {grade}"]}

    def rewrite_query(state: GraphState) -> dict:
        """Ask the model for a better search query. The graph then loops back to retrieve."""
        new_question = llm.invoke(REWRITE_PROMPT.format(question=state["question"])).content.strip()
        rewrites = state.get("rewrites", 0) + 1
        return {
            "question": new_question,
            "rewrites": rewrites,
            "trace": [f"Rewrote the query (attempt {rewrites}) to: '{new_question}'"],
        }

    def generate(state: GraphState) -> dict:
        """Write the answer from the passages, with citation numbers."""
        prompt = ANSWER_PROMPT.format(
            context=format_context(state["documents"]),
            question=state["original_question"],       # answer the user's original wording
        )
        answer = llm.invoke(prompt).content.strip()
        return {
            "answer": answer,
            "sources": build_sources(state["documents"]),
            "trace": ["Wrote the answer from the relevant passages"],
        }

    def no_answer(state: GraphState) -> dict:
        """Be honest when the documents do not contain the answer."""
        return {
            "answer": NO_ANSWER_TEXT,
            "sources": [],
            "trace": ["No relevant passages after all retries, so the agent declined to guess"],
        }

    builder = StateGraph(GraphState)            # the graph uses our state definition
    builder.add_node("retrieve", retrieve)      # register each step as a node
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate", generate)
    builder.add_node("no_answer", no_answer)

    builder.add_edge(START, "retrieve")         # always start by searching
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(              # the decision point: route_after_grade picks the branch
        "grade_documents",
        route_after_grade,
        {"generate": "generate", "rewrite_query": "rewrite_query", "no_answer": "no_answer"},
    )
    builder.add_edge("rewrite_query", "retrieve")   # the loop: rewrite, then search again
    builder.add_edge("generate", END)
    builder.add_edge("no_answer", END)
    return builder.compile()                    # turn the blueprint into a runnable graph
