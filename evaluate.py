"""
evaluate.py
-----------
Measures how well the agent works, using the 20 questions in data/eval_questions.json.

A question PASSES when:
  - answerable questions: the answer contains every expected keyword, uses at least one citation,
    and a cited passage comes from the expected section.
  - unanswerable questions: the agent says it could not find the answer (it does not guess).

Run:  uv run python evaluate.py
"""

import json                                            # reads the test questions and writes results
from pathlib import Path                               # file paths

from citemind.config import EVAL_FILE, PROJECT_DIR, SAMPLE_DOC   # file locations from config.py
from citemind.graph import build_graph                 # the agent under test
from citemind.ingest import build_chunks               # turns the handbook into chunks
from citemind.prompts import NO_ANSWER_TEXT            # the exact refusal text the agent uses
from citemind.rag_utils import cited_numbers           # finds [n] citations in an answer
from citemind.vectorstore import build_vectorstore, get_embeddings   # builds the search index


def passed(item: dict, state: dict) -> bool:
    """Decide whether one answer is correct, using the rules in the module docstring."""
    answer = state["answer"]
    if not item["answerable"]:                          # the right behaviour here is to refuse
        return answer == NO_ANSWER_TEXT
    keywords_ok = all(k.lower() in answer.lower() for k in item["expected_keywords"])
    cited = cited_numbers(answer)                       # which passage numbers the answer cites
    cited_locations = [s["location"] for s in state["sources"] if s["n"] in cited]
    section_ok = any(item["expected_section"].lower() in loc.lower() for loc in cited_locations)
    return keywords_ok and bool(cited) and section_ok


def main() -> None:
    print("Indexing the sample handbook...")
    store = build_vectorstore(build_chunks(SAMPLE_DOC.name, SAMPLE_DOC.read_bytes()), get_embeddings())
    graph = build_graph(store)                          # build the agent once, reuse it for every question
    questions = json.loads(Path(EVAL_FILE).read_text(encoding="utf-8"))

    results, score = [], 0
    for item in questions:
        state = graph.invoke({
            "question": item["question"],
            "original_question": item["question"],
            "rewrites": 0,
            "trace": [],
        })
        ok = passed(item, state)
        score += ok
        results.append({"id": item["id"], "question": item["question"], "passed": ok,
                        "rewrites": state.get("rewrites", 0), "answer": state["answer"]})
        print(f"{'PASS' if ok else 'FAIL'}  #{item['id']:>2}  rewrites={state.get('rewrites', 0)}  {item['question']}")

    print(f"\nScore: {score}/{len(questions)} ({100 * score / len(questions):.0f}%)")
    report_dir = PROJECT_DIR / "reports"
    report_dir.mkdir(exist_ok=True)                     # save the full results for your README or resume
    (report_dir / "eval_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Full results saved to {report_dir / 'eval_results.json'}")


if __name__ == "__main__":
    main()
