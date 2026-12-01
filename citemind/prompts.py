"""
prompts.py
----------
Every instruction sent to the model, in one place. Edit wording here, not inside the agent code.
"""

NO_ANSWER_TEXT = (
    "I could not find this in the documents, so I will not guess. "
    "Try rephrasing your question, or check that the right document is indexed."
)

# Step: grade. Asks the model if the retrieved passages really answer the question.
GRADE_PROMPT = """You are checking search results.

Question: {question}

Passages:
{context}

Do these passages contain the information needed to answer the question?
Reply with only the word yes or no."""

# Step: rewrite. Asks for a better search query when the first search found nothing useful.
REWRITE_PROMPT = """Rewrite the question below so it is more likely to match the wording of a company handbook.
Keep the same meaning. Reply with only the rewritten question.

Question: {question}"""

# Step: generate. Writes the answer and asks for citation numbers.
ANSWER_PROMPT = """Answer the question using ONLY the passages below.
After each fact, cite the passage number you used, like [1] or [2].
If the passages do not contain the answer, reply exactly: I could not find this in the documents.

Passages:
{context}

Question: {question}

Answer:"""
