"""
llm.py
------
Creates the chat model (Groq). Kept in its own file so the model can be swapped in one place.
"""

import os                                       # reads the API key from the environment

from citemind.config import GROQ_MODEL, PROJECT_DIR   # model name and project folder from config.py


def get_llm():
    """Return a Groq chat model. Stops with a clear message if the API key is missing."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()    # empty or missing key counts as missing
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Create a file named exactly .env in "
            f"{PROJECT_DIR} containing the line GROQ_API_KEY=your_key, then restart the app."
        )
    from langchain_groq import ChatGroq            # imported here so tests without Groq still run
    return ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key)   # temperature 0 = consistent answers
