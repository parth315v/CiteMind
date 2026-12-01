"""
config.py
---------
All settings in one place. Change a model or a size here, or in your .env file, without touching the code.
"""

import os                                  # reads environment variables
from pathlib import Path                   # builds paths relative to this project

from dotenv import load_dotenv             # reads the .env file into environment variables

load_dotenv()                              # load GROQ_API_KEY and optional overrides from .env

PROJECT_DIR = Path(__file__).resolve().parent.parent   # the CiteMind folder
SAMPLE_DOC = PROJECT_DIR / "data" / "northwind_handbook.md"   # the bundled sample handbook
EVAL_FILE = PROJECT_DIR / "data" / "eval_questions.json"      # the 20-question test set

# Language model on Groq. llama-3.3-70b-versatile was retired on 16 Aug 2026, so the default is gpt-oss-120b.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Local embedding model (runs on your computer, no API key). Turns text into vectors.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 120     # characters shared between neighbouring chunks, so sentences are not cut off
TOP_K = 4               # number of chunks retrieved per search
MAX_REWRITES = 2        # how many times the agent may rewrite a weak question before giving up
