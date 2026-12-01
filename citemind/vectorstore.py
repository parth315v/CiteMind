"""
vectorstore.py
--------------
Step 2 of RAG: turn each chunk into an embedding (a list of numbers that captures its meaning)
and store it in Chroma, a vector database, so similar chunks can be found quickly.
"""

import uuid                                 # gives each index its own unique name

from citemind.config import EMBED_MODEL     # embedding model name from config.py


def get_embeddings():
    """Load the local embedding model. The first run downloads it once; later runs reuse it."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},              # runs on any computer, no GPU needed
        encode_kwargs={"normalize_embeddings": True},  # unit-length vectors, so similarity is fair
    )


def build_vectorstore(records: list[dict], embeddings):
    """Embed every chunk and store it in a new in-memory Chroma collection. Returns the store."""
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    documents = [                                    # wrap each chunk with its source metadata
        Document(page_content=r["text"], metadata={"source": r["source"], "location": r["location"]})
        for r in records
    ]
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=f"citemind_{uuid.uuid4().hex[:8]}",   # a fresh index every time documents change
    )
