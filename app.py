"""
app.py
------
The CiteMind web page (Streamlit). Upload documents, index them, then chat with the agent.

Run:  uv run streamlit run app.py
"""

import streamlit as st                                      # builds the web page

from citemind.config import SAMPLE_DOC                      # the bundled sample handbook
from citemind.graph import build_graph                      # the LangGraph agent
from citemind.ingest import build_chunks                    # reads and chunks documents
from citemind.vectorstore import build_vectorstore, get_embeddings   # builds the search index

st.set_page_config(page_title="CiteMind", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model (first time only)...")
def load_embeddings():
    """Load the embedding model once and reuse it, so later clicks are fast."""
    return get_embeddings()


def show_sources(sources: list[dict]) -> None:
    """Display the numbered sources under an answer."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} passages)"):
        for s in sources:
            st.markdown(f"**[{s['n']}]** {s['source']}, {s['location']}")


def show_trace(trace: list[str]) -> None:
    """Show each step the agent took, so the reasoning is visible."""
    with st.expander("How the agent got this answer"):
        for step in trace:
            st.write(f"• {step}")


# ----- Sidebar: documents -----
with st.sidebar:
    st.header("1. Documents")
    uploads = st.file_uploader("Upload PDF, Markdown, or text files", type=["pdf", "md", "txt"],
                               accept_multiple_files=True)
    use_sample = st.checkbox("Include the sample Northwind handbook", value=not uploads)
    if st.button("Index documents", type="primary"):
        files = [(u.name, u.getvalue()) for u in uploads or []]     # read each uploaded file's bytes
        if use_sample:
            files.append((SAMPLE_DOC.name, SAMPLE_DOC.read_bytes()))
        if not files:
            st.warning("Choose at least one document.")
        else:
            with st.spinner("Chunking and embedding your documents..."):
                records = [r for name, data in files for r in build_chunks(name, data)]
                store = build_vectorstore(records, load_embeddings())
            st.session_state.graph = build_graph(store)              # a fresh agent for the new index
            st.session_state.messages = []                           # start a new conversation
            st.success(f"Indexed {len(records)} chunks from {len(files)} file(s).")

# ----- Main area: chat -----
st.title("📚 CiteMind")
st.caption("Ask a question. Answers come only from your documents, with citations.")

if "graph" not in st.session_state:                              # nothing indexed yet
    st.info("Index a document in the sidebar to start chatting.")
    st.stop()                                                    # stop here, the chat is not ready

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:                           # redraw the earlier conversation
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg.get("sources", []))
            show_trace(msg.get("trace", []))

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching, grading, and writing..."):
            state = st.session_state.graph.invoke({              # run the agent on this question
                "question": question,
                "original_question": question,
                "rewrites": 0,
                "trace": [],
            })
        st.markdown(state["answer"])
        show_sources(state["sources"])
        show_trace(state["trace"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": state["answer"],
        "sources": state["sources"],
        "trace": state["trace"],
    })
