# CiteMind

An agentic RAG assistant. You upload documents, ask a question, and CiteMind answers **only from those documents**, cites the exact section it used, and shows the steps it took to get there. If the documents don't contain the answer, it says so instead of guessing.

What makes it different from a simple "chat with your PDF" app:

- **An agent, not a single call.** A LangGraph state machine grades the search results, rewrites weak queries, and decides when to stop.
- **Citations you can check.** Every answer lists the file and section (or PDF page) behind each claim.
- **Honest refusals.** When the documents don't support an answer, the agent says so.
- **Measured quality.** A 20-question test set reports the score and saves the results, so you know how well it works.
- **Visible reasoning.** A panel shows each step: the search, the grade, any rewrites, and the final answer.

## How it works

```mermaid
flowchart TD
    S([Question]) --> R[retrieve<br/>search the vector store]
    R --> G{grade_documents<br/>do the passages answer it?}
    G -- relevant --> A[generate<br/>answer with numbered citations]
    G -- not relevant, retries left --> W[rewrite_query<br/>better search wording]
    W --> R
    G -- not relevant, no retries --> N[no_answer<br/>say it was not found]
    A --> E([Answer + sources])
    N --> E
```

Two stages happen before any question is asked:

```
Document (PDF or Markdown)
  -> chunk (about 800 characters, 120 shared with the next chunk)
  -> embed each chunk (local model turns text into a vector of numbers)
  -> store vectors in Chroma (a vector database)
```

## Concepts you will see in the code

| Concept | What it means | Where |
|---|---|---|
| **Chunking** | Splitting long documents into pieces small enough to search and to fit in the prompt | `ingest.py` (`split_text`) |
| **Overlap** | Neighbouring chunks share some text, so a sentence cut at a boundary is still found | `ingest.py` |
| **Metadata** | Each chunk remembers its file and section (or page) for citations | `ingest.py`, `vectorstore.py` |
| **Embeddings** | A model turns text into a vector; similar meanings give nearby vectors | `vectorstore.py` (`get_embeddings`) |
| **Vector store** | A database that finds the nearest vectors quickly | `vectorstore.py` (Chroma) |
| **Retrieval** | Searching for the top-k most similar chunks to the question | `graph.py` (`retrieve`) |
| **Agent state** | One shared record the steps read and update | `graph.py` (`GraphState`) |
| **Conditional edge** | A decision that picks the next step from the current state | `graph.py` + `rag_utils.py` (`route_after_grade`) |
| **Loop** | The graph goes back to an earlier step (rewrite, then search again) | `graph.py` (`rewrite_query -> retrieve`) |
| **Grading** | The model checks whether retrieved passages are relevant before answering | `graph.py` (`grade_documents`) |
| **Query rewriting** | A better search query is written when the first search fails | `graph.py` (`rewrite_query`) |
| **Grounding and citations** | The answer must use the numbered passages and cite them | `prompts.py`, `rag_utils.py` |
| **Refusal** | The agent declines to answer when retries run out | `graph.py` (`no_answer`) |
| **Evaluation** | A fixed test set with pass rules measures accuracy | `evaluate.py`, `data/eval_questions.json` |
| **Fake models in tests** | Tests replace the model with scripted replies, so the agent logic is tested without an API | `tests/test_graph.py` |

## Project structure

```
CiteMind/
├── app.py                  # Streamlit web page (upload, index, chat)
├── evaluate.py             # runs the 20-question test set
├── citemind/
│   ├── config.py           # all settings: models, chunk size, retries
│   ├── ingest.py           # read PDF/Markdown, split into chunks with metadata
│   ├── vectorstore.py      # embeddings + Chroma index
│   ├── llm.py              # Groq chat model
│   ├── prompts.py          # every instruction sent to the model
│   ├── rag_utils.py        # pure helpers: grade parsing, routing, citations
│   ├── graph.py            # the LangGraph agent
├── data/
│   ├── northwind_handbook.md   # sample company handbook (original, fictional)
│   ├── northwind_handbook_sample.pdf   # the same handbook as a 5-page PDF, for uploading
│   └── eval_questions.json     # 20 questions: 18 answerable, 2 unanswerable
├── tests/                  # automated tests
├── pyproject.toml          # packages
└── .env.example            # template for your API key
```

## Run it (step by step)

You need Python 3.11 or newer, the `uv` tool, and a free Groq API key.

### Step 1: Get a Groq API key
1. Go to https://console.groq.com and sign up or sign in.
2. Create an API key and copy it.

### Step 2: Install uv (once)
- **Windows (PowerShell):** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- **macOS / Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh`

Close and reopen the terminal, then check with `uv --version`.

### Step 3: Open the project and install packages
```bash
cd CiteMind
uv sync
```
The first install is large, because `sentence-transformers` installs PyTorch. It can take several minutes.

### Step 4: Add your key
- **Windows (PowerShell):** `Copy-Item .env.example .env`
- **macOS / Linux:** `cp .env.example .env`

Open `.env` and replace `your_groq_key_here` with your key. Keep the file named exactly `.env`.

### Step 5: Run the tests
```bash
uv run pytest
```
All tests should pass. They don't need your Groq key, because the agent tests use a fake model.

### Step 6: Run the evaluation
```bash
uv run python evaluate.py
```
The first run downloads the embedding model (about 130 MB). The script prints PASS or FAIL for each of the 20 questions and a final score. The full results are saved to `reports/eval_results.json`.

### Step 7: Start the web app
```bash
uv run streamlit run app.py
```
Open http://localhost:8501 in your browser.

1. In the sidebar, upload `data/northwind_handbook_sample.pdf` (a 5-page sample PDF), or upload your own PDF, Markdown, or text files. To use the built-in Markdown sample instead, tick "Include the sample Northwind handbook" and leave the upload empty.
2. Click **Index documents** and wait for the success message.
3. Ask a question, for example: *How many days of annual leave do employees get?*
4. Open **Sources** to see the cited sections, and **How the agent got this answer** to see its steps.
5. Try an unanswerable question, such as *Does Northwind provide a company car?*, and check that it declines instead of guessing.

## Settings

Change these in `.env` without touching the code:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Your Groq key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | The chat model. Switch to `qwen/qwen3.6-27b` if you want another option |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | The local embedding model |

Chunk size, overlap, the number of passages retrieved, and the retry limit are in `citemind/config.py`.

## Model notes

- `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were retired by Groq in August 2026. This project doesn't use them.
- The default `openai/gpt-oss-120b` is one of Groq's recommended replacements. Check Groq's current model list before a demo, because model availability changes.
- The embedding model runs on your computer, so the document text never leaves your machine. Only the question and retrieved passages are sent to Groq.

## Results

After running Step 6, record your score here. Only report the numbers you measured.

- Score on the 20-question set: `[your score]`
- Answerable questions passed: `[x of 18]`
- Unanswerable questions refused: `[x of 2]`

## Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY` not found | Check that `.env` is in the CiteMind folder and has the right name |
| 404 "model not found" | Set `GROQ_MODEL` in `.env` to a model from Groq's current list |
| 429 "rate limit" | Wait a minute and ask again, or use a smaller test set |
| The first index takes a long time | The embedding model downloads once. Later runs are faster |
| `uv sync` fails on PyTorch | Install the CPU version of PyTorch from pytorch.org, then run `uv sync` again |
| A PDF gives empty answers | The PDF may be scanned images. Use a text-based PDF |

## Known limits

- Scanned PDFs (images without text) are not read. Run OCR first.
- Tables inside PDFs are read as plain text, so their structure can be lost.
- The index lives in memory, so re-index after restarting the app.
- The agent answers only from the documents. It does not browse the web or use other sources.
- Use it for information lookup. Do not rely on it for legal, medical, or financial decisions.

  ##Live Demo: https://citemindai.streamlit.app/
