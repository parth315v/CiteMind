"""
ingest.py
---------
Step 1 of RAG: read documents, split them into overlapping chunks, and keep where each chunk came from.

Supported files: PDF (one unit per page) and Markdown or text (one unit per '## Section').
"""

import io                                      # wraps uploaded bytes so pypdf can read them like a file
import re                                      # finds section headings in text

from pypdf import PdfReader                    # reads PDF pages

from citemind.config import CHUNK_OVERLAP, CHUNK_SIZE   # chunk settings from config.py


def pdf_units(data: bytes) -> list[tuple[str, str]]:
    """Return (location, text) pairs, one per PDF page. Page numbers start at 1."""
    reader = PdfReader(io.BytesIO(data))       # open the PDF from memory
    return [(f"page {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def text_units(text: str) -> list[tuple[str, str]]:
    """Split Markdown or plain text at '## ' headings. Each section becomes one (location, text) unit."""
    units, current_title, current_lines = [], "Introduction", []
    for line in text.splitlines():                       # go through the file line by line
        if line.startswith("# "):                        # skip the document title (a single '#' line)
            continue
        heading = re.match(r"^##\s+(.*)", line)          # does this line start a new section?
        if heading:
            if current_lines:                            # save the section we were collecting
                units.append((current_title, "\n".join(current_lines).strip()))
            current_title, current_lines = heading.group(1).strip(), []
        else:
            current_lines.append(line)
    if current_lines:                                    # save the last section
        units.append((current_title, "\n".join(current_lines).strip()))
    return [(title, body) for title, body in units if body]   # ignore empty sections


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Cut a long text into pieces of about `size` characters, each sharing `overlap` characters with the next."""
    if len(text) <= size:                                # short text stays as one chunk
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        cut = text.rfind(" ", start, end)                # prefer cutting at a space, not mid-word
        if cut > start and end < len(text):
            end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)            # step back so chunks overlap
    return [c for c in chunks if c]


def build_chunks(filename: str, data: bytes) -> list[dict]:
    """
    Turn one uploaded file into chunk records: {"text", "source", "location"}.
    The langchain Document objects are built from these in graph/app code.
    """
    if filename.lower().endswith(".pdf"):
        units = pdf_units(data)
    else:
        units = text_units(data.decode("utf-8", errors="ignore"))
    records = []
    for location, text in units:
        for piece in split_text(text):                   # chunk each page or section separately
            records.append({"text": piece, "source": filename, "location": location})
    return records
