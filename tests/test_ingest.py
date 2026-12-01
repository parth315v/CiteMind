"""
tests/test_ingest.py
--------------------
Tests for reading and chunking documents. No model or network needed.
"""

from citemind.ingest import build_chunks, split_text, text_units

SAMPLE_MD = b"""# Title

## Working hours
Core hours are 10:00 to 16:00.

## Empty section

## Leave
Employees get 22 days.
"""


def test_text_units_splits_on_section_headings():
    """Each '## ' heading starts a new unit, and empty sections are dropped."""
    units = text_units(SAMPLE_MD.decode())
    titles = [title for title, _ in units]
    assert titles == ["Working hours", "Leave"]
    assert "Core hours are 10:00 to 16:00." in units[0][1]


def test_split_text_keeps_short_text_whole():
    """Text shorter than the chunk size stays as one chunk."""
    assert split_text("short text", size=100, overlap=10) == ["short text"]


def test_split_text_overlaps_neighbouring_chunks():
    """Each chunk starts with some text from the end of the previous chunk, so sentences are not lost."""
    text = " ".join(f"word{i}" for i in range(200))       # 200 words, long enough for several chunks
    chunks = split_text(text, size=120, overlap=30)
    assert len(chunks) > 2
    for before, after in zip(chunks, chunks[1:]):
        shared = before[-30:].split()[-1]                 # the last word of the previous chunk's tail
        assert shared in after, (before, after)


def test_split_text_never_exceeds_chunk_size():
    """Every chunk is at most the requested size."""
    text = "lorem ipsum dolor sit amet " * 100
    assert all(len(c) <= 120 for c in split_text(text, size=120, overlap=20))


def test_build_chunks_keeps_source_and_location():
    """Every chunk remembers its file name and section, which the citations need."""
    records = build_chunks("handbook.md", SAMPLE_MD)
    assert {r["source"] for r in records} == {"handbook.md"}
    assert {r["location"] for r in records} == {"Working hours", "Leave"}
    assert all(r["text"] for r in records)
