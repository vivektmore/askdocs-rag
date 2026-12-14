"""Unit tests for fixed and section-aware Markdown chunking."""

from __future__ import annotations

import pytest

from policydesk.chunking import SECTION_MAX_CHARS, chunk_by_section, chunk_fixed
from policydesk.models import ChunkingMode


def test_chunk_fixed_empty_returns_empty() -> None:
    assert chunk_fixed("   \n\t ") == []


def test_chunk_fixed_validates_bounds() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_fixed("hello", max_chars=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_fixed("hello", max_chars=100, overlap=100)
    with pytest.raises(ValueError, match="overlap"):
        chunk_fixed("hello", max_chars=100, overlap=-1)


def test_chunk_fixed_splits_with_overlap() -> None:
    text = ("Alpha policy sentence. " * 40).strip()
    chunks = chunk_fixed(text, max_chars=200, overlap=40)
    assert len(chunks) >= 4
    assert all(c.chunking_mode == ChunkingMode.FIXED for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= 200 for c in chunks)
    # Overlap means consecutive chunks share trailing/leading words
    assert chunks[0].content[-20:] in chunks[1].content


def test_chunk_by_section_preserves_heading_hierarchy() -> None:
    md = (
        "# Pet Policy\n\n"
        "General intro text.\n\n"
        "## Allowed Pets\n\n"
        "Up to two pets per apartment.\n\n"
        "### Breed Restrictions\n\n"
        "No restricted breeds allowed.\n\n"
        "## Service Animals\n\n"
        "Exempt from pet rent and deposits.\n"
    )
    chunks = chunk_by_section(md, max_chars=500, overlap=50)
    assert len(chunks) == 4
    assert all(c.chunking_mode == ChunkingMode.SECTION for c in chunks)
    sections = [c.section for c in chunks]
    assert sections == [
        "Pet Policy",
        "Pet Policy > Allowed Pets",
        "Pet Policy > Allowed Pets > Breed Restrictions",
        "Pet Policy > Service Animals",
    ]


def test_chunk_by_section_splits_long_section_and_handles_no_headings() -> None:
    assert chunk_by_section("   ") == []
    plain = chunk_by_section("Plain text without headings.", default_section="Overview")
    assert len(plain) == 1
    assert plain[0].section == "Overview"

    long_md = "# Long Policy\n\n" + ("Detailed clause about lease renewal. " * 50)
    chunks = chunk_by_section(long_md, max_chars=250, overlap=40)
    assert len(chunks) > 3
    assert all(c.section == "Long Policy" for c in chunks)
    assert all(len(c.content) <= 250 for c in chunks)


def test_section_path_truncated_to_column_width() -> None:
    long = "H" * 120
    md = f"# {long}\n\n## {long}\n\n### {long}\n\nBody text for the deep section.\n"
    drafts = chunk_by_section(md)
    assert drafts
    assert all(len(d.section) <= SECTION_MAX_CHARS for d in drafts)
    assert drafts[-1].section.endswith("...")
    fixed = chunk_fixed("Some body text that is long enough.", default_section="T" * 400)
    assert len(fixed[0].section) == SECTION_MAX_CHARS
