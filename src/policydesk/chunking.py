"""Pure chunking functions (no I/O): fixed character windows and Markdown heading-aware sections."""

import re
from dataclasses import dataclass

from policydesk.models import ChunkingMode

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
SECTION_MAX_CHARS = 255  # width of chunks.section


def clip_label(label: str, max_chars: int = SECTION_MAX_CHARS) -> str:
    """Clip a heading path or title to its column width so long headings can't fail ingestion."""
    cleaned = label.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


@dataclass(frozen=True)
class ChunkDraft:
    chunking_mode: ChunkingMode
    chunk_index: int
    section: str
    content: str


def _split_window(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into overlapping windows, preferring whitespace boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    step = max(1, max_chars - overlap)
    parts: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start + step // 2, end)
            if boundary > start:
                end = boundary
        piece = cleaned[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return parts


def chunk_fixed(
    text: str, *, max_chars: int = 800, overlap: int = 150, default_section: str = "Document"
) -> list[ChunkDraft]:
    """Naive fixed-size overlapping character chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")
    pieces = _split_window(text, max_chars, overlap)
    return [
        ChunkDraft(
            chunking_mode=ChunkingMode.FIXED,
            chunk_index=idx,
            section=clip_label(default_section),
            content=piece,
        )
        for idx, piece in enumerate(pieces)
    ]


def chunk_by_section(
    text: str, *, max_chars: int = 1000, overlap: int = 120, default_section: str = "General"
) -> list[ChunkDraft]:
    """Split Markdown by heading hierarchy, preserving section titles as metadata."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    sections: list[tuple[str, list[str]]] = []
    heading_stack: dict[int, str] = {}
    current_section = default_section
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_section, [body]))
        buf.clear()

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            flush()
            heading_stack[level] = heading
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]
            current_section = " > ".join(heading_stack[k] for k in sorted(heading_stack))
        else:
            buf.append(line)
    flush()

    drafts: list[ChunkDraft] = []
    idx = 0
    for section_title, blocks in sections:
        section_text = "\n\n".join(blocks)
        for piece in _split_window(section_text, max_chars, overlap):
            drafts.append(
                ChunkDraft(
                    chunking_mode=ChunkingMode.SECTION,
                    chunk_index=idx,
                    section=clip_label(section_title),
                    content=piece,
                )
            )
            idx += 1
    return drafts
