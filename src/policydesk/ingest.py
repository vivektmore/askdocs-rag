"""Document parsing (Markdown & PDF) and idempotent content-hash ingestion."""

import hashlib
import io
import re
from datetime import datetime
from pathlib import Path

from pypdf import PasswordType, PdfReader
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from policydesk.chunking import chunk_by_section, chunk_fixed, clip_label
from policydesk.db import Chunk, Document
from policydesk.errors import ConflictError, NotFoundError, ValidationError
from policydesk.models import ChunkingMode, DocumentOut, IngestResult
from policydesk.providers import Embedder

_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
# documents.source_id is VARCHAR(128); one slug rule for the API and the CLI.
SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,127}$")


def sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def extract_title(content: str, fallback: str) -> str:
    match = _TITLE_RE.search(content)
    return match.group(1).strip() if match else fallback


def extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract text page-by-page from a text-based PDF; reject scanned/empty PDFs."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValidationError("uploaded file is not a valid PDF") from exc
    # PDFs with only an owner password ("restrict editing") open with an empty user password.
    if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
        raise ValidationError("password-protected PDFs are not supported")
    pages: list[str] = []
    try:
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"## Page {idx}\n\n{text}")
    except Exception as exc:
        # pypdf raises many types on damaged page trees/streams; all mean "can't read it".
        raise ValidationError("uploaded PDF could not be read (damaged or unsupported)") from exc
    combined = "\n\n".join(pages).strip()
    if not combined:
        raise ValidationError(
            "PDF contains no extractable text (scanned/image-only PDFs are not supported)"
        )
    return combined


def ingest_document(
    session: Session,
    embedder: Embedder,
    *,
    source_id: str,
    title: str,
    content: str,
    content_type: str,
    now: datetime,
) -> IngestResult:
    """Idempotently ingest a document for both fixed and section chunking modes."""
    cleaned = content.strip()
    if not cleaned:
        raise ValidationError("document content cannot be empty")
    title = clip_label(title) or source_id
    digest = sha256_text(cleaned)
    existing = session.scalars(
        select(Document).where(Document.source_id == source_id)
    ).one_or_none()

    if existing is not None and existing.content_sha256 == digest:
        fixed_n, section_n = _chunk_counts(session, existing.id)
        return IngestResult(
            source_id=source_id,
            status="unchanged",
            fixed_chunks=fixed_n,
            section_chunks=section_n,
        )

    fixed_drafts = chunk_fixed(cleaned, default_section=title)
    section_drafts = chunk_by_section(cleaned, default_section=title)
    all_drafts = fixed_drafts + section_drafts
    embed_res = embedder.embed([d.content for d in all_drafts])

    if existing is None:
        doc = Document(
            source_id=source_id,
            title=title,
            content_sha256=digest,
            content_type=content_type,
            created_at=now,
            updated_at=now,
        )
        session.add(doc)
        try:
            session.flush()
        except IntegrityError as exc:
            # Another request created the same source_id between our SELECT and INSERT.
            raise ConflictError(
                f"document {source_id!r} is being ingested by another request; retry"
            ) from exc
        status = "created"
    else:
        doc = existing
        doc.title = title
        doc.content_sha256 = digest
        doc.content_type = content_type
        doc.updated_at = now
        session.execute(delete(Chunk).where(Chunk.document_id == doc.id))
        status = "updated"

    for draft, vector in zip(all_drafts, embed_res.vectors, strict=True):
        session.add(
            Chunk(
                document_id=doc.id,
                chunking_mode=draft.chunking_mode,
                chunk_index=draft.chunk_index,
                section=draft.section,
                content=draft.content,
                embedding=vector,
                created_at=now,
            )
        )
    session.flush()
    return IngestResult(
        source_id=source_id,
        status=status,
        fixed_chunks=len(fixed_drafts),
        section_chunks=len(section_drafts),
    )


def ingest_directory(
    session: Session, embedder: Embedder, directory: Path, now: datetime
) -> list[IngestResult]:
    """Ingest all Markdown files in a directory in sorted order."""
    results: list[IngestResult] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = extract_title(text, fallback=path.stem)
        results.append(
            ingest_document(
                session,
                embedder,
                source_id=path.stem,
                title=title,
                content=text,
                content_type="text/markdown",
                now=now,
            )
        )
    return results


def list_documents(session: Session) -> list[DocumentOut]:
    docs = session.scalars(select(Document).order_by(Document.source_id)).all()
    counts_rows = session.execute(
        select(Chunk.document_id, Chunk.chunking_mode, func.count()).group_by(
            Chunk.document_id, Chunk.chunking_mode
        )
    ).all()
    counts: dict[tuple[int, ChunkingMode], int] = {
        (doc_id, mode): int(n) for doc_id, mode, n in counts_rows
    }
    return [
        DocumentOut(
            source_id=d.source_id,
            title=d.title,
            content_type=d.content_type,
            fixed_chunks=counts.get((d.id, ChunkingMode.FIXED), 0),
            section_chunks=counts.get((d.id, ChunkingMode.SECTION), 0),
            updated_at=d.updated_at,
        )
        for d in docs
    ]


def delete_document(session: Session, source_id: str) -> None:
    doc = session.scalars(select(Document).where(Document.source_id == source_id)).one_or_none()
    if doc is None:
        raise NotFoundError(f"Document '{source_id}' not found.")
    session.delete(doc)
    session.flush()


def _chunk_counts(session: Session, document_id: int) -> tuple[int, int]:
    rows = session.execute(
        select(Chunk.chunking_mode, func.count())
        .where(Chunk.document_id == document_id)
        .group_by(Chunk.chunking_mode)
    ).all()
    by_mode = {mode: int(n) for mode, n in rows}
    return by_mode.get(ChunkingMode.FIXED, 0), by_mode.get(ChunkingMode.SECTION, 0)
