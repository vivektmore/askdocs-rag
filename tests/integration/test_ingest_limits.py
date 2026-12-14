"""Ingestion edge cases against real Postgres column widths."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from policydesk.chunking import SECTION_MAX_CHARS
from policydesk.config import Settings
from policydesk.db import Engines
from policydesk.ingest import delete_document, ingest_document, list_documents
from policydesk.providers import FakeEmbedder

pytestmark = pytest.mark.postgres


def test_long_title_and_heading_are_clipped_not_rejected(
    pg_container_settings: tuple[Settings, Engine, Engines],
) -> None:
    cfg, _, engines = pg_container_settings
    long_title = "Swanvik " + "very long policy title " * 20
    long_heading = "Section " + "with an extremely long heading " * 12
    content = f"# {long_title}\n\n## {long_heading}\n\nPool passes cost $15 per season."
    assert len(long_title) > SECTION_MAX_CHARS and len(long_heading) > SECTION_MAX_CHARS

    with Session(engines.write) as s, s.begin():
        result = ingest_document(
            s,
            FakeEmbedder(cfg.embedding_dimensions),
            source_id="long-title-doc",
            title=long_title,
            content=content,
            content_type="text/markdown",
            now=datetime(2026, 12, 13, tzinfo=UTC),
        )
    try:
        assert result.status == "created"
        with Session(engines.read) as s:
            doc = next(d for d in list_documents(s) if d.source_id == "long-title-doc")
        assert len(doc.title) <= SECTION_MAX_CHARS
        assert doc.title.endswith("...")
    finally:
        with Session(engines.write) as s, s.begin():
            delete_document(s, "long-title-doc")
