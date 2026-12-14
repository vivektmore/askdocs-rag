"""Real Postgres + pgvector integration tests (migrations, grants, ingestion, hybrid search)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from policydesk.auth import create_api_key, verify_api_key
from policydesk.bootstrap import verify_embedding_dimensions
from policydesk.config import Settings
from policydesk.db import Engines
from policydesk.ingest import delete_document, ingest_directory, ingest_document, list_documents
from policydesk.models import ChunkingMode, Strategy
from policydesk.providers import FakeEmbedder, FakeLLMProvider
from policydesk.rag import answer_question
from policydesk.retrieval import HybridRRFRetriever, VectorRetriever
from policydesk.tracing import Tracer
from tests.conftest import CORPUS_DIR

pytestmark = pytest.mark.postgres


def test_least_privilege_grants_and_append_only_query_log(
    pg_container_settings: tuple[Settings, Engine, Engines],
) -> None:
    cfg, admin_engine, engines = pg_container_settings

    # Dimension mismatch fails fast
    with pytest.raises(SystemExit, match="EMBEDDING_DIMENSIONS"):
        verify_embedding_dimensions(admin_engine, cfg.embedding_dimensions + 1)

    # Read role cannot insert into documents
    with (
        pytest.raises(ProgrammingError),
        engines.read.begin() as conn,
    ):
        conn.execute(
            text(
                "INSERT INTO documents (source_id, title, content_sha256, content_type, "
                "created_at, updated_at) VALUES ('x', 'x', 'x', 'text/markdown', now(), now())"
            )
        )

    # Write role can create API key via admin and verify via read role
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    with Session(admin_engine) as s, s.begin():
        key = create_api_key(s, "ci-test", now)
    with Session(engines.read) as s:
        assert verify_api_key(s, key) == "ci-test"
        assert verify_api_key(s, "wrong-key") is None


def test_idempotent_ingestion_and_hybrid_retrieval(
    pg_container_settings: tuple[Settings, Engine, Engines],
) -> None:
    cfg, _, engines = pg_container_settings
    embedder = FakeEmbedder(cfg.embedding_dimensions)
    llm = FakeLLMProvider()
    tracer = Tracer(cfg)
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)

    # Seed full Swanvik corpus
    with Session(engines.write) as s, s.begin():
        first = ingest_directory(s, embedder, CORPUS_DIR, now)
    assert len(first) == 8
    assert all(r.status == "created" for r in first)

    # Second run is idempotent no-op
    with Session(engines.write) as s, s.begin():
        second = ingest_directory(s, embedder, CORPUS_DIR, now)
    assert all(r.status == "unchanged" for r in second)

    # Update one document atomically, then delete a custom doc
    with Session(engines.write) as s, s.begin():
        created = ingest_document(
            s,
            embedder,
            source_id="custom-policy",
            title="Custom Policy",
            content="# Custom Policy\n\nPool passes cost $10.",
            content_type="text/markdown",
            now=now,
        )
        assert created.status == "created"
        updated = ingest_document(
            s,
            embedder,
            source_id="custom-policy",
            title="Custom Policy",
            content="# Custom Policy\n\nPool passes cost $15.",
            content_type="text/markdown",
            now=now,
        )
        assert updated.status == "updated"
        delete_document(s, "custom-policy")

    with Session(engines.read) as s:
        docs = list_documents(s)
        assert len(docs) == 8

        q_vec = embedder.embed(["What are the quiet hours?"]).vectors[0]
        vec_hits = VectorRetriever().retrieve(
            s,
            question="What are the quiet hours?",
            query_vector=q_vec,
            chunking_mode=ChunkingMode.SECTION,
            top_k=5,
        )
        hyb_hits = HybridRRFRetriever().retrieve(
            s,
            question="What are the quiet hours?",
            query_vector=q_vec,
            chunking_mode=ChunkingMode.SECTION,
            top_k=5,
        )
        assert len(vec_hits) > 0
        assert len(hyb_hits) > 0

    # End-to-end answer_question logs to append-only query_log via read role
    with Session(engines.read) as s, s.begin():
        ans = answer_question(
            s,
            question="What are the quiet hours?",
            strategy=Strategy.SECTION_HYBRID,
            settings=cfg,
            embedder=embedder,
            llm=llm,
            tracer=tracer,
            now=now,
        )
        assert ans.refused is False
        assert len(ans.citations) >= 1

    # Read role cannot DELETE from query_log (append-only)
    with pytest.raises(ProgrammingError), engines.read.begin() as conn:
        conn.execute(text("DELETE FROM query_log"))
